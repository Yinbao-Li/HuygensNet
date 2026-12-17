#!/usr/bin/env python3
"""Salton OOS step 3: download 60 s windows for selected pairs and apply STEAD-style preprocessing.
Frozen rules: discovery/protocols/SALTON_OOS_PREREG.md §2–3. Writes discovery/data/scedc_post2018/waveforms.h5 (dataset per pair: 6000x3 float32, E/N/Z)
and keeps raw miniSEED per batch under discovery/data/scedc_post2018/mseed/. Resumable."""
import sys, io, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, h5py
from obspy import UTCDateTime, read, Stream
from obspy.clients.fdsn import Client

D = Path("discovery/data/scedc_post2018"); MS = D / "mseed"; MS.mkdir(exist_ok=True)
PAD = 10.0; WIN = 60.0
BAND_FALLBACK = ["HH", "EH", "BH", "HN"]

def load_channels():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from discovery.salton_oos_select import load_stations
    _, ch = load_stations()
    return ch

def pick_channel(ch_site, t, pref):
    ok = ch_site[(ch_site.t0 <= t) & (ch_site.t1 >= t)]
    if ok.empty: return None
    order = ([pref] if pref else []) + [b for b in BAND_FALLBACK if b != pref]
    for b in order:
        sub = ok[ok.band == b]
        if sub.empty: continue
        loc = sorted(sub["loc"].unique())[0]
        sub = sub[sub["loc"] == loc]
        return b, loc, sorted(sub.cha.unique()), float(sub.sr.astype(float).iloc[0])
    return None

def process(st, t0, comps):
    out = np.zeros((int(WIN * 100), 3), np.float32)
    zc = [c for c in comps if c[2] == "Z"]
    hz = [c for c in comps if c[2] in "E1"], [c for c in comps if c[2] in "N2"]
    slots = [hz[0][0] if hz[0] else None, hz[1][0] if hz[1] else None, zc[0] if zc else None]
    if slots[2] is None: return None, "noZ"
    for j, cha in enumerate(slots):
        if cha is None: continue
        s = st.select(channel=cha).copy()
        if len(s) == 0: return None, f"missing {cha}"
        sr = s[0].stats.sampling_rate
        cov = sum(tr.stats.npts for tr in s) / sr
        if cov < (WIN + 2 * PAD) * 0.99: return None, f"gap {cha} {cov:.1f}s"
        s.merge(fill_value=0)
        tr = s[0]
        tr.detrend("demean"); tr.detrend("linear")
        tr.filter("bandpass", freqmin=1.0, freqmax=min(45.0, 0.45 * sr), corners=4, zerophase=False)
        if abs(sr - 100.0) > 1e-6: tr.resample(100.0)
        tr.trim(t0, t0 + WIN - 0.01, pad=True, fill_value=0)
        x = tr.data.astype(np.float32)
        if len(x) < 6000: return None, "short"
        out[:, j] = x[:6000]
    if slots[0] is None: out[:, 0] = out[:, 2]
    if slots[1] is None: out[:, 1] = out[:, 2]
    return out, "ok"

def main():
    s = pd.read_csv(D / "selected_pairs.csv", parse_dates=["time"])
    s["pid"] = s.evid.astype(str) + "_" + s.site
    ch = load_channels(); pref = pd.read_csv(D / "stead_site_rtype.csv").set_index("site").rtype.to_dict()
    panel = pd.read_csv("discovery/data/shape_labels/socal/panel_selection.csv", usecols=["p_arrival_sample"])
    rng = np.random.default_rng(42)
    s["offset"] = rng.choice(panel.p_arrival_sample.values, size=len(s)) / 100.0
    s["t_start"] = [UTCDateTime(t.to_pydatetime()) + tt - off for t, tt, off in zip(s.time, s.p_tt, s.offset)]
    chs = {k: g for k, g in ch.groupby("site")}
    reqs = []
    for r in s.itertuples():
        pc = pick_channel(chs[r.site], r.time, pref.get(r.site, ""))
        if pc is None: continue
        b, loc, comps, sr = pc
        reqs.append((r.pid, r.site.split(".")[0], r.site.split(".")[1], loc, b, comps, r.t_start))
    print(f"pairs {len(s)}; with channel {len(reqs)}", flush=True)
    s.drop(columns=["t_start"]).assign(t_start=[str(x) for x in s.t_start]).to_csv(D / "selected_pairs_windows.csv", index=False)
    h5 = h5py.File(D / "waveforms.h5", "a"); done = set(h5.keys())
    if (D / "waveforms_status.csv").exists():
        done |= set(pd.read_csv(D / "waveforms_status.csv", header=None, names=["pid", "msg"]).pid)
    log = open(D / "waveforms_status.csv", "a")
    todo = [q for q in reqs if q[0] not in done]
    print(f"todo {len(todo)}", flush=True)
    clients = {"CI": Client("SCEDC"), "other": Client("https://service.earthscope.org")}
    import threading
    loc_ = threading.local()
    def cl(key):
        if not hasattr(loc_, key): setattr(loc_, key, Client("SCEDC") if key == "CI" else Client("https://service.earthscope.org"))
        return getattr(loc_, key)
    def get(q):
        pid, n, sta, lo, b, comps, t = q
        key = "CI" if n == "CI" else "other"
        f = MS / f"{pid}.mseed"
        if f.exists():
            try: return q, read(str(f)), None
            except Exception: pass
        for attempt in range(3):
            try:
                st = cl(key).get_waveforms(n, sta, lo if lo else "--", f"{b}?", t - PAD, t + WIN + PAD)
                st.write(str(MS / f"{pid}.mseed"), format="MSEED")
                return q, st, None
            except Exception as e:
                if "204" in str(e) or "No data" in str(e): return q, None, "nodata"
                time.sleep(2)
        return q, None, "error"
    t0 = time.time(); n_ok = 0
    from concurrent.futures import as_completed
    exA, exB = ThreadPoolExecutor(12), ThreadPoolExecutor(int(__import__("os").environ.get("ES_THREADS", "16")))
    futs = [(exA if q[1] == "CI" else exB).submit(get, q) for q in todo]
    if True:
        for i, fu in enumerate(as_completed(futs)):
            q, st, err = fu.result()
            pid, n, sta, lo, b, comps, t = q
            if st is None: msg = err; x = None
            else: x, msg = process(st, t, comps)
            if x is not None:
                if pid in h5: del h5[pid]
                h5.create_dataset(pid, data=x, compression="gzip"); n_ok += 1
            log.write(f"{pid},{msg}\n")
            if i % 500 == 0:
                log.flush(); h5.flush(); print(f"{i}/{len(todo)} ok={n_ok} {time.time()-t0:.0f}s", flush=True)
    h5.close(); log.close()
    print(f"done ok={n_ok}", flush=True)

if __name__ == "__main__":
    main()
