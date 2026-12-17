#!/usr/bin/env python3
"""Salton-cell mechanism tests (discovery/protocols/SALTON_MECHANISM_PREREG.md): band-limited and lapse-time coda slopes.

  PYTHONPATH=. python discovery/salton_mechanism.py measure d1   # STEAD discovery traces -> discovery/results/mech/d1_measures.csv
  PYTHONPATH=. python discovery/salton_mechanism.py measure d2   # post-2018 traces       -> discovery/results/mech/d2_measures.csv
  PYTHONPATH=. python discovery/salton_mechanism.py test         # contrasts + decision    -> discovery/results/salton_mechanism.{log,json}
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUT = Path("discovery/results/mech"); OUT.mkdir(parents=True, exist_ok=True)
FS = 100.0
BANDS = {"b2_4": (2, 4), "b4_8": (4, 8), "b8_16": (8, 16)}
WINS = {"w1": (0, 4), "w2": (4, 8), "w3": (8, 16)}
SMOOTH = int(0.5 * FS)
SNR_MIN = 4.0
G = 0.25
CELLS = {"salton": (-116.375, 33.375), "etr": (-116.375, 33.875)}
SOS = {k: butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos") for k, (lo, hi) in BANDS.items()}


def energy(x):
    e = np.mean(np.square(x.astype(np.float64)), axis=1)
    return np.convolve(e, np.ones(SMOOTH) / SMOOTH, mode="same")


def slope(e, s, a, b, noise):
    i0, i1 = int(s + a * FS), int(s + b * FS)
    if i0 < 0 or i1 > len(e) or i1 - i0 < 50:
        return np.nan
    seg = e[i0:i1]
    if seg.mean() < SNR_MIN * noise:
        return np.nan
    t = np.arange(i1 - i0) / FS
    return float(np.polyfit(t, np.log10(seg + 1e-20), 1)[0])


def measure_trace(x, p, s):
    """x: (N,3) waveform at 100 Hz; p, s: P and S sample indices."""
    n0, n1 = int(p - 4 * FS), int(p - 0.5 * FS)
    n0 = max(n0, 0)
    if n1 - n0 < 2 * FS or s <= p:
        return None
    out = {}
    eb = energy(x); nb = eb[n0:n1].mean()
    out["bb_0_8"] = slope(eb, s, 0, 8, nb)
    for k, (a, b) in WINS.items():
        out[k] = slope(eb, s, a, b, nb)
    for k, sos in SOS.items():
        e = energy(sosfiltfilt(sos, x, axis=0)); out[k] = slope(e, s, 0, 8, e[n0:n1].mean())
    return out


def measure_d1():
    import h5py
    from huygensnet.stead_picking_dataset import STEAD_DIR
    df = pd.read_csv("discovery/data/structure_residual_socal/traces_with_structure.csv")
    meta = pd.read_csv("discovery/data/shape_labels/socal/panel_selection.csv",
                       usecols=["trace_name", "chunk", "p_arrival_sample", "s_arrival_sample"]).drop_duplicates("trace_name").set_index("trace_name")
    df = df[df.trace_name.isin(meta.index)].reset_index(drop=True)
    h5 = {}; rows = []
    for i, r in enumerate(df.itertuples()):
        m = meta.loc[r.trace_name]; c = int(m.chunk)
        if c not in h5: h5[c] = h5py.File(f"{STEAD_DIR}/chunk{c}_eofextract/chunk{c}.hdf5", "r")
        x = h5[c]["data"][r.trace_name][()]
        res = measure_trace(x, float(m.p_arrival_sample), float(m.s_arrival_sample))
        if res: rows.append(dict(trace_name=r.trace_name, **res))
        if i % 2000 == 0: print(f"d1 {i}/{len(df)}", flush=True)
    m = pd.DataFrame(rows)
    out = df[["trace_name", "site", "mag", "dist_km", "depth_km", "fault_dist_km", "path_mid_lon", "path_mid_lat"]].merge(m, on="trace_name")
    out.to_csv(OUT / "d1_measures.csv", index=False); print(f"d1 wrote {len(out)}")


def s_tt(evid, site):
    f = Path(f"discovery/data/scedc_post2018/phases/{evid}.phase")
    if not f.exists(): return None
    for ln in f.read_text().splitlines()[1:]:
        p = ln.split()
        if len(p) >= 12 and p[7] == "S" and f"{p[0]}.{p[1]}" == site:
            return float(p[-1])
    return None


def measure_d2():
    import h5py
    df = pd.read_csv("discovery/data/scedc_post2018/traces_beta_resid.csv")
    h5 = h5py.File("discovery/data/scedc_post2018/waveforms.h5", "r"); rows = []
    for i, r in enumerate(df.itertuples()):
        st = s_tt(r.evid, r.site)
        if st is None: continue
        p = r.offset * FS; s = (st - r.p_tt + r.offset) * FS
        res = measure_trace(h5[r.pid][()], p, s)
        if res: rows.append(dict(pid=r.pid, **res))
        if i % 2000 == 0: print(f"d2 {i}/{len(df)}", flush=True)
    m = pd.DataFrame(rows)
    out = df[["pid", "site", "mag", "dist_km", "depth", "fault_dist_km", "mid_lon", "mid_lat"]].rename(
        columns={"depth": "depth_km", "mid_lon": "path_mid_lon", "mid_lat": "path_mid_lat"}).merge(m, on="pid")
    out.to_csv(OUT / "d2_measures.csv", index=False); print(f"d2 wrote {len(out)}")


MEASURES = ["bb_0_8", "w1", "w2", "w3", "b2_4", "b4_8", "b8_16"]


def residualise(df):
    from discovery.analyze_structure_residual_anomalies import _design_matrix, ridge_fit
    for m in MEASURES:
        ok = df[m].notna()
        sub = df[ok]
        X, _, _ = _design_matrix(sub)
        w = ridge_fit(X, sub[m].values, 8.0)
        df.loc[ok, m + "_res"] = sub[m].values - X @ w
    return df


def station_deltas(df, cell, col):
    gx = (np.floor(df.path_mid_lon / G) * G + G / 2).round(3); gy = (np.floor(df.path_mid_lat / G) * G + G / 2).round(3)
    inm = (gx == cell[0]) & (gy == cell[1])
    d = {}
    for s, g in df[df[col].notna()].groupby("site"):
        a = g.loc[inm[g.index], col]; b = g.loc[~inm[g.index], col]
        if len(a) >= 2 and len(b) >= 2: d[s] = float(np.median(a) - np.median(b))
    return pd.Series(d)


def summ(v):
    v = np.asarray(v); v = v[~np.isnan(v)]
    if len(v) == 0: return dict(n=0)
    kn, kp = int((v < 0).sum()), int((v > 0).sum())
    rng = np.random.default_rng(0); bm = np.median(rng.choice(v, (5000, len(v))), axis=1)
    return dict(n=len(v), med=float(np.median(v)), neg=kn, pos=kp, p=float(binomtest(max(kn, kp), kn + kp, 0.5).pvalue) if kn + kp else 1.0,
                ci=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))])


def classify(F, L, sanity):
    if not (sanity["n"] and sanity["med"] < 0 and sanity["p"] < 0.05): return "sanity failed (not interpreted)"
    fneg = F["n"] and F["med"] < 0 and F["p"] < 0.05
    lneg = L["n"] and L["med"] < 0 and L["p"] < 0.05
    lpos = L["n"] and L["med"] > 0 and L["p"] < 0.05
    if lpos: return "C (weaker scattering)"
    if fneg and not (L["p"] < 0.05): return "A (absorption-dominated)"
    if lneg and not fneg: return "B (leakage-dominated)"
    return "mixed / inconclusive"


def test():
    L = []; P = lambda *a: (print(*a), L.append(" ".join(map(str, a))))
    res = {}
    for ds in ("d1", "d2"):
        df = residualise(pd.read_csv(OUT / f"{ds}_measures.csv"))
        P(f"\n===== {ds}: {len(df)} traces; valid per measure: " + ", ".join(f"{m}={int(df[m].notna().sum())}" for m in MEASURES))
        for cname, cell in CELLS.items():
            D = {m: station_deltas(df, cell, m + "_res") for m in MEASURES}
            S = {m: summ(D[m].values) for m in MEASURES}
            dF = (D["b8_16"] - D["b2_4"]).dropna(); dL = (D["w3"] - D["w1"]).dropna()
            F, Lt = summ(dF.values), summ(dL.values)
            verdict = classify(F, Lt, S["bb_0_8"]) if cname == "salton" else "(comparator, not classified)"
            P(f"\n-- {ds} / {cname}")
            for m in MEASURES:
                s = S[m]
                if s["n"]: P(f"   {m:7s} n={s['n']:2d} med={s['med']:+.4f} CI[{s['ci'][0]:+.4f},{s['ci'][1]:+.4f}] neg/pos={s['neg']}/{s['pos']} p={s['p']:.2g}")
            P(f"   T_F d(8-16)-d(2-4): n={F.get('n')} med={F.get('med', float('nan')):+.4f} neg/pos={F.get('neg')}/{F.get('pos')} p={F.get('p', 1):.2g}")
            P(f"   T_L d(W3)-d(W1):    n={Lt.get('n')} med={Lt.get('med', float('nan')):+.4f} neg/pos={Lt.get('neg')}/{Lt.get('pos')} p={Lt.get('p', 1):.2g}")
            r = (D["b8_16"] / D["b2_4"]).replace([np.inf, -np.inf], np.nan).dropna()
            P(f"   (descriptive) ratio of medians d(8-16)/d(2-4) = {S['b8_16'].get('med', np.nan) / S['b2_4'].get('med', np.nan):.2f}")
            P(f"   VERDICT: {verdict}")
            res[f"{ds}_{cname}"] = dict(measures=S, T_F=F, T_L=Lt, verdict=verdict)
    v1, v2 = res["d1_salton"]["verdict"], res["d2_salton"]["verdict"]
    final = v1 if v1 == v2 else f"not replicated across datasets (D1: {v1}; D2: {v2}) -> inconclusive"
    P(f"\n===== FINAL (pre-registered): {final}")
    res["final"] = final
    Path("discovery/results/salton_mechanism.log").write_text("\n".join(L) + "\n")
    json.dump(res, open("discovery/results/salton_mechanism.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        {"d1": measure_d1, "d2": measure_d2}[sys.argv[2]]()
    else:
        test()
