#!/usr/bin/env python3
"""Salton OOS fidelity check (prereg amendment 2): re-download STEAD SoCal traces (2015-2018) raw, process with the
post-2018 pipeline using STEAD's own trace_start_time, run the frozen model, compare coda_slope with STEAD-derived values."""
import sys, io, time
from pathlib import Path
import numpy as np, pandas as pd, h5py
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from huygensnet.stead_picking_dataset import STEAD_DIR
from discovery.salton_oos_waveforms import process, PAD, WIN

D = Path("discovery/data/scedc_post2018"); FD = D / "fidelity"; FD.mkdir(exist_ok=True)

def build():
    lab = pd.read_csv("discovery/data/shape_labels/socal/traces_labeled.csv")
    lab = lab[(lab.year >= 2015) & lab.network.isin(["CI", "AZ", "PB"]) & lab.dist_km.between(20, 120)]
    lab = lab.sample(n=min(320, len(lab)), random_state=42)
    meta = []
    for r in lab.itertuples():
        f = h5py.File(f"{STEAD_DIR}/chunk{r.chunk}_eofextract/chunk{r.chunk}.hdf5", "r"); a = f["data"][r.trace_name].attrs
        meta.append(dict(trace_name=r.trace_name, site=r.site, net=r.network, sta=r.station, rtype=a["receiver_type"],
                         t_start=a["trace_start_time"], coda_slope_stead=r.coda_slope, dist_km=r.dist_km))
    m = pd.DataFrame(meta); m.to_csv(FD / "fidelity_pairs.csv", index=False)
    cl = {"CI": Client("SCEDC"), "other": Client("https://service.earthscope.org")}
    h5 = h5py.File(FD / "fidelity_waveforms.h5", "a"); ok = 0
    for r in m.itertuples():
        if r.trace_name in h5: ok += 1; continue
        t0 = UTCDateTime(r.t_start); c = cl["CI" if r.net == "CI" else "other"]
        try:
            st = c.get_waveforms(r.net, r.sta, "*", f"{r.rtype}?", t0 - PAD, t0 + WIN + PAD)
        except Exception:
            continue
        locs = sorted({tr.stats.location for tr in st}); st = st.select(location=locs[0])
        comps = sorted({tr.stats.channel for tr in st})
        x, msg = process(st, t0, comps)
        if x is not None:
            h5.create_dataset(r.trace_name, data=x, compression="gzip"); ok += 1
    h5.close(); print(f"fidelity waveforms ok: {ok}/{len(m)}")

def compare():
    from discovery.salton_oos_analyze import infer
    m = pd.read_csv(FD / "fidelity_pairs.csv")
    # reuse infer(): needs columns evid/site -> pid; build a shim table
    shim = m.assign(evid=m.trace_name, site="x")
    shim["pid"] = shim.trace_name
    shim[["evid", "site"]].to_csv(FD / "shim.csv", index=False)
    with h5py.File(FD / "fidelity_waveforms.h5", "r") as h: keys = set(h.keys())
    # infer expects pid = evid + "_" + site; rename datasets virtually by writing a copy
    with h5py.File(FD / "fidelity_waveforms.h5", "r") as h, h5py.File(FD / "fid_pid.h5", "w") as g:
        for k in keys: g.create_dataset(f"{k}_x", data=h[k][()])
    infer(h5path=FD / "fid_pid.h5", pairs=FD / "shim.csv", out=FD / "fidelity_beta.csv")
    r = pd.read_csv(FD / "fidelity_beta.csv").merge(m, left_on="evid", right_on="trace_name")
    rho = spearmanr(r.coda_slope, r.coda_slope_stead).correlation
    mad = float(np.median(np.abs(r.coda_slope - r.coda_slope_stead)))
    iqr = float(r.coda_slope_stead.quantile(.75) - r.coda_slope_stead.quantile(.25))
    out = f"fidelity: n={len(r)} spearman rho={rho:.3f} median|diff|={mad:.4f} (STEAD IQR {iqr:.4f}); valid-chain rate {len(r)}/{len(keys)}"
    print(out); Path("discovery/results/salton_oos_fidelity.log").write_text(out + "\n")

if __name__ == "__main__":
    {"build": build, "compare": compare}[sys.argv[1]]()
