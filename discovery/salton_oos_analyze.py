#!/usr/bin/env python3
"""Salton OOS step 4: frozen run28 inference (CPU) -> coda_slope -> frozen beta_resid -> pre-registered test.
Rules: discovery/protocols/SALTON_OOS_PREREG.md §3–5. Usage:
  PYTHONPATH=. python discovery/salton_oos_analyze.py infer      # writes discovery/data/scedc_post2018/traces_beta.csv
  PYTHONPATH=. python discovery/salton_oos_analyze.py test       # writes discovery/results/salton_oos.{log,json}
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, h5py, torch
import torch.nn.functional as F
from scipy.stats import binomtest, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
D = Path("discovery/data/scedc_post2018"); G = 0.25
CELLS = {"salton": (-116.375, 33.375, "neg"), "etr": (-116.375, 33.875, "pos")}
CPR = (0.13545637736130764, -0.3860473633643522)
BASE = dict(intercept=0.07643215484141869, log10_dist=-0.012932975924069291, depth_km=-0.003375737937788498,
            log1p_fault_km=0.0015496963930286785, mag=-0.002336064221211598)

def infer(h5path=D / "waveforms.h5", pairs=D / "selected_pairs_windows.csv", out=D / "traces_beta.csv"):
    from picking.analyze_stead_picking import load_model
    from discovery.expand_shape_labels_regional import observables_from_batch, DEFAULT_THRESH
    from huygensnet.causal_chain import has_valid_chain, causal_chain_features
    from discovery.interpretable_ceiling import assign_shape
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    model, _ = load_model(Path("checkpoints/huygensnet_run28.pt"), dev); model.eval()
    s = pd.read_csv(pairs); s["pid"] = s.evid.astype(str) + "_" + s.site
    h5 = h5py.File(h5path, "r"); s = s[s.pid.isin(set(h5.keys()))].reset_index(drop=True)
    print(f"traces with waveforms: {len(s)}", flush=True)
    rows = []; B = 32
    t = torch.linspace(0.0, 60.0, 800).unsqueeze(-1)
    with torch.no_grad():
        for i in range(0, len(s), B):
            sub = s.iloc[i:i + B]; xs = []
            for pid in sub.pid:
                x = torch.from_numpy(h5[pid][()].astype(np.float32)).transpose(0, 1)
                x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
                x = F.interpolate(x.unsqueeze(0), size=800, mode="linear", align_corners=False).squeeze(0).transpose(0, 1)
                xs.append(x)
            x = torch.stack(xs); mo = model(x, t.unsqueeze(0).expand(len(xs), -1, -1))
            for j, r in enumerate(sub.itertuples()):
                obs = observables_from_batch(mo, x, j, window_sec=60.0, pick_threshold=0.3)
                if not has_valid_chain(obs): continue
                f = causal_chain_features(obs)
                rows.append(dict(pid=r.pid, coda_slope=f["coda_slope"], onset_sharp=f["onset_sharp"], n_rho_peaks=f["n_rho_peaks"],
                                 ps_gap=obs.ps_gap_sec, p_sec=obs.p_sec, s_sec=obs.s_sec, det=obs.det))
            if (i // B) % 50 == 0: print(f"{i}/{len(s)} kept {len(rows)}", flush=True)
    r = pd.DataFrame(rows); df = s.merge(r, on="pid")
    th = DEFAULT_THRESH
    df["shape"] = df.apply(lambda q: assign_shape(q, peak_thr=th["peak_thr"], coda_fast=th["coda_fast"], coda_slow=th["coda_slow"],
                                                  onset_hi=th["onset_hi"], onset_lo=th["onset_lo"]), axis=1)
    df.to_csv(out, index=False); print(f"wrote {out} n={len(df)}")

def add_beta(df):
    from discovery.analyze_structure_residual_anomalies import _load_polylines, fault_point_cloud, nearest_fault_km
    lines = _load_polylines(Path("discovery/data/geo/qfaults_socal.geojson")) + _load_polylines(Path("discovery/data/geo/qfaults_socal_offshore.geojson"))
    assert len(lines) == 40273, len(lines)
    fxy = fault_point_cloud(lines, step_km=4.0)
    df["fault_dist_km"] = nearest_fault_km(df.mid_lon.values, df.mid_lat.values, fxy)
    ld = np.log10(df.dist_km.values + 1.0)
    df["coda_path_residual"] = df.coda_slope - (CPR[0] * ld + CPR[1])
    exp = (BASE["intercept"] + BASE["log10_dist"] * ld + BASE["depth_km"] * np.clip(df.depth.values, 0, 80)
           + BASE["log1p_fault_km"] * np.log1p(np.clip(df.fault_dist_km.values, 0, None)) + BASE["mag"] * df.mag.values)
    df["beta_resid"] = df.coda_path_residual - exp
    return df

def cell_test(df, cell, beta="beta_resid", mask_in=None):
    cx, cy = cell
    gx = (np.floor(df.mid_lon / G) * G + G / 2).round(3); gy = (np.floor(df.mid_lat / G) * G + G / 2).round(3)
    inm = (gx == cx) & (gy == cy)
    if mask_in is not None: inm = inm & mask_in
    ctrl = ~((gx == cx) & (gy == cy))
    rows = []
    for s, g in df.groupby("site"):
        a = g.loc[inm[g.index], beta]; b = g.loc[ctrl[g.index], beta]
        if len(a) >= 2 and len(b) >= 2:
            rows.append(dict(site=s, n_in=len(a), n_ctrl=len(b), delta=float(np.median(a) - np.median(b))))
    st = pd.DataFrame(rows)
    if st.empty: return dict(n_st=0), st
    d = st.delta.values; kneg = int((d < 0).sum()); kpos = int((d > 0).sum()); n = kneg + kpos
    return dict(n_st=len(st), med=float(np.median(d)), n_neg=kneg, n_pos=kpos,
                p2=float(binomtest(max(kneg, kpos), n, 0.5).pvalue) if n else 1.0,
                p1_neg=float(binomtest(kneg, n, 0.5, alternative="greater").pvalue) if n else 1.0,
                p1_pos=float(binomtest(kpos, n, 0.5, alternative="greater").pvalue) if n else 1.0,
                n_tr_in=int(st.n_in.sum())), st

def refit(df):
    from discovery.analyze_structure_residual_anomalies import _design_matrix, ridge_fit
    X, _, _ = _design_matrix(df.rename(columns={"depth": "depth_km"}))
    w = ridge_fit(X, df.coda_path_residual.values, 8.0)
    return df.coda_path_residual.values - X @ w

def test():
    df = pd.read_csv(D / "traces_beta.csv")
    df = add_beta(df)
    df.to_csv(D / "traces_beta_resid.csv", index=False)
    L = []; P = lambda *a: (print(*a), L.append(" ".join(str(x) for x in a)))
    res = {}
    P(f"traces analysed: {len(df)} at {df.site.nunique()} stations; years {df.time.str[:4].min()}-{df.time.str[:4].max()}")
    sal = CELLS["salton"][:2]
    r, st = cell_test(df, sal); res["primary"] = r
    passed = r.get("n_st", 0) >= 8 and r["med"] <= -0.02 and r["p2"] < 0.05 and r["n_neg"] > r["n_pos"]
    sign_only = r.get("n_st", 0) >= 8 and r["p2"] < 0.05 and r["n_neg"] > r["n_pos"] and r["med"] > -0.02
    verdict = "PASS" if passed else ("SIGN REPLICATED, MAGNITUDE NOT" if sign_only else "FAIL")
    res["verdict"] = verdict
    P("\n== PRIMARY (Salton cell, frozen coefficients) ==")
    P(json.dumps(r, indent=1)); P(st.sort_values("delta").round(4).to_string(index=False)); P(f"VERDICT: {verdict}")
    src_in = df.lon.between(sal[0] - G / 2, sal[0] + G / 2, inclusive="left") & df.lat.between(sal[1] - G / 2, sal[1] + G / 2, inclusive="left")
    r_a, _ = cell_test(df, sal, mask_in=~src_in); res["sec_a_path_only"] = r_a
    P("\n== (a) path-only (source outside cell) =="); P(json.dumps(r_a))
    df["beta_refit"] = refit(df)
    r_b, _ = cell_test(df, sal, beta="beta_refit"); res["sec_b_refit"] = r_b
    P("\n== (b) refit structure model on new data =="); P(json.dumps(r_b))
    yr = df.time.str[:4].astype(int)
    for lab, m in (("2019-2021", yr <= 2021), ("2022-2025", yr >= 2022)):
        rr, _ = cell_test(df[m], sal); res[f"sec_c_{lab}"] = rr; P(f"\n== (c) {lab} =="); P(json.dumps(rr))
    r_d, st_d = cell_test(df, CELLS["etr"][:2]); res["sec_d_etr"] = r_d
    P("\n== (d) E. Transverse Ranges cell (predicted positive) =="); P(json.dumps(r_d))
    P("\n== (f) calibration: beta_resid distribution new vs STEAD ==")
    old = pd.read_csv("discovery/data/structure_residual_socal/traces_with_structure.csv")
    oc = old.coda_path_residual - (old.beta_expected - 0)  # same as beta_resid incl station FE
    P(f"STEAD coda_slope-based cpr: median {old.coda_path_residual.median():.4f} IQR {old.coda_path_residual.quantile(.75)-old.coda_path_residual.quantile(.25):.4f}")
    P(f"new cpr: median {df.coda_path_residual.median():.4f} IQR {df.coda_path_residual.quantile(.75)-df.coda_path_residual.quantile(.25):.4f}")
    P(f"shape mix new: {df['shape'].value_counts(normalize=True).round(3).to_dict()}")
    res["n_traces"] = len(df); res["n_sites"] = int(df.site.nunique())
    Path("discovery/results").mkdir(parents=True, exist_ok=True)
    Path("discovery/results/salton_oos.log").write_text("\n".join(L))
    json.dump(dict(res, station_table=st.to_dict(orient="records")), open("discovery/results/salton_oos.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    {"infer": infer, "test": test}[sys.argv[1]]()
