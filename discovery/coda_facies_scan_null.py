#!/usr/bin/env python3
"""Coda-facies audit: how many cells pass the discovery rule by chance?
Discovery rule: same-station test, >= 8 stations (each >= 2 in-cell and >= 2 control traces),
pooled Mann-Whitney p < 0.05. Strict variant adds: station sign agreement >= 75% and |site-median delta| >= 0.014.
Null: permute beta_resid within station (keeps station mix, destroys path-midpoint structure), rescan ALL cells.
Also reports station-level two-sided sign-test p for every passing real cell."""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, binomtest
G, BUF, MINST = 0.25, 0.5, 8
def scan(df, beta):
    gx = (np.floor(df.path_mid_lon.values / G) * G + G / 2).round(3); gy = (np.floor(df.path_mid_lat.values / G) * G + G / 2).round(3)
    site = df.site.astype(str).values
    out = []
    for (cx, cy) in sorted(set(zip(gx, gy))):
        inm = (gx == cx) & (gy == cy)
        near = (np.abs(gx - cx) <= BUF * G + 1e-9) & (np.abs(gy - cy) <= BUF * G + 1e-9)
        A, B, deltas = [], [], []
        for s in np.unique(site[inm]):
            a = beta[inm & (site == s)]; b = beta[~near & (site == s)]
            if len(a) < 2 or len(b) < 2: continue
            A.append(a); B.append(b); deltas.append(np.median(a) - np.median(b))
        if len(deltas) < MINST: continue
        a, b, d = np.concatenate(A), np.concatenate(B), np.array(deltas)
        p = mannwhitneyu(a, b).pvalue
        med = np.median(d); agree = max((d < 0).mean(), (d > 0).mean())
        k = int((d < 0).sum()) if med < 0 else int((d > 0).sum())
        out.append(dict(lon=cx, lat=cy, n_st=len(d), site_delta_med=med, agree=agree, mw_p=p,
                        sign_p=binomtest(k, len(d), 0.5).pvalue))
    return pd.DataFrame(out)
def count(r):
    if r.empty: return 0, 0
    loose = (r.mw_p < 0.05); strict = loose & (r.agree >= 0.75) & (r.site_delta_med.abs() >= 0.014)
    return int(loose.sum()), int(strict.sum())
res = {}
for reg in sys.argv[1:]:
    df = pd.read_csv(f"discovery/data/structure_residual_{reg}/traces_with_structure.csv").dropna(subset=["beta_resid", "path_mid_lon", "path_mid_lat"])
    real = scan(df, df.beta_resid.values)
    rl, rs = count(real)
    rng = np.random.default_rng(0); nl, ns = [], []
    for _ in range(200):
        bb = df.beta_resid.values.copy()
        for s, idx in df.groupby("site").indices.items(): bb[idx] = rng.permutation(bb[idx])
        l, s_ = count(scan(df, bb)); nl.append(l); ns.append(s_)
    nl, ns = np.array(nl), np.array(ns)
    print(f"\n== {reg}: {len(df)} traces; cells testable (>= {MINST} stations): {len(real)}")
    print(f"  passing loose rule: real {rl}, null mean {nl.mean():.2f} (95th pct {np.percentile(nl,95):.0f}), P(null >= real) = {(nl >= rl).mean():.3f}")
    print(f"  passing strict rule: real {rs}, null mean {ns.mean():.2f} (95th pct {np.percentile(ns,95):.0f}), P(null >= real) = {(ns >= rs).mean():.3f}")
    print("  real passing cells (loose):")
    print(real[real.mw_p < 0.05].sort_values("mw_p").round(4).to_string(index=False))
    res[reg] = dict(n_testable=len(real), real_loose=rl, real_strict=rs, null_loose_mean=float(nl.mean()), null_strict_mean=float(ns.mean()),
                    p_loose=float((nl >= rl).mean()), p_strict=float((ns >= rs).mean()), cells=real.to_dict(orient="records"))
json.dump(res, open("discovery/results/coda_facies_scan_null.json", "w"), indent=1, default=float)
