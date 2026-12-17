#!/usr/bin/env python3
"""Coda-facies audit: path vs source-region confound for the four claimed cells.
For a cell C (0.25 deg) with buffer B (0.5 cell), same-station comparison of beta_resid against controls
(midpoint outside C+B AND source outside C+B), for three in-groups:
  PATH_ONLY : midpoint in C, source outside C+B   (path crosses the cell, source elsewhere)
  SRC_ONLY  : source in C, midpoint outside C+B   (source in the cell, path elsewhere)
  BOTH      : midpoint in C and source in C+B
Path effect predicts PATH_ONLY carries the sign; source-region effect predicts SRC_ONLY carries it.
Station-level: site-median delta, sign agreement, two-sided sign test; stations need >= 2 in and >= 2 control traces."""
import numpy as np, pandas as pd, json
from scipy.stats import binomtest
G, BUF = 0.25, 0.5
CELLS = [("socal", "Salton #2", -116.375, 33.375), ("socal", "E Transverse Ranges #5", -116.375, 33.875),
         ("cascadia_volc", "St Helens", -122.375, 46.375), ("cascadia_volc", "Seattle", -122.375, 47.375)]
def inbox(lon, lat, cx, cy, half):
    return (np.abs(lon - cx) <= half + 1e-9) & (np.abs(lat - cy) <= half + 1e-9)
out = []
for reg, name, cx, cy in CELLS:
    df = pd.read_csv(f"discovery/data/structure_residual_{reg}/traces_with_structure.csv").dropna(subset=["beta_resid"])
    mid_in = inbox(df.path_mid_lon.values, df.path_mid_lat.values, cx, cy, G / 2)
    mid_near = inbox(df.path_mid_lon.values, df.path_mid_lat.values, cx, cy, G / 2 + BUF * G)
    src_in = inbox(df.src_lon.values, df.src_lat.values, cx, cy, G / 2)
    src_near = inbox(df.src_lon.values, df.src_lat.values, cx, cy, G / 2 + BUF * G)
    ctrl = ~mid_near & ~src_near
    groups = {"PATH_ONLY": mid_in & ~src_near, "SRC_ONLY": src_in & ~mid_near, "BOTH": mid_in & src_near}
    print(f"\n== {name}: in-cell (midpoint) traces {mid_in.sum()}, of which source inside cell+buffer {(mid_in & src_near).sum()}")
    for g, m in groups.items():
        d = []
        for s in np.unique(df.site[m]):
            a = df.beta_resid[m & (df.site == s)].values; b = df.beta_resid[ctrl & (df.site == s)].values
            if len(a) >= 2 and len(b) >= 2: d.append(np.median(a) - np.median(b))
        d = np.array(d)
        if len(d) == 0:
            print(f"  {g:9s}: n_traces {m.sum():4d}, stations 0"); out.append(dict(cell=name, group=g, n_traces=int(m.sum()), n_st=0)); continue
        med = float(np.median(d)); k = int((d < 0).sum()) if med < 0 else int((d > 0).sum())
        p = binomtest(k, len(d), 0.5).pvalue
        print(f"  {g:9s}: n_traces {m.sum():4d}, stations {len(d):2d}, site-median delta {med:+.4f}, sign agree {k}/{len(d)}, sign-test p {p:.3f}")
        out.append(dict(cell=name, group=g, n_traces=int(m.sum()), n_st=len(d), site_delta_med=med, agree=k, sign_p=p))
json.dump(out, open("discovery/results/coda_facies_source_vs_path.json", "w"), indent=1)
