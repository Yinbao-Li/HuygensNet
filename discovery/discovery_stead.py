#!/usr/bin/env python3
"""H8 / H9 of outputs/discovery/PREREGISTRATION.md on the STEAD regional panel (discovery/discovery_extract_stead.py).

Targets are independent structure models sampled on the 0.25° path-midpoint cell (Lin et al. 2023 Qs/Qp,
Berg et al. 2021 Vs/Vp·Vs) and the earlier coda path residual (beta_resid). Fit on traces before the median year,
score once on the later half; 95% CIs from a bootstrap over stations (sites).

  python discovery/discovery_stead.py h8
  python discovery/discovery_stead.py h9
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from discovery.discovery_ridgecrest import compare, show  # noqa: E402

FEAT = Path("outputs/discovery/stead_features")
STRUCT = Path("discovery/data/structure_residual_socal")
OUT = Path("outputs/discovery")
GEOM = ["source_distance_km", "source_depth_km", "source_magnitude"]
CODA = ["coda_slope", "qc_slope", "log_e_coda"]
QUAL = ["snr_p", "snr_s", "sp_time"]
ENVQ = ["log_sp", "log_e_ps", "dom_f_p", "dom_f_s", "stalta_p"]
RHO_S = ["rho_pre", "rho_ps", "rho_s", "rho_coda", "rho_coda_slope"]


def load():
    d = pd.read_csv(FEAT.with_suffix(".csv"))
    z = np.load(FEAT.with_suffix(".npz"))
    z = {k: z[k] for k in z.files}
    d["_row"] = np.arange(len(d))
    lin = pd.read_csv(STRUCT / "beta_vs_lin2023_q.csv", usecols=["trace_name", "qs_5km", "qp_5km"])
    berg = pd.read_csv(STRUCT / "beta_vs_berg2021.csv", usecols=["trace_name", "vs_5km", "vpvs_0p5"])
    st = pd.read_csv(STRUCT / "traces_with_structure.csv", usecols=["trace_name", "beta_resid"])
    d = d.merge(lin, on="trace_name", how="left").merge(berg, on="trace_name", how="left").merge(st, on="trace_name", how="left")
    d["log_qs"] = np.log10(d.qs_5km)
    d["log_qp"] = np.log10(d.qp_5km)
    d["log_dist"] = np.log10(d.source_distance_km.clip(lower=1))
    return d, z


def pcs(A, tr, n):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(A[tr])
    return PCA(n, random_state=0).fit(s.transform(A[tr])).transform(s.transform(A))


def run(d, z, args, base_cols, ours_fn, pn_fn, tag):
    out = {}
    for tgt in ("log_qs", "log_qp", "vs_5km", "vpvs_0p5", "beta_resid"):
        m = d[base_cols + [tgt]].notna().all(1).to_numpy()
        dd = d[m].reset_index(drop=True)
        rows = dd._row.to_numpy()
        tr = (dd.year < dd.year.median()).to_numpy()
        if min(tr.sum(), (~tr).sum()) < 300:
            print(f"== {tag} {tgt} skipped")
            continue
        sta = pd.get_dummies(dd.site).to_numpy(float)
        C = np.hstack([dd[base_cols].to_numpy(), sta]) if args.station else dd[base_cols].to_numpy()
        O, PN = ours_fn(dd, rows, tr), pn_fn(dd, rows, tr)
        sets = {"C": C, "C+O": np.hstack([C, O]), "C+PN": np.hstack([C, PN])}
        res = compare(sets, dd[tgt].to_numpy(), tr, ~tr, dd.site.to_numpy(), "reg", n_boot=args.n_boot)
        show(f"{tag} → {tgt}", res)
        out[tgt] = res
    return out


def h8(d, z, args):
    """Does ρ in the coda add to classical coda decay for independent attenuation / velocity structure?"""
    base = GEOM + QUAL + CODA + ["log_dist"]
    ours = lambda dd, rows, tr: dd[RHO_S].to_numpy()
    pn = lambda dd, rows, tr: pcs(z["pn"][rows][:, z["pn"].shape[1] // 2:], tr, len(RHO_S))
    return run(d, z, args, base, ours, pn, "H8 coda")


def h9(d, z, args, n=20):
    """Does the ρ(t) curve carry information beyond the classical envelope?"""
    env_c = [f"env_{i}" for i in range(z["env"].shape[1])]
    d = pd.concat([d, pd.DataFrame(z["env"][d._row.to_numpy()], columns=env_c, index=d.index)], axis=1)
    base = GEOM + QUAL + CODA + ENVQ + ["log_dist"] + env_c
    ours = lambda dd, rows, tr: pcs(z["rho"][rows], tr, n)
    pn = lambda dd, rows, tr: pcs(z["pn"][rows], tr, n)
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    tr = (d.year < d.year.median()).to_numpy()
    E, R = z["env"], z["rho"]
    m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(E[tr], R[tr])
    r2 = float(r2_score(R[~tr], m.predict(E[~tr]), multioutput="variance_weighted"))
    print(f"   ρ(t) curve reconstructed from envelope (test): R²={r2:.3f}")
    res = run(d, z, args, base, ours, pn, "H9 ρ(t)")
    res["rho_from_env_r2"] = r2
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hyp", choices=["h8", "h9"])
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--no-station", dest="station", action="store_false")
    args = p.parse_args()
    d, z = load()
    res = globals()[args.hyp](d, z, args)
    suffix = "" if args.station else "_nostation"
    (OUT / f"{args.hyp}{suffix}_result.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
