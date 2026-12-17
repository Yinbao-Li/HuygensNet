#!/usr/bin/env python3
"""Score continuous-data picks (picking/ridgecrest_pick.py) against SCEDC analyst picks.

Reference: manual P/S picks of catalogued events at the processed stations, more than `--edge` s from the
data ends. Each reference pick is matched to the nearest model pick of the same phase at the same station.
- recall@tol: fraction of reference picks with a model pick within tol
- residual stats (model − analyst) over matches within `--res-tol`
- catalog-explained fraction: model picks within 0.5 s of any reference pick of the same phase
  (lower bound on precision: the catalogue misses many small events)
95% CIs: bootstrap over events.

  python picking/ridgecrest_eval_picks.py --picks-dir outputs/ridgecrest/picks --output outputs/ridgecrest/pick_eval.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOLS = (0.05, 0.1, 0.2, 0.5, 1.0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/ridgecrest"))
    p.add_argument("--picks-dir", type=Path, default=Path("outputs/ridgecrest/picks"))
    p.add_argument("--t0", default="2019-07-06T08:00:00")
    p.add_argument("--t1", default="2019-07-06T20:00:00")
    p.add_argument("--edge", type=float, default=60.0)
    p.add_argument("--res-tol", type=float, default=0.5)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("outputs/ridgecrest/pick_eval.json"))
    return p.parse_args()


def to_sec(s: pd.Series, ref: pd.Timestamp) -> np.ndarray:
    return (pd.to_datetime(s.str.replace("Z", ""), format="ISO8601") - ref).dt.total_seconds().to_numpy()


def nearest(ref_t, cand_t):
    """Signed offset of the nearest candidate (cand − ref) for each ref time; inf if no candidate."""
    if len(cand_t) == 0:
        return np.full(len(ref_t), np.inf)
    c = np.sort(cand_t)
    i = np.clip(np.searchsorted(c, ref_t), 1, len(c) - 1) if len(c) > 1 else np.zeros(len(ref_t), int)
    lo, hi = c[np.maximum(i - 1, 0)] - ref_t, c[i] - ref_t
    return np.where(np.abs(lo) <= np.abs(hi), lo, hi)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    ref0 = pd.Timestamp(args.t0.replace("Z", ""))
    span = (pd.Timestamp(args.t1.replace("Z", "")) - ref0).total_seconds()
    stations = set(pd.read_csv(args.data_dir / "stations.csv").station)
    ref = pd.read_csv(args.data_dir / "picks.csv")
    ref["phase1"] = ref.phase.astype(str).str[0].str.upper()
    ref = ref[ref.station.isin(stations) & ref.phase1.isin(["P", "S"])]
    if "mode" in ref and (ref["mode"] == "manual").any():
        ref = ref[ref["mode"] == "manual"]
    ref = ref.assign(t=to_sec(ref.time.astype(str), ref0))
    ref = ref[(ref.t > args.edge) & (ref.t < span - args.edge)]
    ref = ref.sort_values("t").drop_duplicates(["event_id", "station", "phase1"])
    print(f"[ref] {len(ref)} manual picks (P {int((ref.phase1 == 'P').sum())}, S {int((ref.phase1 == 'S').sum())}) "
          f"from {ref.event_id.nunique()} events at {ref.station.nunique()} stations", flush=True)

    report = {"n_ref": {ph: int((ref.phase1 == ph).sum()) for ph in "PS"}, "n_events": int(ref.event_id.nunique()),
              "models": {}}
    for path in sorted(args.picks_dir.glob("*.csv")):
        name = path.stem
        mp = pd.read_csv(path)
        mp = mp.assign(t=to_sec(mp.time.astype(str), ref0))
        res = {}
        for ph in "PS":
            r = ref[ref.phase1 == ph]
            m = mp[mp.phase == ph]
            off = np.full(len(r), np.inf)
            expl = np.zeros(len(m), bool)
            for sta, g in r.groupby("station"):
                cand = m[m.station == sta]
                off[r.station.to_numpy() == sta] = nearest(g.t.to_numpy(), cand.t.to_numpy())
                if len(cand):
                    back = nearest(cand.t.to_numpy(), g.t.to_numpy())
                    expl[(m.station == sta).to_numpy()] = np.abs(back) <= 0.5
            ev = r.event_id.to_numpy()
            uniq = np.unique(ev)
            groups = {e: np.flatnonzero(ev == e) for e in uniq}
            boots = [np.concatenate([groups[e] for e in rng.choice(uniq, len(uniq))]) for _ in range(args.n_boot)]
            out = {"n_model_picks": int(len(m)), "catalog_explained_frac": float(expl.mean()) if len(m) else None}
            for tol in TOLS:
                hit = np.abs(off) <= tol
                bs = [hit[b].mean() for b in boots]
                out[f"recall@{tol}"] = [float(hit.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            ok = np.abs(off) <= args.res_tol
            e = off[ok]
            bmed = [np.median(np.abs(off[b][np.abs(off[b]) <= args.res_tol])) for b in boots]
            out["residual"] = {"n": int(ok.sum()), "mean": float(e.mean()), "std": float(e.std()),
                               "median_abs": float(np.median(np.abs(e))),
                               "median_abs_ci": [float(np.percentile(bmed, 2.5)), float(np.percentile(bmed, 97.5))],
                               "mad": float(np.median(np.abs(e - np.median(e))))}
            res[ph] = out
        report["models"][name] = res
        print(f"  {name:18s} " + " | ".join(
            f"{ph}: n={res[ph]['n_model_picks']} R@.1={res[ph]['recall@0.1'][0]:.3f} R@.5={res[ph]['recall@0.5'][0]:.3f} "
            f"medAbs={res[ph]['residual']['median_abs'] * 1000:.0f}ms bias={res[ph]['residual']['mean'] * 1000:+.0f}ms "
            f"expl={res[ph]['catalog_explained_frac']:.2f}" for ph in "PS"), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"[done] → {args.output}", flush=True)


if __name__ == "__main__":
    main()
