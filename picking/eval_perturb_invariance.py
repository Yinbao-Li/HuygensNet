#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Physical-invariance test on the STEAD test set (c2f checkpoints vs EQT / PhaseNet).

Arrival times do not depend on source polarity or on the azimuth of the horizontal sensors,
so a picker that reads wave physics should keep its F1 under:
  polarity  : all channels × −1
  swap_en   : E ↔ N
  rot_h     : horizontals rotated by a random azimuth per trace
  amp_x100  : all channels × 100 (scale)
and degrade gracefully under channel loss:
  z_only    : horizontals zeroed
  h_only    : vertical zeroed
Same threshold for all models (th 0.3, det 0.5); c2f uses the hard det gate. Channel order E, N, Z.

  python picking/eval_perturb_invariance.py --c2f final=outputs/stead_c2f_lft_RSP/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
for sub in ("", "picking"):
    if str(_REPO / sub) not in sys.path:
        sys.path.insert(0, str(_REPO / sub))

from huygensnet.stead_picking_dataset import STEADPickingDataset  # noqa: E402
from picking.sb_baselines_stead import _load_raw_stead, load_sb  # noqa: E402
from picking.eval_shift_invariance import load_sbc, run_c2f, run_sb, run_sbc  # noqa: E402
from picking.sweep_seisbench_threshold import MODEL_MAP, metrics_at  # noqa: E402
from picking.sweep_stead_c2f_threshold import load_model  # noqa: E402

PERTURBS = ("clean", "polarity", "swap_en", "rot_h", "amp_x100", "z_only", "h_only")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--c2f", default="final=outputs/stead_c2f_lft_RSP/best.pt")
    p.add_argument("--seisbench", default="eqt,phasenet")
    p.add_argument("--sbc", default="", help="name=ckpt,... from picking/train_sb_stead_aug.py")
    p.add_argument("--perturbs", default=",".join(PERTURBS))
    p.add_argument("--n-events", type=int, default=5000)
    p.add_argument("--n-noise", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--det-threshold", type=float, default=0.5)
    p.add_argument("--tolerances", default="0.1,0.5")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=Path("outputs/picking/perturb_invariance.json"))
    return p.parse_args()


def perturb(waves: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    w = waves.copy()
    if kind == "polarity":
        w *= -1
    elif kind == "swap_en":
        w[:, [0, 1]] = w[:, [1, 0]]
    elif kind == "rot_h":
        th = rng.uniform(0, 2 * np.pi, size=(len(w), 1)).astype(np.float32)
        e, n = w[:, 0].copy(), w[:, 1].copy()
        w[:, 0] = np.cos(th) * e - np.sin(th) * n
        w[:, 1] = np.sin(th) * e + np.cos(th) * n
    elif kind == "amp_x100":
        w *= 100
    elif kind == "z_only":
        w[:, :2] = 0
    elif kind == "h_only":
        w[:, 2] = 0
    return w


def main():
    args = parse_args()
    device = torch.device(args.device)
    tols = [float(x) for x in args.tolerances.split(",")]

    ds = STEADPickingDataset("test", seq_len=6000, load_geometry=False)
    ev = np.asarray(ds.refs.is_event) == 1
    rng = np.random.default_rng(args.seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(ev), args.n_events, replace=False),
                          rng.choice(np.flatnonzero(~ev), args.n_noise, replace=False)])
    raw = [_load_raw_stead(ds, int(i)) for i in idx]
    waves = np.stack([s["wave"] for s in raw]).astype(np.float32)
    y = {
        "p_idx": torch.tensor([s["p_idx"] for s in raw]), "s_idx": torch.tensor([s["s_idx"] for s in raw]),
        "p_valid": torch.tensor([bool(s["p_valid"]) for s in raw]),
        "s_valid": torch.tensor([bool(s["s_valid"]) for s in raw]),
        "is_event": torch.tensor([bool(s["is_event"]) for s in raw]),
    }
    print(f"[perturb] loaded {len(raw)} traces", flush=True)

    models = {}
    for spec in [s for s in args.c2f.split(",") if s]:
        name, path = spec.split("=")
        models[name] = ("c2f", load_model(Path(path), device)[0])
    for spec in [s for s in args.sbc.split(",") if s]:
        name, path = spec.split("=")
        kind, m = load_sbc(Path(path), device)
        models[name] = ("sbc:" + kind, m)
    for key in [s for s in args.seisbench.split(",") if s]:
        label, cls, weights, kind = MODEL_MAP[key]
        models[label] = (kind, load_sb(cls, weights).to(device).eval())

    report = {"tolerances": tols, "n_events": args.n_events, "n_noise": args.n_noise,
              "results": {m: {} for m in models}}
    for pk in args.perturbs.split(","):
        pw = perturb(waves, pk, np.random.default_rng(args.seed + 1))
        for name, (kind, model) in models.items():
            if kind == "c2f":
                det, p, s = run_c2f(model, pw, device, args.batch_size, args.det_threshold)
                mk = "eqt"
            elif kind.startswith("sbc:"):
                mk = kind[4:]
                det, p, s = run_sbc(model, mk, pw, device, args.batch_size)
            else:
                det, p, s = run_sb(model, kind, pw, device, args.batch_size)
                mk = kind
            row = {}
            for tol in tols:
                m = metrics_at(det, p, s, y, mk, args.pick_threshold, args.det_threshold,
                               max(1, int(round(tol * 100))), device)
                row[f"{tol:g}"] = {k: m[k] for k in ("det_f1", "p_f1", "s_f1", "p_mae_sec", "s_mae_sec")}
            report["results"][name][pk] = row
            r5, r1 = row[f"{tols[-1]:g}"], row[f"{tols[0]:g}"]
            print(f"  {pk:9s} {name:16s} det={r5['det_f1']:.4f} tol{tols[-1]:g} P={r5['p_f1']:.4f} "
                  f"S={r5['s_f1']:.4f}  tol{tols[0]:g} P={r1['p_f1']:.4f} S={r1['s_f1']:.4f}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
    print(f"[done] → {args.output}", flush=True)


if __name__ == "__main__":
    main()
