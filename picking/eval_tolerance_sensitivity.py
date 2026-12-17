#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pick-tolerance sensitivity on the full STEAD test set (one pass per model, all tolerances).

  python picking/eval_tolerance_sensitivity.py \
      --c2f-checkpoint outputs/stead_c2f_750_v4full/best.pt \
      --output-dir outputs/picking
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
for p in (_REPO, _REPO / "picking"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from huygensnet.picking_metrics import (  # noqa: E402
    EvalAccumulator,
    apply_p_before_s_constraint,
    det_pred_from_logits,
    finalize_metrics,
    update_detection_counts,
    update_picking_counts,
)
from huygensnet.stead_picking_dataset import STEADPickingDataset  # noqa: E402
from picking.sb_baselines_obs import normalize_wave  # noqa: E402
from picking.sb_baselines_stead import _load_raw_stead, load_sb  # noqa: E402
from picking.sweep_stead_c2f_threshold import load_model  # noqa: E402
from picking.train_stead_picking import move_batch_to_device  # noqa: E402

SEQ_LEN = 6000
SB_MODELS = {"eqt": ("EQTransformer", "EQTransformer", "stead"), "phasenet": ("PhaseNet", "PhaseNet", "stead")}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--c2f-checkpoint", type=Path, default=Path("outputs/stead_c2f_750_v4full/best.pt"))
    p.add_argument("--models", default="c2f,eqt,phasenet")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/picking"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--tolerances", default="0.1,0.2,0.3,0.5")
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--det-threshold", type=float, default=0.5)
    p.add_argument("--max-test", type=int, default=0, help="debug: first N test traces (0 = all)")
    return p.parse_args()


def update_all(accs, tols, det_pred, det_true, p, s, p_valid, s_valid, p_idx, s_idx, th):
    p, s = apply_p_before_s_constraint(p, s, th)
    det_pred, det_true, p, s, p_valid, s_valid, p_idx, s_idx = (
        v.float().cpu() if v.is_floating_point() else v.cpu()
        for v in (det_pred, det_true, p, s, p_valid, s_valid, p_idx, s_idx)
    )
    for tol_sec, acc in zip(tols, accs):
        tol = max(1, int(round(tol_sec * 100.0)))
        update_detection_counts(acc, det_pred, det_true)
        update_picking_counts(acc.p, p, det_pred, det_true, p_valid, p_idx, th, tol, SEQ_LEN)
        update_picking_counts(acc.s, s, det_pred, det_true, s_valid, s_idx, th, tol, SEQ_LEN)


@torch.no_grad()
def run_c2f(ckpt, ds, device, args, tols):
    model, _, _ = load_model(ckpt, device)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    accs = [EvalAccumulator() for _ in tols]
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        out = model(batch["x"], batch["t"])
        update_all(
            accs, tols,
            det_pred_from_logits(out["det"], args.det_threshold), batch["det"] > 0.5,
            torch.sigmoid(out["p"]), torch.sigmoid(out["s"]),
            batch["p_valid"] > 0, batch["s_valid"] > 0, batch["p_idx"], batch["s_idx"],
            args.pick_threshold,
        )
    return accs


@torch.no_grad()
def run_seisbench(key, ds, device, args, tols):
    _, cls_name, weights = SB_MODELS[key]
    model = load_sb(cls_name, weights).to(device).eval()
    labels = "".join(getattr(model, "labels", "PSN") or "PSN").upper()
    accs = [EvalAccumulator() for _ in tols]
    for start in range(0, len(ds), args.batch_size):
        samples = [_load_raw_stead(ds, i) for i in range(start, min(start + args.batch_size, len(ds)))]
        x = torch.from_numpy(np.stack([normalize_wave(s["wave"][::-1], "peak") for s in samples])).to(device)  # ENZ → ZNE
        t = lambda k: torch.tensor([s[k] for s in samples], device=device)  # noqa: E731
        out = model(x)
        if key == "eqt":
            det, p, s = (o.squeeze(1) if o.dim() == 3 else o for o in out)
            det_pred = det.amax(-1) >= args.det_threshold
        else:
            p, s = (out[:, 1], out[:, 2]) if labels.startswith("NP") else (out[:, 0], out[:, 1])
            det_pred = torch.maximum(p.amax(-1), s.amax(-1)) >= args.pick_threshold
        update_all(accs, tols, det_pred, t("is_event"), p, s,
                   t("p_valid"), t("s_valid"), t("p_idx"), t("s_idx"), args.pick_threshold)
    return accs


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    tols = [float(x) for x in args.tolerances.split(",")]
    ds = STEADPickingDataset("test", seq_len=SEQ_LEN, load_geometry=False)
    if args.max_test > 0:
        ds.refs = [ds.refs[i] for i in range(args.max_test)]
    print(f"[tol] test n={len(ds)} th={args.pick_threshold} tols={tols}", flush=True)

    out_json = args.output_dir / "tolerance_sensitivity.json"
    report = {"pick_threshold": args.pick_threshold, "det_threshold": args.det_threshold,
              "n_test": len(ds), "tolerances": tols, "models": {}}
    for key in [m.strip() for m in args.models.split(",") if m.strip()]:
        t0 = time.time()
        if key == "c2f":
            label, accs = "c2f v4full", run_c2f(args.c2f_checkpoint, ds, device, args, tols)
        else:
            label, accs = SB_MODELS[key][0], run_seisbench(key, ds, device, args, tols)
        rows = {}
        for tol_sec, acc in zip(tols, accs):
            m = finalize_metrics(acc)
            rows[f"{tol_sec:.1f}"] = m
            print(f"  {label} tol={tol_sec:.1f}s P={m['p_f1']:.4f} S={m['s_f1']:.4f} "
                  f"P_MAE={m['p_mae_sec']:.4f}s S_MAE={m['s_mae_sec']:.4f}s", flush=True)
        report["models"][label] = rows
        print(f"[tol] {label} done ({time.time() - t0:.0f}s)", flush=True)
        out_json.write_text(json.dumps(report, indent=2))
    print(f"[done] → {out_json}", flush=True)


if __name__ == "__main__":
    main()
