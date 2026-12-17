#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train / evaluate onset pickers on the AEsNet laboratory acoustic-emission dataset.

All models (ours = c2f Huygens picker with the v5 propose_refine recipe, PhaseNet, EQTransformer)
share the dataset, windows, augmentation, schedule length and evaluation. Traces are single-channel
and may hold several AE onsets; evaluation is multi-pick: peaks above the pick threshold (after
non-max suppression) are greedily matched to labels within a tolerance in samples.

    python picking/train_ae_picking.py --model hnf --train-list data_list_train_10.txt --output-dir outputs/ae/hnf_10
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from huygensnet.ae_dataset import AEPickingDataset, gaussian, load_traces, read_list  # noqa: E402

ROOT = Path("/media/bob/Work/aesnet/AEsNet_Dataset")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["hnf", "phasenet", "eqt"], required=True)
    p.add_argument("--material", default="Minusil")
    p.add_argument("--train-list", default="data_list_train.txt")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--samples-per-epoch", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0, help="0 = model default (hnf 5e-4, others 1e-3)")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-sigma", type=float, default=20.0, help="samples")
    p.add_argument("--refine-sigma", type=float, default=10.0, help="samples (hnf refine supervision)")
    p.add_argument("--val-events", type=int, default=1500)
    p.add_argument("--val-noise", type=int, default=1000)
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--det-threshold", type=float, default=0.5)
    p.add_argument("--nms", type=int, default=50, help="samples; min distance between picks")
    p.add_argument("--tolerances", default="10,20,50", help="samples")
    p.add_argument("--select-tol", type=int, default=20)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-only", default=None, help="checkpoint path, or 'pretrained' (zero-shot, needs --init stead)")
    p.add_argument("--eval-name", default="test.json")
    p.add_argument("--dump-per-trace", action="store_true", help="save per-trace counts / AP candidates (.pkl)")
    p.add_argument("--stead-ckpt", type=Path, default=None, help="STEAD c2f checkpoint for --init stead (hnf)")
    p.add_argument("--sb-ckpt", type=Path, default=None,
                   help="--init stead for phasenet/eqt from picking/train_sb_stead_aug.py (ENZ, std) instead of SeisBench weights")
    p.add_argument("--init", choices=["scratch", "stead"], default="scratch",
                   help="stead: start from STEAD-trained 3-component weights (AE on the vertical channel)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


STEAD_HNF = _REPO / "checkpoints/huygensnet_c2f.pt"
PRETRAINED = False  # set in main: STEAD-pretrained 3-component models, AE fed as the vertical channel
SB_CKPT = None


def build(name: str):
    import seisbench.models as sbm
    if name == "hnf":
        from huygensnet.picking_coarse_to_fine import build_c2f_picker
        if PRETRAINED:
            from picking.sweep_stead_c2f_threshold import load_model
            m = load_model(STEAD_HNF, torch.device("cpu"))[0]
            m.train()
            return m
        return build_c2f_picker(channels=1, fusion="propose_refine", wave_input="field",
                                skip_bottleneck=8, time_head_drop=0.15, refine_pool_sec=0.2)
    if PRETRAINED and SB_CKPT is not None:
        from picking.eval_shift_invariance import load_sbc
        m = load_sbc(SB_CKPT, torch.device("cpu"))[1]
        m.train()
        return m
    if PRETRAINED:
        return getattr(sbm, "PhaseNet" if name == "phasenet" else "EQTransformer").from_pretrained("stead")
    if name == "phasenet":
        return sbm.PhaseNet(in_channels=1, classes=2, phases="NP", sampling_rate=100)
    return sbm.EQTransformer(in_channels=1, in_samples=6000, classes=1, phases="P", sampling_rate=100)


def prep(name, x):
    """x (B,T,1) std-normalised → model input. Pretrained: ours ENZ (Z last, std), SeisBench ZNE (Z first, peak)."""
    if not PRETRAINED:
        return x if name == "hnf" else x.transpose(1, 2).contiguous()
    z = torch.zeros_like(x)
    if name == "hnf":
        return torch.cat([z, z, x], dim=-1)
    if SB_CKPT is not None:
        return torch.cat([z, z, x], dim=-1).transpose(1, 2).contiguous()
    x = x / x.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    return torch.cat([x, z, z], dim=-1).transpose(1, 2).contiguous()


def sb_outputs(name, model, wave):
    """→ (det curve | None, p prob, noise prob | None) for SeisBench models."""
    out = model(wave)
    if name == "phasenet":
        if PRETRAINED and SB_CKPT is None:  # labels PSN
            return None, out[:, 0].float(), out[:, 2].float()
        return None, out[:, 1].float(), out[:, 0].float()
    if PRETRAINED:
        det, p, _s = out
    else:
        det, p = out
    return det.float(), p.float(), None


def forward_probs(name, model, x):
    """x (B,T,1) → (det score (B,) | None, p_prob (B,T))."""
    if name == "hnf":
        out = model(prep(name, x))
        return torch.sigmoid(out["det"].float()), torch.sigmoid(out["p"].float())
    det, p, _ = sb_outputs(name, model, prep(name, x))
    return (None if det is None else det.amax(-1)), p


def loss_fn(name, model, batch, args):
    x, tgt, det = batch["x"], batch["p_target"], batch["det"].float()
    if name == "hnf":
        out = model(prep(name, x))
        noise = (det < 0.5).float().unsqueeze(-1)
        rt = batch["p_ref_target"]
        loss = (F.binary_cross_entropy_with_logits(out["det"].float(), det)
                + 2.0 * F.binary_cross_entropy_with_logits(out["p"].float(), tgt)
                + 0.15 * (F.softplus(out["p"].float()) * noise).mean()
                + 0.5 * F.binary_cross_entropy_with_logits(out["p_wave"].float(), tgt)
                + 1.0 * F.binary_cross_entropy_with_logits(out["p_ref"].float(), rt))
        nz = noise.squeeze(-1)
        loss = loss + 0.1 * (F.softplus(out["p"].float().amax(-1)) * nz).sum() / nz.sum().clamp_min(1.0)
        return loss
    d, p, n = sb_outputs(name, model, prep(name, x))
    if name == "phasenet":
        # pretrained S channel is the remainder of the softmax; P and N carry the targets
        return -(tgt * torch.log(p.clamp_min(1e-6)) + (1 - tgt) * torch.log(n.clamp_min(1e-6))).mean()
    return (F.binary_cross_entropy(d.clamp(1e-6, 1 - 1e-6), tgt)
            + F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), tgt))


def peaks(prob: torch.Tensor, th: float, nms: int) -> list[np.ndarray]:
    mx = F.max_pool1d(prob.unsqueeze(1), 2 * nms + 1, 1, nms).squeeze(1)
    keep = (prob >= th) & (prob == mx)
    return [torch.nonzero(k).squeeze(-1).cpu().numpy() for k in keep]


def match(pred: np.ndarray, true: np.ndarray, tol: int):
    if len(pred) == 0 or len(true) == 0:
        return 0, len(pred), len(true), []
    d = np.abs(pred[:, None] - true[None, :])
    pairs = sorted(((d[i, j], i, j) for i in range(len(pred)) for j in range(len(true)) if d[i, j] <= tol))
    ui, uj, res = set(), set(), []
    for dist, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i), uj.add(j)
        res.append(int(pred[i]) - int(true[j]))
    return len(res), len(pred) - len(res), len(true) - len(res), res


def ap_hits(pred: np.ndarray, score: np.ndarray, true: np.ndarray, tol: int) -> np.ndarray:
    """Score-ordered greedy matching (detection-AP convention) → TP flag per prediction."""
    hit = np.zeros(len(pred), bool)
    used = np.zeros(len(true), bool)
    for i in np.argsort(-score):
        if len(true) == 0:
            break
        d = np.abs(true - pred[i]).astype(float)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = hit[i] = True
    return hit


def average_precision(scores: list, hits: list, n_true: int) -> float:
    if n_true == 0 or not scores:
        return 0.0
    s, h = np.concatenate(scores), np.concatenate(hits)
    h = h[np.argsort(-s)]
    tp = np.cumsum(h)
    prec = tp / np.arange(1, len(h) + 1)
    rec = tp / n_true
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


@torch.no_grad()
def evaluate(name, model, loader, device, args):
    model.eval()
    tols = [int(t) for t in args.tolerances.split(",")]
    acc = {t: [0, 0, 0, []] for t in tols}
    per = {t: [] for t in tols}
    ap_s, ap_h, n_true_all = [], {t: [] for t in tols}, 0
    n_true_tr = []
    det_tp = det_fp = det_fn = det_tn = 0
    for batch in loader:
        x = batch["x"].to(device)
        det, prob = forward_probs(name, model, x)
        pk = peaks(prob, args.pick_threshold, args.nms)
        cand = peaks(prob, 0.05, args.nms)
        prob_np = prob.cpu().numpy()
        gate = (det >= args.det_threshold).cpu().numpy() if det is not None else np.ones(len(pk), bool)
        for b in range(len(pk)):
            tr = batch["picks"][b].numpy()
            tr = tr[tr >= 0]
            n_true_all += len(tr)
            n_true_tr.append(len(tr))
            sc = prob_np[b, cand[b]]
            ap_s.append(sc)
            for t in tols:
                ap_h[t].append(ap_hits(cand[b], sc, tr, t))
            pred = pk[b] if gate[b] else np.zeros(0, np.int64)
            true = batch["picks"][b].numpy()
            true = true[true >= 0]
            has_pred, has_true = len(pred) > 0, len(true) > 0
            det_tp += has_pred and has_true
            det_fp += has_pred and not has_true
            det_fn += (not has_pred) and has_true
            det_tn += (not has_pred) and (not has_true)
            for t in tols:
                tp, fp, fn, res = match(pred, true, t)
                a = acc[t]
                a[0] += tp; a[1] += fp; a[2] += fn; a[3].extend(res)
                per[t].append((tp, fp, fn))
    out = {"det_f1": 2 * det_tp / max(1, 2 * det_tp + det_fp + det_fn),
           "det_counts": [det_tp, det_fp, det_fn, det_tn]}
    for t, (tp, fp, fn, res) in acc.items():
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        out[f"tol{t}"] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(1e-9, pr + rc),
                          "mae": float(np.mean(np.abs(res))) if res else None, "n_true": tp + fn,
                          "ap": average_precision(ap_s, ap_h[t], n_true_all)}
    if getattr(args, "dump_per_trace", False):
        out["_per_trace"] = {"counts": {t: np.array(per[t], np.int32) for t in tols}, "scores": ap_s,
                             "hits": ap_h, "n_true": np.array(n_true_tr, np.int32)}
    return out


def add_refine_target(batch, sigma):
    picks = batch["picks"].numpy()
    T = batch["p_target"].shape[-1]
    batch["p_ref_target"] = torch.from_numpy(np.stack([gaussian(p[p >= 0], T, sigma) for p in picks]))
    return batch


def make_eval_sets(args, noise_pool):
    sets = {}
    for mat in ["Minusil", "Glass_beads"]:
        h5 = ROOT / mat / f"{mat}_dataset.h5"
        ev = read_list(ROOT / mat / "data_list_test.txt")
        nz = read_list(ROOT / mat / "data_list_testNOISE.txt")
        sets[f"{mat}_test"] = AEPickingDataset(h5, ev, nz, label_sigma=args.label_sigma, seed=args.seed + 7,
                                               noise_pool=noise_pool if mat == args.material else None)
    return sets


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    global PRETRAINED, STEAD_HNF, SB_CKPT
    PRETRAINED = args.init == "stead"
    SB_CKPT = args.sb_ckpt
    if args.stead_ckpt is not None:
        STEAD_HNF = args.stead_ckpt
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_only is None:
        (args.output_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    mat = args.material
    h5 = ROOT / mat / f"{mat}_dataset.h5"

    full = read_list(ROOT / mat / "data_list_train.txt")
    noise_all = read_list(ROOT / mat / "data_list_trainNOISE.txt")
    rng = np.random.default_rng(12345)
    val_ev = set(rng.choice(full, size=args.val_events, replace=False).tolist())
    val_nz = set(rng.choice(noise_all, size=args.val_noise, replace=False).tolist())
    tl_path = Path(args.train_list) if Path(args.train_list).is_absolute() else ROOT / mat / args.train_list
    train_ev = [n for n in read_list(tl_path) if n not in val_ev]
    train_nz = [n for n in noise_all if n not in val_nz]
    print(f"[ae] {mat} train events={len(train_ev)} noise={len(train_nz)} | val {len(val_ev)}/{len(val_nz)}",
          flush=True)

    t0 = time.time()
    train_ds = AEPickingDataset(h5, train_ev, train_nz, label_sigma=args.label_sigma, augment=True,
                                samples_per_epoch=args.samples_per_epoch, seed=args.seed)
    pool = (train_ds.nz_w, [])
    val_ds = AEPickingDataset(h5, sorted(val_ev), sorted(val_nz), label_sigma=args.label_sigma,
                              seed=args.seed + 3, noise_pool=pool)
    print(f"[ae] loaded in {time.time() - t0:.0f}s", flush=True)

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    model = build(args.model).to(device)
    print(f"[ae] model={args.model} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    if args.eval_only is None:
        lr0 = args.lr or (5e-4 if args.model == "hnf" else 1e-3) * (0.3 if PRETRAINED else 1.0)
        opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=args.weight_decay)
        best, history = -1.0, []
        for epoch in range(1, args.epochs + 1):
            if epoch <= args.warmup:
                lr = lr0 * epoch / args.warmup
            else:
                prog = (epoch - args.warmup) / max(1, args.epochs - args.warmup)
                lr = 0.5 * lr0 * (1 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g["lr"] = lr
            train_ds.set_epoch(epoch)
            loader = DataLoader(train_ds, shuffle=False, drop_last=True, persistent_workers=False, **kw)
            model.train()
            tl, n, t1 = 0.0, 0, time.time()
            for batch in loader:
                if args.model == "hnf":
                    batch = add_refine_target(batch, args.refine_sigma)
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=args.model == "hnf", dtype=torch.bfloat16):
                    loss = loss_fn(args.model, model, batch, args)
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tl += float(loss.detach()); n += 1
            va = evaluate(args.model, model, val_loader, device, args)
            score = va[f"tol{args.select_tol}"]["f1"]
            row = {"epoch": epoch, "lr": lr, "loss": tl / max(1, n), "val": va}
            history.append(row)
            (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "args": vars(args)},
                       args.output_dir / "last.pt")
            if score > best:
                best = score
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "args": vars(args)},
                           args.output_dir / "best.pt")
            print(f"ep{epoch:02d} lr={lr:.2e} loss={tl / max(1, n):.4f} val det_f1={va['det_f1']:.4f} "
                  + " ".join(f"F1@{t}={va[f'tol{t}']['f1']:.4f}" for t in args.tolerances.split(","))
                  + f" ({time.time() - t1:.0f}s)", flush=True)
        ckpt = args.output_dir / "best.pt"
    else:
        ckpt = args.eval_only

    if ckpt == "pretrained":
        state = {"epoch": 0}
    else:
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
    report = {"checkpoint": str(ckpt), "init": args.init, "epoch": state.get("epoch"), "results": {}}
    for name, ds in make_eval_sets(args, pool).items():
        r = evaluate(args.model, model, DataLoader(ds, shuffle=False, **kw), device, args)
        pt = r.pop("_per_trace", None)
        if pt is not None:
            with open(args.output_dir / f"{Path(args.eval_name).stem}_{name}_per_trace.pkl", "wb") as f:
                pickle.dump(pt, f)
        report["results"][name] = r
        print(f"[test] {name:18s} det_f1={r['det_f1']:.4f} " + " ".join(
            f"@{t}: P={r[f'tol{t}']['precision']:.3f} R={r[f'tol{t}']['recall']:.3f} F1={r[f'tol{t}']['f1']:.4f}"
            for t in args.tolerances.split(",")) + "  AP " + " ".join(
            f"@{t}={r[f'tol{t}']['ap']:.4f}" for t in args.tolerances.split(",")), flush=True)
        (args.output_dir / args.eval_name).write_text(json.dumps(report, indent=2))
    print(f"[done] → {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
