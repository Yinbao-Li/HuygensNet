#!/usr/bin/env python3
"""Run pickers on continuous Ridgecrest data (picking/ridgecrest_download.py) → one picks CSV per model.

Identical pipeline for all models: per station, demean + 1–45 Hz zero-phase bandpass (as in the ETHZ/OBS
evaluations), ENZ, 60 s windows with 30 s stride, per-window normalisation inside each model's runner.
A window's P/S probabilities are zeroed if its detection score is < det-threshold (models with a detection
output), the outer `--blind` seconds of each window are ignored (except at the trace ends), and windows are
merged by the per-sample maximum. Picks = local maxima ≥ pick-threshold, at least `--min-sep` s apart.

  python picking/ridgecrest_pick.py --out outputs/ridgecrest/picks
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from obspy import read
from scipy.signal import butter, find_peaks, sosfiltfilt

_REPO = Path(__file__).resolve().parents[1]
for sub in ("", "picking"):
    if str(_REPO / sub) not in sys.path:
        sys.path.insert(0, str(_REPO / sub))

from picking.sb_baselines_stead import load_sb  # noqa: E402
from picking.eval_shift_invariance import load_sbc, run_c2f, run_sb, run_sbc  # noqa: E402
from picking.sweep_seisbench_threshold import MODEL_MAP  # noqa: E402
from picking.sweep_stead_c2f_threshold import load_model  # noqa: E402

FS, T, STRIDE = 100.0, 6000, 3000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wave-dir", type=Path, default=Path("data/ridgecrest/wave"))
    p.add_argument("--c2f", default="imp=checkpoints/huygensnet_c2f.pt,imp_nonoise=outputs/stead_c2f_imp_nonoise/last.pt")
    p.add_argument("--sbc", default="eqt_aug=checkpoints/eqt_aug.pt,pn_aug=checkpoints/phasenet_aug.pt")
    p.add_argument("--seisbench", default="eqt,phasenet")
    p.add_argument("--bandpass", default="1,45")
    p.add_argument("--det-threshold", type=float, default=0.5)
    p.add_argument("--pick-threshold", type=float, default=0.3)
    p.add_argument("--min-sep", type=float, default=1.0)
    p.add_argument("--blind", type=float, default=5.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("outputs/ridgecrest/picks"))
    return p.parse_args()


def load_station(path: Path, band):
    """→ (start UTCDateTime, (3, N) float32 ENZ) or None."""
    st = read(str(path))
    st.merge(method=1, fill_value=0)
    comps = {tr.stats.channel[-1]: tr for tr in st}
    if not all(c in comps for c in "ENZ") or any(abs(comps[c].stats.sampling_rate - FS) > 1e-6 for c in "ENZ"):
        return None
    t0 = max(comps[c].stats.starttime for c in "ENZ")
    t1 = min(comps[c].stats.endtime for c in "ENZ")
    sos = butter(4, band, btype="bandpass", fs=FS, output="sos")
    out = []
    for c in "ENZ":
        tr = comps[c].copy().trim(t0, t1)
        x = tr.data.astype(np.float64)
        x = x - x.mean()
        out.append(sosfiltfilt(sos, x).astype(np.float32))
    n = min(len(x) for x in out)
    return t0, np.stack([x[:n] for x in out])


def windows(x: np.ndarray):
    n = x.shape[1]
    starts = list(range(0, max(n - T, 0) + 1, STRIDE))
    if starts[-1] + T < n:
        starts.append(n - T)
    return np.array(starts), np.stack([x[:, s:s + T] for s in starts])


def run_model(kind, model, w, device, bs):
    if kind == "c2f":
        return run_c2f(model, w, device, bs, -1.0)
    if kind.startswith("sbc:"):
        return run_sbc(model, kind[4:], w, device, bs)
    return run_sb(model, kind, w, device, bs)


def stitch(starts, prob, gate, n, blind):
    out = np.zeros(n, np.float32)
    for k, s in enumerate(starts):
        if not gate[k]:
            continue
        a = 0 if s == 0 else blind
        b = T if s + T >= n else T - blind
        seg = out[s + a:s + b]
        np.maximum(seg, prob[k, a:b], out=seg)
    return out


def main():
    args = parse_args()
    device = torch.device(args.device)
    band = [float(v) for v in args.bandpass.split(",")]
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

    rows = {n: [] for n in models}
    blind = int(args.blind * FS)
    dist = int(args.min_sep * FS)
    for path in sorted(args.wave_dir.glob("*.mseed")):
        net, sta = path.stem.split(".")[:2]
        loaded = load_station(path, band)
        if loaded is None:
            print(f"  [skip] {sta}", flush=True)
            continue
        t0, x = loaded
        starts, w = windows(x)
        n = x.shape[1]
        tic = time.time()
        for name, (kind, model) in models.items():
            with torch.no_grad():
                det, p, s = run_model(kind, model, w, device, args.batch_size)
            gate = np.ones(len(w), bool) if det is None else det.float().numpy() >= args.det_threshold
            for phase, prob in (("P", p), ("S", s)):
                trace = stitch(starts, prob.float().numpy(), gate, n, blind)
                idx, props = find_peaks(trace, height=args.pick_threshold, distance=dist)
                for i, h in zip(idx, props["peak_heights"]):
                    rows[name].append({"network": net, "station": sta, "phase": phase,
                                       "time": str(t0 + i / FS), "prob": float(h)})
        print(f"  [{sta}] windows={len(w)} " + " ".join(
            f"{nm}={sum(r['station'] == sta for r in rows[nm])}" for nm in models) + f" [{time.time() - tic:.0f}s]", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, r in rows.items():
        safe = name.replace("(", "_").replace(")", "")
        pd.DataFrame(r).to_csv(args.out / f"{safe}.csv", index=False)
    print(f"[done] → {args.out}", flush=True)


if __name__ == "__main__":
    main()
