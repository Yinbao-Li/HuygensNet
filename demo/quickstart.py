#!/usr/bin/env python3
"""Pick P and S on a 3-component, 100 Hz, 60 s window with the released HuygensNet checkpoint (CPU is fine).

  python demo/quickstart.py                       # runs on the bundled STEAD example
  python demo/quickstart.py my_trace.npy          # your own array, shape (3, 6000), channels E, N, Z
"""
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from picking.sweep_stead_c2f_threshold import load_model  # noqa: E402


def pick(wave: np.ndarray, model, threshold: float = 0.5, fs: float = 100.0):
    """wave: (3, 6000) float array. Returns {'P': (time_s, prob) or None, 'S': ...} and the probability traces."""
    x = torch.as_tensor(np.asarray(wave, dtype=np.float32))[None]
    x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
    n = x.shape[-1]
    t = torch.linspace(0.0, n / fs, n).view(1, n, 1)
    with torch.no_grad():
        o = model(x.transpose(1, 2).contiguous(), t)
    prob = {ph: torch.sigmoid(o[k].float())[0].numpy() for ph, k in (("P", "p"), ("S", "s"))}
    picks = {ph: ((int(np.argmax(v)) / fs, float(v.max())) if v.max() >= threshold else None) for ph, v in prob.items()}
    return picks, prob


def main():
    model = load_model(REPO / "checkpoints/huygensnet_c2f.pt", torch.device("cpu"))[0].eval()
    n_params = sum(p.numel() for p in model.parameters())
    if len(sys.argv) > 1:
        wave, ref = np.load(sys.argv[1]), None
    else:
        d = np.load(REPO / "demo/data/stead_example.npz")
        wave, ref = d["wave"].astype(np.float32), (int(d["p_ref"]) / 100, int(d["s_ref"]) / 100)
    picks, _ = pick(wave, model)
    print(f"HuygensNet c2f picker, {n_params:,} parameters")
    for ph, v in picks.items():
        msg = "no pick" if v is None else f"{v[0]:6.2f} s  (p = {v[1]:.2f})"
        if ref is not None:
            msg += f"   analyst {ref[0 if ph == 'P' else 1]:.2f} s"
        print(f"  {ph}: {msg}")


if __name__ == "__main__":
    main()
