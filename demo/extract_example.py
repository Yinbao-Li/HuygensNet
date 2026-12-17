#!/usr/bin/env python3
"""Run the HuygensNet picker on one STEAD validation trace and save everything the picking animation needs.

Needs STEAD (set $HUYGENSNET_STEAD). The output demo/data/stead_example.npz is shipped with the repository,
so demo/make_gifs.py runs without STEAD.

  HUYGENSNET_STEAD=/path/to/STEAD python demo/extract_example.py
"""
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from huygensnet.stead_picking_dataset import STEADPickingDataset  # noqa: E402
from picking.sweep_stead_c2f_threshold import load_model  # noqa: E402


def main(seed=11):
    model = load_model(REPO / "checkpoints/huygensnet_c2f.pt", torch.device("cpu"))[0].eval()
    ds = STEADPickingDataset("val", seq_len=6000, load_geometry=False)
    rng = np.random.default_rng(seed)
    cand = [r for r in (ds.refs[i] for i in rng.permutation(len(ds))[:4000])
            if r.is_event == 1 and r.p_sample and r.s_sample and 600 < r.p_sample and r.s_sample - r.p_sample > 600
            and r.s_sample < 5400]
    r = cand[0]
    w = np.asarray(ds._get_handle(r.chunk)["data"][r.trace_name][()], dtype=np.float32).T
    x = torch.from_numpy(w[None])
    x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
    t = torch.linspace(0.0, 60.0, 6000).view(1, 6000, 1)
    with torch.no_grad():
        o = model(x.transpose(1, 2).contiguous(), t)
    sig = {k: torch.sigmoid(o[k].float())[0].numpy().astype(np.float16) for k in ("p", "s", "p_wave", "s_wave")}
    out = REPO / "demo/data/stead_example.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, wave=w.astype(np.float16), p_ref=r.p_sample, s_ref=r.s_sample,
                        trace_name=r.trace_name, **sig)
    print("wrote", out, r.trace_name)


if __name__ == "__main__":
    main()
