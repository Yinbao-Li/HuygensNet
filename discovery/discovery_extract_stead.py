#!/usr/bin/env python3
"""Per-trace features on the STEAD regional panel (discovery/data/shape_labels/socal/panel_selection.csv) for the
H8 (coda) / H9 (ρ beyond envelope) tests of outputs/discovery/PREREGISTRATION.md. STEAD test-split traces are dropped.

  ours     : ρ(t) (coarse, every 5th bin), ρ window summaries (pre-P, P→S, S→S+2 s, coda S+2→S+15 s mean and slope),
             P-branch field at P, S-branch field at S.
  pn       : PhaseNet (same-augmentation) decoder activations at P and S.
  classical: log 3-component envelope on the same grid as ρ, coda decay slope and Qc-style slope (catalogue-S timed),
             window energies, S/P ratio, SNR, STA/LTA, dominant frequencies.

  python discovery/discovery_extract_stead.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from huygensnet.stead_picking_dataset import STEAD_DIR, TEST_SPLIT  # noqa: E402
from discovery.discovery_extract_ridgecrest import PNHook, c2f_features  # noqa: E402
from picking.eval_shift_invariance import load_sbc  # noqa: E402
from picking.sweep_stead_c2f_threshold import load_model  # noqa: E402

FS, T = 100.0, 6000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=Path("discovery/data/shape_labels/socal/panel_selection.csv"))
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/huygensnet_c2f.pt"))
    p.add_argument("--pn", type=Path, default=Path("checkpoints/phasenet_aug.pt"))
    p.add_argument("--out", type=Path, default=Path("outputs/discovery/stead_features.npz"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def dom_freq(x):
    if len(x) < 32:
        return np.nan
    s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return float((f * s).sum() / (s.sum() + 1e-12))


def classical(w, p, s):
    """w (3, T) raw STEAD trace; p, s sample indices."""
    e = (w.astype(np.float64) ** 2).sum(0)
    env = np.convolve(e, np.ones(50) / 50, "same") + 1e-20
    le = np.log10(env)
    noise = env[max(0, p - 400):p - 20].mean()
    d = {"snr_p": float(np.log10(env[p:p + 200].mean() / noise)),
         "snr_s": float(np.log10(env[s:s + 200].mean() / noise)),
         "log_sp": float(np.log10(env[s:s + 200].mean() / env[p:p + 200].mean())),
         "log_e_ps": float(np.log10(env[p:s].mean())) - float(np.log10(env[s:s + 200].mean())),
         "sp_time": float((s - p) / FS),
         "dom_f_p": dom_freq(w[2, p:p + 200]), "dom_f_s": dom_freq(w[:2, s:s + 200].mean(0))}
    sta = np.convolve(e, np.ones(50) / 50, "same")
    lta = np.convolve(e, np.ones(500) / 500, "same") + 1e-20
    d["stalta_p"] = float(np.log10((sta / lta)[max(0, p - 20):p + 50].max()))
    a, b = s + 200, min(T - 50, s + 1500)
    if b - a > 300:
        tt = np.arange(a, b) / FS
        d["coda_slope"] = float(np.polyfit(tt, le[a:b], 1)[0])
        tl = (np.arange(a, b) - p) / FS
        d["qc_slope"] = float(np.polyfit(tt, np.log(np.sqrt(env[a:b])) + np.log(tl), 1)[0])
        d["log_e_coda"] = float(np.log10(env[a:b].mean() / env[s:s + 200].mean()))
    else:
        d["coda_slope"] = d["qc_slope"] = d["log_e_coda"] = np.nan
    return d, le[::40].astype(np.float32)


def main():
    args = parse_args()
    device = torch.device(args.device)
    panel = pd.read_csv(args.panel)
    panel = panel[~panel.trace_name.isin(TEST_SPLIT) & panel.s_arrival_sample.notna()].reset_index(drop=True)
    model = load_model(args.ckpt, device)[0].eval()
    _, pn = load_sbc(args.pn, device)
    hook = PNHook(pn)
    h5 = {}

    def wave(c, name):
        if c not in h5:
            h5[c] = h5py.File(STEAD_DIR / f"chunk{c}_eofextract" / f"chunk{c}.hdf5", "r")
        return np.asarray(h5[c]["data"][name][()], dtype=np.float32).T

    rows, RHO, ENV, PF, SF, PNF = [], [], [], [], [], []
    cb = lambda i: min(model.coarse_len - 1, i * model.coarse_len // T)
    for k0 in range(0, len(panel), args.batch_size):
        chunk = panel.iloc[k0:k0 + args.batch_size]
        W = np.stack([wave(int(r.chunk), r.trace_name) for r in chunk.itertuples()])
        x = torch.from_numpy(W).to(device)
        x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
        o = c2f_features(model, x)
        P = chunk.p_arrival_sample.astype(int).to_numpy()
        S = chunk.s_arrival_sample.astype(int).clip(upper=T - 201).to_numpy()
        pn_p = hook.run(pn, x, P.tolist()).cpu().numpy()
        pn_s = hook.run(pn, x, S.tolist()).cpu().numpy()
        for k, r in enumerate(chunk.itertuples()):
            p, s = int(P[k]), int(S[k])
            rho = o["rho"][k].cpu().numpy().astype(np.float64)
            cp, cs = cb(p), cb(s)
            c2, c15 = cb(min(T - 1, s + 200)), cb(min(T - 1, s + 1500))
            rec = {"trace_name": r.trace_name,
                   "rho_pre": float(rho[:max(1, cp - 5)].mean()), "rho_ps": float(rho[cp:max(cp + 1, cs)].mean()),
                   "rho_s": float(rho[cs:c2 + 1].mean()), "rho_coda": float(rho[c2:c15 + 1].mean()),
                   "rho_coda_slope": float(np.polyfit(np.arange(c15 - c2 + 1), rho[c2:c15 + 1], 1)[0]) if c15 - c2 > 5 else np.nan,
                   "p_gate": float(torch.sigmoid(o["p_wave"][k, p])), "s_gate": float(torch.sigmoid(o["s_wave"][k, s])),
                   "p_r": float(o["p_ref"][k, p]), "s_r": float(o["s_ref"][k, s])}
            cl, le = classical(W[k], p, s)
            rec.update(cl)
            rows.append(rec)
            RHO.append(rho[::5].astype(np.float32))
            ENV.append(le)
            PF.append(torch.cat([o["p_real"][k, cp], o["p_imag"][k, cp]]).cpu().numpy())
            SF.append(torch.cat([o["s_real"][k, cs], o["s_imag"][k, cs]]).cpu().numpy())
            PNF.append(np.concatenate([pn_p[k], pn_s[k]]))
        if (k0 // args.batch_size) % 20 == 0:
            print(f"  {k0 + len(chunk)}/{len(panel)}", flush=True)
    df = panel.merge(pd.DataFrame(rows), on="trace_name")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out.with_suffix(".csv"), index=False)
    np.savez_compressed(args.out, rho=np.stack(RHO), env=np.stack(ENV), pf=np.stack(PF), sf=np.stack(SF), pn=np.stack(PNF))
    print(f"[done] {len(df)} rows → {args.out}", flush=True)


if __name__ == "__main__":
    main()
