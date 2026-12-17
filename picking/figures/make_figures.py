#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild the picking figures (picking/figures/*.pdf) from the saved result files in picking/results/.

Nothing here re-evaluates a test set except fig_example (one STEAD *val* trace through the model;
skipped automatically when STEAD is not available).

  python picking/figures/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
FIG = Path(__file__).resolve().parent

F = REPO / "picking/results"
IMP, OFF, CTL, INT = F / "improve", F / "official_fix", F / "controls", F / "interp"
RES = F

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                     "legend.fontsize": 7, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300})

MODELS = ["Ours", "EQT-aug", "PN-aug", "EQT", "PN"]
COLORS = {"Ours": "#c0392b", "EQT-aug": "#2471a3", "PN-aug": "#229954", "EQT": "#7fb3d5", "PN": "#82e0aa"}
STYLE = {"Ours": "-", "EQT-aug": "-", "PN-aug": "-", "EQT": "--", "PN": "--"}


def load(p):
    return json.loads(Path(p).read_text())


def res(path, key):
    return load(path)["results"].get(key)


def cross_domain():
    """dataset → model → result dict (tol → metrics)."""
    sets = {
        "ETHZ": (IMP / "ethz_test.json", CTL / "aug_ethz_test.json", OFF / "ethz_test.json"),
        "ETHZ raw": (IMP / "ethz_test_raw.json", CTL / "aug_ethz_test_raw.json", OFF / "ethz_test_raw.json"),
        "OBS": (IMP / "obs_test.json", CTL / "aug_obs_test.json", OFF / "obs_test.json"),
        "OBS raw": (IMP / "obs_test_raw.json", None, OFF / "obs_test_raw.json"),
    }
    out = {}
    for ds, (ours, aug, off) in sets.items():
        out[ds] = {"Ours": res(ours, "imp_last"),
                   "EQT-aug": res(aug, "eqt_aug") if aug else None,
                   "PN-aug": res(aug, "pn_aug") if aug else None,
                   "EQT": res(off, "EQT(STEAD)"), "PN": res(off, "PhaseNet(STEAD)")}
    return out


# ---------------------------------------------------------------------------------------------------- figures
def box(ax, xy, w, h, text, fc):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.04", fc=fc, ec="0.3", lw=0.6))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=6.5)


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.7, color="0.25", **kw))


def fig_arch():
    phys, cnn, fuse, io = "#f8c58f", "#a9c8ee", "#b9e2b0", "#e3e3e3"
    fig, ax = plt.subplots(figsize=(7.1, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    box(ax, (0.1, 2.1), 1.3, 0.8, "Input\n6000 × 3 (ENZ)\n60 s @ 100 Hz", io)
    box(ax, (1.8, 2.0), 1.6, 1.0, "Multi-scale CNN\nencoder\n/1, /4, /8", cnn)
    box(ax, (3.9, 3.6), 1.9, 1.0, "Shared Huygens–Fresnel\npropagation × 3\n(750 bins, causal 15 s)", phys)
    box(ax, (6.2, 3.6), 1.7, 1.0, "P / S branch\npropagation × 3\n(per branch)", phys)
    box(ax, (8.3, 3.6), 1.6, 1.0, "Physics proposal\n$w'$ (wave-field\nhead, upsampled)", phys)
    box(ax, (3.9, 0.3), 1.9, 1.0, "Skip features\n1500 × 64, 6000 × 8", cnn)
    box(ax, (6.2, 0.3), 1.7, 1.0, "Coarse→fine fusion\n+ timing CNN\nrefinement $r$", fuse)
    box(ax, (8.3, 1.9), 1.6, 1.3, "Proposal–refine\nfusion\n$w' + \\sigma(w')\\,R\\tanh(r/R)$\n→ P, S prob.", fuse)
    box(ax, (3.9, 2.15), 1.9, 0.7, "Medium term $\\rho(t)$\n(attenuation)", phys)
    box(ax, (6.8, 2.15), 1.1, 0.7, "Detection\nhead", phys)
    arrow(ax, (1.4, 2.5), (1.8, 2.5))
    arrow(ax, (3.4, 2.8), (3.9, 4.0))
    arrow(ax, (3.4, 2.2), (3.9, 0.9))
    arrow(ax, (3.4, 2.5), (3.9, 2.5))
    arrow(ax, (4.85, 2.85), (4.85, 3.6))
    arrow(ax, (5.8, 4.1), (6.2, 4.1))
    arrow(ax, (7.9, 4.1), (8.3, 4.1))
    arrow(ax, (5.8, 0.8), (6.2, 0.8))
    arrow(ax, (6.45, 3.6), (6.45, 1.3))
    arrow(ax, (5.8, 3.75), (6.8, 2.6))
    arrow(ax, (9.1, 3.6), (9.1, 3.2))
    arrow(ax, (7.9, 0.9), (8.6, 1.9))
    ax.text(5.0, 4.85, "Physics path: decides whether and roughly where a phase is", ha="center", fontsize=7,
            color="#a0522d")
    ax.text(5.0, 0.05, "CNN path: sub-second timing only (bounded, gated by the proposal)", ha="center", fontsize=7,
            color="#1f4e79")
    fig.savefig(FIG / "arch.pdf")
    plt.close(fig)


def kernel_mag(tau, c, gamma, omega, alpha):
    cos = c * tau / np.sqrt((c * tau) ** 2 + alpha ** 2 * tau + 1e-6)
    return (omega / (2 * np.pi)) / (tau + 1e-6) * 0.5 * (1 + cos) * np.exp(-gamma * tau ** 2)


def fig_interp():
    kp = load(INT / "kernel_params.json")["imp"]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.1))
    tau = np.linspace(0.08, 15, 600)
    for ax, br, title in zip(axs[:2], ("p_layers", "s_layers"), ("(a) P-branch kernels", "(b) S-branch kernels")):
        for i, L in enumerate(kp[br]):
            k = kernel_mag(tau, L["c"], L["gamma"], L["omega"], L["obliquity_alpha"])
            ax.semilogy(tau, k / k[0], label=f"layer {i + 1}: $\\gamma$={L['gamma']:.3f}, 90% mem. {L['mem90_s']:.1f} s")
        ax.set_ylim(1e-4, 1.2)
        ax.set_xlabel("lag $\\tau$ (s)")
        ax.set_title(title, fontsize=8)
        ax.legend(fontsize=5.5, loc="lower left")
    axs[0].set_ylabel("$|K(\\tau)|$ (normalised)")
    full = load(INT / "win_full.json")["val"]["none"]["0.5"] if (INT / "win_full.json").exists() else None
    ws = [1.5, 3, 6, 9]
    ax = axs[2]
    for br, mk in (("s", "o"), ("p", "s")):
        pf = [load(INT / f"win_{br}{w:g}.json")["val"]["none"]["0.5"]["p_f1"] for w in ws]
        sf = [load(INT / f"win_{br}{w:g}.json")["val"]["none"]["0.5"]["s_f1"] for w in ws]
        if full:
            pf, sf = pf + [full["p_f1"]], sf + [full["s_f1"]]
        x = ws + ([15] if full else [])
        lab = "S branch truncated" if br == "s" else "P branch truncated"
        ax.plot(x, pf, mk + "-", color="#2471a3", ms=3, label=f"{lab}: P F1", alpha=1 if br == "p" else 0.45)
        ax.plot(x, sf, mk + "--", color="#c0392b", ms=3, label=f"{lab}: S F1", alpha=1 if br == "s" else 0.45)
    ax.set_xlabel("inference window (s)")
    ax.set_ylabel("F1 (0.5 s)")
    ax.set_title("(c) Memory truncation", fontsize=8)
    ax.legend(fontsize=5.3, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "interp.pdf")
    plt.close(fig)


def fig_snr():
    d = load(RES / "snr_curve_test.json")
    keys = {"Ours": "ours", "EQT-aug": "eqt_aug", "PN-aug": "pn_aug", "EQT": "EQT(STEAD)", "PN": "PhaseNet(STEAD)"}
    levels = ["clean", "20", "10", "5", "0", "-5"]
    x = np.arange(len(levels))
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.9), sharey=True)
    for ax, (ph, tol) in zip(axs, (("p", "0.5"), ("s", "0.5"), ("p", "0.1"), ("s", "0.1"))):
        for m in MODELS:
            r = d["results"][keys[m]]
            ax.plot(x, [r[s][tol][f"{ph}_f1"] for s in levels], STYLE[m], color=COLORS[m], marker="o", ms=2.5, label=m)
        ax.set_xticks(x, ["clean", "20", "10", "5", "0", "−5"])
        ax.set_xlabel("SNR (dB)")
        ax.set_title(f"{ph.upper()}, {tol} s", fontsize=8)
        ax.grid(alpha=0.3, lw=0.4)
    axs[0].set_ylabel("F1")
    axs[0].legend(loc="lower left", fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "snr.pdf")
    plt.close(fig)
    return d


def fig_ae():
    st = load(F / "ae_zs_stats.json")
    keys = {"Ours": "ours", "EQT-aug": "eqt_aug", "PN-aug": "pn_aug", "EQT": "eqt_official", "PN": "pn_official"}
    tols = ["tol10", "tol20", "tol50"]
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.9))
    w = 0.16
    for j, (ds, met) in enumerate((("Minusil_test", "f1"), ("Minusil_test", "ap"),
                                   ("Glass_beads_test", "f1"), ("Glass_beads_test", "ap"))):
        ax = axs[j]
        for i, m in enumerate(MODELS):
            v = [st[ds][t][keys[m]][met]["mean"] for t in tols]
            ci = [st[ds][t][keys[m]][met]["ci"] for t in tols]
            err = np.array([[vv - c[0] for vv, c in zip(v, ci)], [c[1] - vv for vv, c in zip(v, ci)]])
            ax.bar(np.arange(3) + (i - 2) * w, v, w, color=COLORS[m], yerr=err, error_kw={"lw": 0.5}, label=m,
                   hatch="//" if STYLE[m] == "--" else None, edgecolor="white", lw=0)
        ax.set_xticks(range(3), ["1.6 µs", "3.2 µs", "8 µs"])
        ax.set_ylim(0, 0.9)
        ax.set_title(f"{'Quartz powder' if ds.startswith('Minusil') else 'Glass beads'}: {met.upper()}", fontsize=8)
    axs[0].set_ylabel("score")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(FIG / "ae.pdf")
    plt.close(fig)
    return st


def fig_ridgecrest():
    rc = load(F / "ridgecrest_pick_eval.json")
    keys = {"Ours": "imp", "EQT-aug": "eqt_aug", "PN-aug": "pn_aug", "EQT": "EQT_STEAD", "PN": "PhaseNet_STEAD"}
    tols = ["0.05", "0.1", "0.2", "0.5", "1.0"]
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.8), sharey=True)
    for ax, ph in zip(axs, "PS"):
        for m in MODELS:
            r = rc["models"][keys[m]][ph]
            ax.plot([float(t) for t in tols], [r[f"recall@{t}"][0] for t in tols], STYLE[m], marker="o", ms=2.5,
                    color=COLORS[m], label=m)
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1"])
        ax.set_xlabel("tolerance (s)")
        ax.set_title(f"{ph} ({rc['n_ref'][ph]} analyst picks)", fontsize=7.5)
        ax.grid(alpha=0.3, lw=0.4)
    axs[0].set_ylabel("recall of analyst picks")
    axs[1].legend(fontsize=5.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "ridgecrest.pdf")
    plt.close(fig)
    return rc


def fig_example(seed=11):
    import torch

    from huygensnet.stead_picking_dataset import STEADPickingDataset
    from picking.sweep_stead_c2f_threshold import load_model

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(REPO / "checkpoints/huygensnet_c2f.pt", dev)[0]
    ds = STEADPickingDataset("val", seq_len=6000, load_geometry=False)
    rng = np.random.default_rng(seed)
    cand = [r for r in (ds.refs[i] for i in rng.permutation(len(ds))[:4000])
            if r.is_event == 1 and r.p_sample and r.s_sample and 600 < r.p_sample and r.s_sample - r.p_sample > 600
            and r.s_sample < 5400]
    r = cand[0]
    w = np.asarray(ds._get_handle(r.chunk)["data"][r.trace_name][()], dtype=np.float32).T
    x = torch.from_numpy(w[None]).to(dev)
    x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
    t = torch.linspace(0.0, 60.0, 6000, device=dev).view(1, 6000, 1)
    with torch.no_grad():
        o = model(x.transpose(1, 2).contiguous(), t)
    sig = lambda k: torch.sigmoid(o[k].float())[0].cpu().numpy()  # noqa: E731
    tt = np.arange(6000) / 100
    fig, axs = plt.subplots(4, 1, figsize=(3.5, 3.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1, 1]})
    for c, (lab, col) in enumerate(zip("ENZ", ("0.55", "0.35", "0.1"))):
        axs[0].plot(tt, w[c] / np.abs(w[c]).max() + 2.2 * (2 - c), color=col, lw=0.4)
        axs[0].text(-1, 2.2 * (2 - c), lab, ha="right", va="center", fontsize=7)
    axs[0].set_yticks([])
    rows = (("p_wave", "s_wave", "(b) physics proposal $\\sigma(w')$"),
            ("p_ref", "s_ref", "(c) CNN refinement $\\sigma(r)$"),
            ("p", "s", "(d) fused output"))
    for ax, (kp, ks, title) in zip(axs[1:], rows):
        ax.plot(tt, sig(kp), color="#2471a3", lw=0.8, label="P")
        ax.plot(tt, sig(ks), color="#c0392b", lw=0.8, label="S")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(title, fontsize=7, loc="left", pad=1)
    for ax in axs:
        ax.axvline(r.p_sample / 100, color="#2471a3", ls=":", lw=0.6)
        ax.axvline(r.s_sample / 100, color="#c0392b", ls=":", lw=0.6)
    axs[0].set_title("(a) STEAD validation trace (dotted: analyst P / S)", fontsize=7, loc="left", pad=1)
    axs[1].legend(fontsize=6, loc="upper right")
    axs[-1].set_xlabel("time (s)")
    fig.tight_layout(h_pad=0.3)
    fig.savefig(FIG / "example.pdf")
    plt.close(fig)
    return r.trace_name


def main():
    fig_arch()
    fig_interp()
    snr = fig_snr()
    fig_ae()
    fig_ridgecrest()
    from huygensnet.stead_picking_dataset import STEAD_DIR
    if (STEAD_DIR / "test.npy").exists():
        print("[example trace]", fig_example())
    else:
        print("[example] STEAD not found; kept the shipped example.pdf")
    print("[figs]", sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
