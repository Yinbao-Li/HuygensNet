#!/usr/bin/env python3
"""Architecture diagram of the HuygensNet coarse-to-fine picker (picking/figures/arch.{pdf,png}).

  python picking/figures/arch_diagram.py

Layout: waveform -> shared encoder, then two lanes. The physics lane (Huygens-Fresnel propagation) proposes whether
and roughly where a phase is; the CNN lane may only move that proposal inside a bounded, gated margin.
Edit PAL for colours and the BOX_* tables for wording.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent
PAL = {
    "ink": "#0F172A", "muted": "#64748B", "edge": "#CBD5E1",
    "phys": "#F97316", "phys_bg": "#FFF7ED", "phys_lane": "#FFFBF5",
    "cnn": "#2563EB", "cnn_bg": "#EFF6FF", "cnn_lane": "#F8FBFF",
    "fuse": "#16A34A", "fuse_bg": "#F0FDF4", "io_bg": "#F8FAFC",
    "P": "#0EA5E9", "S": "#EC4899",
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def card(ax, x, y, w, h, title, sub, color, bg, glyph=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc=bg, ec=color, lw=1.3,
                                zorder=3))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.09), w, 0.09, boxstyle="round,pad=0,rounding_size=0.04", fc=color,
                                ec="none", zorder=4))
    ty = y + h - 0.36
    ax.text(x + 0.18, ty, title, ha="left", va="center", fontsize=9.2, weight="bold", color=PAL["ink"], zorder=5)
    ax.text(x + 0.18, ty - 0.34, sub, ha="left", va="top", fontsize=7.6, color=PAL["muted"], zorder=5,
            linespacing=1.35)
    if glyph is not None:
        glyph(ax, x, y, w, h)


def arrow(ax, a, b, color=None, rad=0.0, lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=lw, color=color or PAL["muted"],
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=2, shrinkA=2, shrinkB=2))


# ---------------------------------------------------------------- small glyphs drawn inside cards
def g_wave(ax, x, y, w, h):
    t = np.linspace(0, 1, 400)
    rng = np.random.default_rng(3)
    for k, col in enumerate(("#94A3B8", "#64748B", "#334155")):
        env = 0.02 + 0.9 * np.exp(-((t - 0.28) / 0.03) ** 2 * 0.5) * (t > 0.25) + 1.0 * np.exp(-(t - 0.6) * 6) * (t > 0.58)
        sig = rng.normal(0, 1, t.size) * env
        sig = sig / (np.abs(sig).max() + 1e-9)
        ax.plot(x + 0.18 + t * (w - 0.36), y + 0.32 + k * 0.32 + 0.12 * sig, color=col, lw=0.6, zorder=5)


def g_kernel(ax, x, y, w, h):
    tau = np.linspace(0.001, 1, 300)
    k = np.exp(-3.2 * tau) * np.cos(16 * tau) * (1 - np.exp(-tau / 0.02))
    k = k / np.abs(k).max()
    x0, y0, ww = x + 0.18, y + 0.62, w - 0.36
    ax.fill_between(x0 + tau * ww, y0, y0 + 0.42 * k, color=PAL["phys"], alpha=0.25, lw=0, zorder=5)
    ax.plot(x0 + tau * ww, y0 + 0.42 * k, color=PAL["phys"], lw=1.1, zorder=6)
    ax.plot([x0, x0 + ww], [y0, y0], color=PAL["edge"], lw=0.6, zorder=5)
    ax.text(x0 + ww, y0 - 0.1, "lag τ ≥ 0 (causal)", ha="right", va="top", fontsize=6.4, color=PAL["muted"], zorder=6)


def g_scales(ax, x, y, w, h):
    for k, (frac, col) in enumerate(((1.0, "#94A3B8"), (0.5, "#64748B"), (0.25, "#334155"))):
        n = int(24 * frac)
        ww = (w - 0.36) / 24
        for i in range(n):
            ax.add_patch(FancyBboxPatch((x + 0.18 + i * ww * 24 / n, y + 0.3 + k * 0.3), ww * 24 / n * 0.8, 0.2,
                                        boxstyle="round,pad=0,rounding_size=0.03", fc=col, ec="none", zorder=5))


def g_bump(color):
    def f(ax, x, y, w, h):
        t = np.linspace(0, 1, 200)
        x0, y0, ww = x + 0.18, y + 0.3, w - 0.36
        ax.plot(x0 + t * ww, y0 + 0.36 * np.exp(-((t - 0.45) / 0.12) ** 2), color=color, lw=1.6, zorder=6)
        ax.plot([x0, x0 + ww], [y0, y0], color=PAL["edge"], lw=0.6, zorder=5)
    return f


def g_out(ax, x, y, w, h):
    t = np.linspace(0, 1, 300)
    x0, y0, ww = x + 0.18, y + 0.3, w - 0.36
    ax.plot([x0, x0 + ww], [y0, y0], color=PAL["edge"], lw=0.6, zorder=5)
    for c0, col, lab in ((0.25, PAL["P"], "P"), (0.68, PAL["S"], "S")):
        ax.plot(x0 + t * ww, y0 + 0.42 * np.exp(-((t - c0) / 0.035) ** 2), color=col, lw=1.8, zorder=6)
        ax.text(x0 + c0 * ww, y0 + 0.5, lab, color=col, ha="center", fontsize=8, weight="bold", zorder=6)


def main():
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    ax.set_xlim(0, 22); ax.set_ylim(0.1, 10.5); ax.axis("off")
    fig.patch.set_facecolor("white")
    LX, LW = 7.75, 10.25                       # lane x-range

    ax.add_patch(FancyBboxPatch((LX, 5.55), LW, 4.85, boxstyle="round,pad=0,rounding_size=0.3",
                                fc=PAL["phys_lane"], ec="#FED7AA", lw=1.0, zorder=0))
    ax.add_patch(FancyBboxPatch((LX, 0.2), LW, 4.85, boxstyle="round,pad=0,rounding_size=0.3",
                                fc=PAL["cnn_lane"], ec="#BFDBFE", lw=1.0, zorder=0))
    ax.text(LX + 0.3, 10.0, "PHYSICS PATH", fontsize=10, weight="bold", color=PAL["phys"], va="center")
    ax.text(LX + 2.75, 10.0, "decides whether, and roughly where, a phase is", fontsize=8.4, color=PAL["muted"],
            va="center")
    ax.text(LX + 0.3, 0.6, "CNN PATH", fontsize=10, weight="bold", color=PAL["cnn"], va="center")
    ax.text(LX + 2.05, 0.6, "sub-second timing only, bounded and gated by the proposal", fontsize=8.4,
            color=PAL["muted"], va="center")

    card(ax, 0.15, 3.9, 3.35, 2.6, "Waveform", "E, N, Z components\n60 s at 100 Hz", PAL["muted"], PAL["io_bg"],
         g_wave)
    card(ax, 4.05, 3.9, 3.2, 2.6, "Shared encoder", "multi-scale CNN\nat /1, /4, /8", PAL["muted"], PAL["io_bg"],
         g_scales)

    card(ax, 8.05, 6.75, 3.5, 2.85, "Huygens–Fresnel × 3", "shared, 750 bins, causal\n+ medium term ρ(t)",
         PAL["phys"], PAL["phys_bg"], g_kernel)
    card(ax, 12.05, 6.75, 2.6, 2.85, "P / S branches", "3 propagation\nlayers each;\nS learns the\nlongest memory",
         PAL["phys"], PAL["phys_bg"])
    card(ax, 15.15, 6.75, 2.55, 2.85, "Proposal  w′", "wave-field head,\nto 6000 samples", PAL["phys"],
         PAL["phys_bg"], g_bump(PAL["phys"]))
    card(ax, 8.05, 5.75, 3.5, 0.8, "Detection head", "", PAL["phys"], PAL["phys_bg"])

    card(ax, 8.05, 1.15, 3.5, 2.9, "Skip features", "1500 × 64 and\n6000 × 8", PAL["cnn"], PAL["cnn_bg"])
    card(ax, 12.05, 1.15, 5.65, 2.9, "Timing refinement  r", "coarse → fine fusion of branch\nfeatures, full-rate CNN",
         PAL["cnn"], PAL["cnn_bg"], g_bump(PAL["cnn"]))

    card(ax, 18.4, 5.1, 3.4, 2.75, "Bounded fusion", "", PAL["fuse"], PAL["fuse_bg"])
    ax.text(20.1, 6.3, r"$w' + \sigma(w')\,R\,\tanh(r/R)$", ha="center", va="center", fontsize=9.6,
            color=PAL["ink"], zorder=6)
    ax.text(20.1, 5.55, "cannot create a pick\nthe physics path rejects", ha="center", va="center", fontsize=7.2,
            color=PAL["fuse"], zorder=6, style="italic")
    card(ax, 18.4, 1.15, 3.4, 2.9, "P / S probability", "", PAL["fuse"], PAL["fuse_bg"], g_out)

    arrow(ax, (3.5, 5.2), (4.05, 5.2))
    arrow(ax, (7.25, 5.9), (8.05, 8.0), PAL["phys"], rad=-0.2)
    arrow(ax, (7.25, 4.5), (8.05, 2.6), PAL["cnn"], rad=0.2)
    arrow(ax, (11.55, 8.2), (12.05, 8.2), PAL["phys"])
    arrow(ax, (14.65, 8.2), (15.15, 8.2), PAL["phys"])
    arrow(ax, (17.7, 8.2), (19.0, 7.85), PAL["phys"], rad=-0.25)
    arrow(ax, (11.55, 2.6), (12.05, 2.6), PAL["cnn"])
    arrow(ax, (9.8, 6.75), (9.8, 6.55), PAL["phys"], lw=1.1)
    arrow(ax, (13.35, 6.75), (13.35, 4.05), PAL["phys"], ls=(0, (3, 2)), lw=1.1)
    ax.text(13.5, 5.25, "branch features", fontsize=7.2, color=PAL["phys"], ha="left", va="center")
    arrow(ax, (17.7, 3.6), (18.4, 5.5), PAL["cnn"], rad=-0.35)
    arrow(ax, (20.1, 5.1), (20.1, 4.05), PAL["fuse"])

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "arch.pdf")
    fig.savefig(OUT / "arch.png", dpi=220)
    plt.close(fig)
    print("wrote", OUT / "arch.pdf", OUT / "arch.png")


if __name__ == "__main__":
    main()
