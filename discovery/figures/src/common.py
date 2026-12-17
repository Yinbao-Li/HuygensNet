"""Shared style, paths and helpers for the coda-facies discovery figures.

Edit colours, fonts and figure widths here; every figure script imports this module.
Paths: REPO is the HuygensNet repository root (two levels above figures/), so the scripts
run from any working directory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
FIGDIR = SRC.parent                      # discovery/figures
CACHE = SRC / "cache"                    # slow intermediate results (safe to delete)
REPO = SRC.parents[2]                    # HuygensNet repository root
SOCAL = REPO / "discovery/data/structure_residual_socal"
GEO = REPO / "discovery/data/geo"
for p in (REPO,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# ---- figure widths (single 90 mm, 1.5 column 140 mm, double 190 mm)
MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM

# ---- colours
INK, MUTED, LINE, BG = "#1C1917", "#78716C", "#D6D3D1", "#FFFFFF"
FAST = "#B91C1C"      # beta_res < 0: faster coda decay than the same station's other paths
RING = "#1D4ED8"      # beta_res > 0: slower decay / longer ringing
DISC = "#A8A29E"      # discovery-sample (STEAD, to 2018) markers
ACCENT = "#B45309"

# ---- study cells (0.25 deg path-midpoint cells, given by their centres)
G = 0.25
SALTON = (-116.375, 33.375)
ETR = (-116.375, 33.875)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        "savefig.facecolor": BG, "figure.facecolor": BG, "pdf.fonttype": 42,
    })


def panel(ax, letter, title=None, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, ha="right", va="bottom")
    if title:
        ax.set_title(title, loc="left", color=INK, pad=4)


def save(fig, name, dpi=400):
    """Writes figures/<name>.pdf (for LaTeX) and figures/<name>.png (for checking)."""
    fig.savefig(FIGDIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGDIR / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGDIR / name}.pdf/.png")


def cell_index(lon, lat):
    gx = (np.floor(np.asarray(lon) / G) * G + G / 2).round(3)
    gy = (np.floor(np.asarray(lat) / G) * G + G / 2).round(3)
    return gx, gy


def inbox(lon, lat, cell, half):
    return (np.abs(np.asarray(lon) - cell[0]) <= half) & (np.abs(np.asarray(lat) - cell[1]) <= half)


def station_deltas(df, in_mask, ctrl_mask, beta="beta_resid", site="site", min_n=2):
    """Same-station test: per station median(in) - median(control); stations need >= min_n traces on each side."""
    rows = []
    for s, g in df.groupby(site):
        a = g.loc[in_mask[g.index], beta]; b = g.loc[ctrl_mask[g.index], beta]
        if len(a) >= min_n and len(b) >= min_n:
            rows.append(dict(site=s, n_in=len(a), n_ctrl=len(b), delta=float(np.median(a) - np.median(b))))
    return pd.DataFrame(rows)


def sign_summary(st):
    from scipy.stats import binomtest
    d = st.delta.values; kneg, kpos = int((d < 0).sum()), int((d > 0).sum())
    k = max(kneg, kpos)
    return dict(n=len(d), med=float(np.median(d)), neg=kneg, pos=kpos, p=float(binomtest(k, kneg + kpos, 0.5).pvalue))


def boot_ci(d, n=5000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    m = np.median(rng.choice(d, size=(n, len(d)), replace=True), axis=1)
    return np.percentile(m, [2.5, 97.5])


def load_lines(path):
    geo = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for f in geo.get("features", []):
        g = f.get("geometry") or {}
        cs = g.get("coordinates", [])
        if g.get("type") == "LineString":
            out.append(np.asarray(cs, float)[:, :2])
        elif g.get("type") == "MultiLineString":
            out += [np.asarray(c, float)[:, :2] for c in cs]
        elif g.get("type") == "Polygon":
            out += [np.asarray(c, float)[:, :2] for c in cs]
        elif g.get("type") == "MultiPolygon":
            out += [np.asarray(r, float)[:, :2] for poly in cs for r in poly]
    return out
