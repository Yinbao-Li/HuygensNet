#!/usr/bin/env python3
"""Fig. 2 - Southern California path structure and the Salton Trough domain (STEAD, to 2018).

a  Map of cell-mean beta_res at 0.25 deg path-midpoint cells (cells with >= MIN_CELL_N traces).
b  Scan-wide null: number of cells passing the same-station test in the data vs within-station permutations.
c  Salton cell, same-station delta-beta per station: all in-cell paths and path-only (source outside cell + buffer).

Inputs : discovery/data/structure_residual_socal/{traces_with_structure,grid_beta_resid}.csv, discovery/data/geo/*.geojson
Cache  : src/cache/scan_null_socal.npz (delete to recompute; N_PERM permutations take a few minutes)
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from common import *

N_PERM = 200          # permutations for the scan-wide null (published analysis: 200)
MIN_CELL_N = 25       # cells drawn on the map
XLIM, YLIM = (-118.9, -115.0), (32.45, 34.75)
BUF = 0.5             # path/source split buffer, in cells (real buffer around the cell edge)


def scan_counts(df, beta):
    """Number of testable cells (>= 8 stations) passing the loose rule (pooled Mann-Whitney p < 0.05)."""
    from scipy.stats import mannwhitneyu
    gx, gy = cell_index(df.path_mid_lon, df.path_mid_lat); site = df.site.astype(str).values
    n_pass = n_test = 0
    for cx, cy in set(zip(gx, gy)):
        inm = (gx == cx) & (gy == cy); A, B, k = [], [], 0
        for s in np.unique(site[inm]):
            a = beta[inm & (site == s)]; b = beta[~inm & (site == s)]
            if len(a) >= 2 and len(b) >= 2: A.append(a); B.append(b); k += 1
        if k >= 8:
            n_test += 1
            n_pass += mannwhitneyu(np.concatenate(A), np.concatenate(B)).pvalue < 0.05
    return n_pass, n_test


def null_distribution(df):
    CACHE.mkdir(exist_ok=True); f = CACHE / "scan_null_socal.npz"
    if f.exists():
        z = np.load(f); return int(z["real"]), int(z["n_test"]), z["null"]
    real, n_test = scan_counts(df, df.beta_resid.values)
    rng = np.random.default_rng(0); null = []
    idx = df.groupby("site").indices
    for i in range(N_PERM):
        bb = df.beta_resid.values.copy()
        for _, ix in idx.items(): bb[ix] = rng.permutation(bb[ix])
        null.append(scan_counts(df, bb)[0])
    null = np.array(null); np.savez(f, real=real, n_test=n_test, null=null)
    return real, n_test, null


def main():
    style()
    df = pd.read_csv(SOCAL / "traces_with_structure.csv").dropna(subset=["beta_resid", "path_mid_lon", "path_mid_lat"]).reset_index(drop=True)
    cells = pd.read_csv(SOCAL / "grid_beta_resid.csv")
    faults = load_lines(GEO / "qfaults_socal.geojson") + load_lines(GEO / "qfaults_socal_offshore.geojson")
    coast = load_lines(GEO / "ne_110m_land.geojson")

    fig = plt.figure(figsize=(W2, 0.62 * W2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1.0], height_ratios=[1, 2.1], wspace=0.32, hspace=0.45)

    # a  map
    ax = fig.add_subplot(gs[:, 0])
    ax.add_collection(LineCollection([l for l in faults], colors="#A8A29E", linewidths=0.3, zorder=1))
    c = cells[cells.n >= MIN_CELL_N]
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.04, vmax=0.04)
    sc = ax.scatter(c.lon, c.lat, s=6 + 22 * np.sqrt(c.n / c.n.max()) * 6, c=c["mean"], cmap="RdBu", norm=norm,
                    edgecolor="white", linewidth=0.3, zorder=3)
    for cell, col, lab, dy in ((SALTON, FAST, "Salton Trough", -0.21), (ETR, RING, "E. Transverse Ranges", 0.17)):
        ax.add_patch(Rectangle((cell[0] - G / 2, cell[1] - G / 2), G, G, fill=False, ec=col, lw=1.2, zorder=4))
        ax.text(cell[0] + 0.16, cell[1] + dy, lab, color=col, fontsize=6.5, fontweight="bold", zorder=5)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_aspect(1 / np.cos(np.radians(33.6)))
    ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
    panel(ax, "a", r"Cell-mean $\beta_{\mathrm{res}}$ at path midpoints (STEAD, 1984–2018)")
    cax = ax.inset_axes([0.05, 0.10, 0.36, 0.028])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[-0.04, -0.02, 0, 0.02, 0.04])
    cb.set_label(r"$\beta_{\mathrm{res}}$ (red: faster decay; blue: longer ringing)", fontsize=5.6)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=5.4, pad=1)
    ax.text(0.05, 0.215, "symbol size: number of traces", transform=ax.transAxes, fontsize=5.6, color=MUTED)

    # b  scan-wide null
    bx = fig.add_subplot(gs[0, 1])
    real, n_test, null = null_distribution(df)
    bins = np.arange(-0.5, max(null.max(), real) + 1.5, 1)
    bx.hist(null, bins=bins, color=LINE, edgecolor=MUTED, linewidth=0.4)
    bx.axvline(real, color=FAST, lw=1.4)
    bx.text(real - 0.3, bx.get_ylim()[1] * 0.92, f"data: {real} of {n_test}", color=FAST, ha="right", fontsize=6.3)
    bx.text(null.mean() + 0.8, bx.get_ylim()[1] * 0.55, f"null mean {null.mean():.1f}\n({len(null)} permutations)", color=MUTED, fontsize=6)
    bx.set_xlabel("Cells passing the same-station test")
    bx.xaxis.set_major_locator(plt.MaxNLocator(integer=True)); bx.set_ylabel("Permutations")
    panel(bx, "b", "Scan-wide null (within-station permutation)")

    # c  Salton station forest
    cx = fig.add_subplot(gs[1, 1])
    gx, gy = cell_index(df.path_mid_lon, df.path_mid_lat)
    mid_in = (gx == SALTON[0]) & (gy == SALTON[1])
    half_b = G / 2 + BUF * G
    mid_near = inbox(df.path_mid_lon, df.path_mid_lat, SALTON, half_b)
    src_near = inbox(df.src_lon, df.src_lat, SALTON, half_b)
    all_st = station_deltas(df, pd.Series(mid_in), pd.Series(~mid_in))
    path_st = station_deltas(df, pd.Series(mid_in & ~src_near), pd.Series(~mid_near & ~src_near))
    s_all, s_path = sign_summary(all_st), sign_summary(path_st)
    order = all_st.sort_values("delta").site.tolist()
    y = {s: i for i, s in enumerate(order[::-1])}
    cx.axvline(0, color=INK, lw=0.5)
    cx.scatter(all_st.delta, [y[s] for s in all_st.site], s=10, color=[FAST if d < 0 else RING for d in all_st.delta], zorder=3, label="all in-cell paths")
    pp = path_st[path_st.site.isin(y)]
    cx.scatter(pp.delta, [y[s] for s in pp.site], s=12, facecolor="none", edgecolor=INK, lw=0.6, zorder=4, label="source outside cell")
    cx.set_yticks(range(len(order))); cx.set_yticklabels(order[::-1], fontsize=5.4)
    cx.set_xlabel(r"Same-station median $\Delta\beta_{\mathrm{res}}$")
    cx.legend(loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2, frameon=False, handletextpad=0.2, fontsize=5.6)
    panel(cx, "c", f"Salton cell by station: {s_all['neg']}/{s_all['n']} negative (p = {s_all['p']:.2g});\nsource outside cell {s_path['neg']}/{s_path['n']} (p = {s_path['p']:.2g})")
    print(f"scan: real {real}/{n_test}, null mean {null.mean():.2f}, P = {(null >= real).mean():.3f}")
    print(f"Salton all: {s_all}\nSalton path-only: {s_path}")
    save(fig, "fig2_socal")


if __name__ == "__main__":
    main()
