#!/usr/bin/env python3
"""Build the animated figures shown in the README (assets/*.gif).

  python demo/make_gifs.py            # all three
  python demo/make_gifs.py wavefront  # one of: wavefront, picking, discovery

wavefront : 2-D acoustic wave through a slow anomaly, with Huygens secondary wavelets drawn on the front
picking   : the picker running over a real STEAD trace (demo/data/stead_example.npz, see extract_example.py)
discovery : southern-California source-station paths coloured by the coda residual beta_res, the Salton
            cell, and its pre-registered 2019-2025 out-of-sample replication
Runs on CPU in about a minute. Edit the constants at the top of each function to restyle.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "assets"
BG, INK, MUTED, GRID = "#0B1020", "#E5E7EB", "#94A3B8", "#1E293B"
P_COL, S_COL, GOLD = "#38BDF8", "#F472B6", "#FBBF24"
FAST, SLOW = "#F87171", "#60A5FA"


def _dark(fig, axes):
    fig.patch.set_facecolor(BG)
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(BG)
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)


def _save(anim, name, fps):
    ASSETS.mkdir(exist_ok=True)
    out = ASSETS / f"{name}.gif"
    anim.save(out, writer=PillowWriter(fps=fps), savefig_kwargs={"facecolor": BG})
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


# ------------------------------------------------------------------------------------------------ 1. wavefront
def wavefront(nx=360, nz=200, steps=760, every=8):
    """Finite-difference 2-D acoustic wave from a point source through a slow lens."""
    dx, dt = 1.0, 0.35
    x, z = np.meshgrid(np.arange(nx), np.arange(nz))
    c = np.ones((nz, nx))
    c -= 0.38 * np.exp(-(((x - 205) / 30) ** 2 + ((z - 100) / 42) ** 2))        # slow anomaly
    src = (100, 40)
    u0, u1 = np.zeros((nz, nx)), np.zeros((nz, nx))
    damp = np.ones((nz, nx))
    w = 24
    for i in range(w):                                                           # absorbing frame
        f = np.exp(-((w - i) / w) ** 2 * 1.8)
        damp[i, :] *= f; damp[-1 - i, :] *= f; damp[:, i] *= f; damp[:, -1 - i] *= f
    frames, fronts = [], []
    t0, f0 = 40, 0.045
    for n in range(steps):
        lap = (np.roll(u1, 1, 0) + np.roll(u1, -1, 0) + np.roll(u1, 1, 1) + np.roll(u1, -1, 1) - 4 * u1) / dx ** 2
        u2 = 2 * u1 - u0 + (c * dt) ** 2 * lap
        a = (np.pi * f0 * (n - t0)) ** 2
        u2[src] += (1 - 2 * a) * np.exp(-a)                                     # Ricker source
        u2 *= damp
        u0, u1 = u1, u2
        if n % every == 0 and n > 20:
            frames.append(u1.copy())
            # first-arrival front: travel-time contour by fast marching would be nicer; envelope threshold is enough
            fronts.append(n * dt)
    # travel times for the Huygens wavelets: Dijkstra-free approximation by straight-ray slowness integration
    tt = _traveltime(c, src)
    vmax = np.percentile(np.abs(np.array(frames[len(frames) // 3:])), 99.5)
    cmap = LinearSegmentedColormap.from_list("w", ["#22D3EE", "#0B1020", "#F472B6"])

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=100)
    _dark(fig, ax)
    ax.set_xticks([]); ax.set_yticks([])
    im = ax.imshow(frames[0], cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="bilinear")
    ax.contour(c, levels=[0.8], colors=[GOLD], linewidths=0.8, linestyles="--", alpha=0.7)
    ax.text(205, 100, "slow\nmedium", color=GOLD, ha="center", va="center", fontsize=9, alpha=0.85)
    ax.plot(*src[::-1], marker="*", color=GOLD, ms=13, mec="white", mew=0.6)
    wav = [ax.plot([], [], color="white", lw=0.6, alpha=0.55)[0] for _ in range(26)]
    dots = ax.scatter([], [], s=9, color="white", zorder=5)
    ax.text(0.015, 0.95, "HuygensNet", transform=ax.transAxes, color="white", fontsize=15, weight="bold", va="top")
    ax.text(0.015, 0.84, "every point on a wavefront is a new source", transform=ax.transAxes, color=MUTED,
            fontsize=9, va="top")
    th = np.linspace(0, 2 * np.pi, 60)

    def update(k):
        im.set_data(frames[k])
        tnow = fronts[k]
        tprev = tnow - 28 * dt
        on = np.abs(tt - tprev) < 0.9
        pts = np.argwhere(on)
        if len(pts) > 0 and tprev > 6:
            sel = pts[np.linspace(0, len(pts) - 1, min(len(wav), len(pts))).astype(int)]
            r = (tnow - tprev) * c[sel[:, 0], sel[:, 1]]
            for j, l in enumerate(wav):
                if j < len(sel):
                    l.set_data(sel[j, 1] + r[j] * np.cos(th), sel[j, 0] + r[j] * np.sin(th))
                else:
                    l.set_data([], [])
            dots.set_offsets(sel[:, ::-1])
        else:
            for l in wav:
                l.set_data([], [])
            dots.set_offsets(np.empty((0, 2)))
        return [im, dots, *wav]

    fig.tight_layout(pad=0.3)
    _save(FuncAnimation(fig, update, frames=len(frames), blit=False), "huygens_wavefront", fps=18)
    plt.close(fig)


def _traveltime(c, src, iters=None):
    """First-arrival travel times by a simple fast-sweeping eikonal solver (|grad T| = 1/c)."""
    nz, nx = c.shape
    T = np.full((nz, nx), 1e9)
    T[src] = 0.0
    s = 1.0 / c
    for _ in range(3):
        for zs, xs in ((range(nz), range(nx)), (range(nz - 1, -1, -1), range(nx)),
                       (range(nz), range(nx - 1, -1, -1)), (range(nz - 1, -1, -1), range(nx - 1, -1, -1))):
            for i in zs:
                row_u = T[i - 1] if i > 0 else None
                row_d = T[i + 1] if i < nz - 1 else None
                for j in xs:
                    a = min(row_u[j] if row_u is not None else 1e9, row_d[j] if row_d is not None else 1e9)
                    b = min(T[i, j - 1] if j > 0 else 1e9, T[i, j + 1] if j < nx - 1 else 1e9)
                    f = s[i, j]
                    if abs(a - b) >= f:
                        t = min(a, b) + f
                    else:
                        t = 0.5 * (a + b + np.sqrt(2 * f * f - (a - b) ** 2))
                    if t < T[i, j]:
                        T[i, j] = t
    return T


# ------------------------------------------------------------------------------------------------ 2. picking
def picking(n_frames=110, thr=0.5):
    d = np.load(REPO / "demo/data/stead_example.npz")
    w = d["wave"].astype(np.float32)
    p, s = d["p"].astype(np.float32), d["s"].astype(np.float32)
    pw, sw = d["p_wave"].astype(np.float32), d["s_wave"].astype(np.float32)
    p_ref, s_ref = int(d["p_ref"]) / 100, int(d["s_ref"]) / 100
    t = np.arange(w.shape[1]) / 100
    p_pick, s_pick = t[np.argmax(p)], t[np.argmax(s)]

    fig = plt.figure(figsize=(7.2, 4.2), dpi=100)
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1, 1], hspace=0.12)
    ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1], sharex=ax0); ax2 = fig.add_subplot(gs[2], sharex=ax0)
    _dark(fig, [ax0, ax1, ax2])
    cols = ["#64748B", "#94A3B8", "#E2E8F0"]
    lines = []
    for k, (lab, col) in enumerate(zip("ENZ", cols)):
        y = w[k] / (np.abs(w[k]).max() + 1e-9) + 2.3 * (2 - k)
        ax0.plot(t, y, color=GRID, lw=0.4)
        lines.append((ax0.plot([], [], color=col, lw=0.55)[0], y))
        ax0.text(-0.8, 2.3 * (2 - k), lab, color=MUTED, ha="right", va="center", fontsize=8)
    ax0.set_yticks([]); ax0.set_xlim(0, 60); ax0.set_ylim(-2.6, 6.4)
    ax0.text(0.01, 0.97, "HuygensNet picker on a STEAD trace", transform=ax0.transAxes, color="white", fontsize=11,
             weight="bold", va="top")
    for ax, title in ((ax1, "physics path: propagation-kernel proposal"), (ax2, "fused output (bounded CNN refinement)")):
        ax.set_ylim(-0.05, 1.12); ax.set_yticks([0, 1]); ax.axhline(thr, color=GRID, lw=0.6, ls=":")
        ax.text(0.01, 0.93, title, transform=ax.transAxes, color=MUTED, fontsize=8, va="top")
    ax2.set_xlabel("time (s)")
    plt.setp(ax0.get_xticklabels(), visible=False); plt.setp(ax1.get_xticklabels(), visible=False)
    lp1, = ax1.plot([], [], color=P_COL, lw=1.2); ls1, = ax1.plot([], [], color=S_COL, lw=1.2)
    lp2, = ax2.plot([], [], color=P_COL, lw=1.4, label="P"); ls2, = ax2.plot([], [], color=S_COL, lw=1.4, label="S")
    ax2.legend(loc="upper right", fontsize=7, labelcolor=INK, frameon=False, ncol=2)
    cursor = [ax.axvline(0, color=GOLD, lw=0.9, alpha=0.8) for ax in (ax0, ax1, ax2)]
    marks = {}
    hold = 22
    tend = np.linspace(0.5, 60, n_frames)

    def update(k):
        te = tend[min(k, n_frames - 1)]
        m = t <= te
        for l, y in lines:
            l.set_data(t[m], y[m])
        lp1.set_data(t[m], pw[m]); ls1.set_data(t[m], sw[m]); lp2.set_data(t[m], p[m]); ls2.set_data(t[m], s[m])
        for cl in cursor:
            cl.set_xdata([te, te]); cl.set_alpha(0.8 if k < n_frames else 0.0)
        for ph, tp, tr, col in (("P", p_pick, p_ref, P_COL), ("S", s_pick, s_ref, S_COL)):
            if te >= tp + 1.0 and ph not in marks:
                art = [ax.axvline(tp, color=col, lw=1.6) for ax in (ax0, ax1, ax2)]
                art.append(ax0.text(tp + 0.5, -2.45, f"{ph} pick {tp:.2f} s\nanalyst {tr:.2f} s", color=col,
                                    fontsize=8, va="bottom", weight="bold",
                                    bbox=dict(facecolor=BG, edgecolor="none", alpha=0.8, pad=1.5)))
                marks[ph] = art
        return []

    fig.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.11)
    _save(FuncAnimation(fig, update, frames=n_frames + hold, blit=False), "picking_demo", fps=15)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ 3. discovery
def discovery(n_draw=36, hold=24, seed=0):
    sys.path.insert(0, str(REPO / "discovery/figures/src"))
    from common import SALTON, G, GEO, load_lines  # noqa: E402

    df = pd.read_csv(REPO / "discovery/data/structure_residual_socal/traces_with_structure.csv").dropna(
        subset=["beta_resid"])
    xl, yl = (-118.9, -115.0), (32.45, 34.75)
    df = df[df.path_mid_lon.between(*xl) & df.path_mid_lat.between(*yl)]
    # draw weak residuals first so the strong ones end on top
    df = df.assign(_o=np.abs(df.beta_resid) + np.random.default_rng(seed).uniform(0, 0.02, len(df)))
    df = df.sort_values("_o").reset_index(drop=True)
    faults = load_lines(GEO / "qfaults_socal.geojson")
    coast = load_lines(GEO / "ne_110m_land.geojson")
    oos = pd.read_csv(REPO / "discovery/results/salton_oos_per_station.csv") \
        if (REPO / "discovery/results/salton_oos_per_station.csv").exists() else None

    fig = plt.figure(figsize=(7.6, 4.2), dpi=100)
    ax = fig.add_axes([0.01, 0.02, 0.62, 0.96]); axb = fig.add_axes([0.68, 0.16, 0.30, 0.66])
    _dark(fig, [ax, axb])
    for ln in faults:
        ax.plot(ln[:, 0], ln[:, 1], color="#334155", lw=0.35)
    for ln in coast:
        ax.plot(ln[:, 0], ln[:, 1], color="#475569", lw=0.7)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("auto")
    ax.text(0.02, 0.97, f"Coda residual along {len(df):,} earthquake paths", transform=ax.transAxes, color="white", fontsize=10.5,
            weight="bold", va="top")
    ax.text(0.02, 0.905, "red: coda decays faster than the same station's other paths", transform=ax.transAxes,
            color=MUTED, fontsize=7.5, va="top")
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.12, vmax=0.12)
    cmap = LinearSegmentedColormap.from_list("b", [FAST, "#1F2937", SLOW])
    chunks = np.array_split(np.arange(len(df)), n_draw)
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle
    box = Rectangle((SALTON[0] - G / 2, SALTON[1] - G / 2), G, G, fill=False, ec=GOLD, lw=2.0, alpha=0.0, zorder=6)
    ax.add_patch(box)
    lab = ax.text(SALTON[0] + G * 0.7, SALTON[1] - G * 0.9, "Salton cell\n(San Jacinto fault zone)", color=GOLD,
                  fontsize=8, alpha=0.0, weight="bold", zorder=7)

    # right panel: discovery vs out-of-sample station deltas
    axb.set_title("same-station Δβ, Salton cell", color=INK, fontsize=9)
    axb.axhline(0, color=MUTED, lw=0.6)
    axb.set_xticks([0, 1]); axb.set_xticklabels(["discovery\n(STEAD ≤2018)", "pre-registered\n2019–2025"], fontsize=7.5)
    axb.set_ylim(-0.16, 0.10); axb.set_xlim(-0.6, 1.6)
    disc_vals, oos_vals = None, None
    if oos is not None:
        disc_vals = oos["disc_delta"].dropna().values if "disc_delta" in oos else None
        oos_vals = oos["oos_delta"].dropna().values if "oos_delta" in oos else None
    rng = np.random.default_rng(1)
    scat = []
    total = n_draw + 2 * hold + 30

    def update(k):
        if k < n_draw:
            idx = chunks[k]
            seg = np.stack([df.loc[idx, ["src_lon", "src_lat"]].values, df.loc[idx, ["rcv_lon", "rcv_lat"]].values], 1)
            b = df.loc[idx, "beta_resid"].values
            col = cmap(norm(b)); col[:, 3] = np.clip(0.12 + 3.0 * np.abs(b), 0.12, 0.75)
            lc = LineCollection(seg, colors=col, lw=0.5)
            ax.add_collection(lc)
        elif k < n_draw + hold:
            a = min(1.0, (k - n_draw) / 6)
            box.set_alpha(a * (0.65 + 0.35 * np.sin((k - n_draw) / 2.0) ** 2)); lab.set_alpha(a)
        else:
            box.set_alpha(0.65 + 0.35 * np.sin(k / 2.0) ** 2)
            j = k - n_draw - hold
            for xi, vals, col, start in ((0, disc_vals, "#CBD5E1", 0), (1, oos_vals, GOLD, 18)):
                if vals is None or j != start:
                    continue
                jit = rng.uniform(-0.18, 0.18, len(vals))
                scat.append(axb.scatter(xi + jit, np.clip(vals, -0.155, 0.095), s=12, color=col, alpha=0.85, lw=0))
                med, neg = np.median(vals), int((vals < 0).sum())
                axb.plot([xi - 0.3, xi + 0.3], [med, med], color=col, lw=2.4)
                axb.text(xi, 0.088, f"median {med:+.3f}\n{neg}/{len(vals)} negative", ha="center", va="top",
                         color=col, fontsize=7.2)
        return []

    _save(FuncAnimation(fig, update, frames=total, blit=False), "discovery_demo", fps=12)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["wavefront", "picking", "discovery"]
    for name in which:
        globals()[name]()
