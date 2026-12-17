#!/usr/bin/env python3
"""Build the animated figures shown in the README (assets/*.gif).

  python demo/make_gifs.py            # all three
  python demo/make_gifs.py wavefront  # one of: wavefront, picking, discovery

wavefront : 2-D acoustic wave through a slow anomaly, with Huygens secondary wavelets drawn on the front
picking   : the picker running over a real STEAD trace (demo/data/stead_example.npz, see extract_example.py)
discovery : southern-California relief, faults, earthquakes and stations; source-station paths colored by the
            coda residual beta_res; the Salton cell and its pre-registered 2019-2025 out-of-sample replication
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
CITIES = [("Los Angeles", -118.24, 34.05), ("Riverside", -117.40, 33.95), ("Palm Springs", -116.55, 33.83),
          ("San Diego", -117.16, 32.72), ("El Centro", -115.56, 32.79), ("Borrego Springs", -116.37, 33.26)]
FAULT_LABELS = [("San Andreas F.", -116.95, 34.18, -38), ("San Jacinto F.", -116.95, 33.62, -40),
                ("Elsinore F.", -117.12, 33.28, -42)]


def _basemap(xl, yl):
    """Dark hillshade from SRTM15+ (discovery/data/topo/srtm15plus_socal.nc, NOAA CoastWatch ERDDAP)."""
    from scipy.io import netcdf_file
    from matplotlib.colors import LightSource
    f = netcdf_file(REPO / "discovery/data/topo/srtm15plus_socal.nc", "r", mmap=False)
    lat, lon, z = f.variables["latitude"][:].copy(), f.variables["longitude"][:].copy(), f.variables["z"][:].astype(float)
    f.close()
    lon2 = np.broadcast_to(lon, z.shape)
    ocean = (z < 0) & (lon2 < -117.05)
    land = LinearSegmentedColormap.from_list("land", ["#22303F", "#34465A", "#526273", "#7A848E", "#A8ADB2"])
    sea = LinearSegmentedColormap.from_list("sea", ["#050A16", "#0A1428", "#10213A"])
    ls = LightSource(azdeg=315, altdeg=35)
    zl = np.clip(z, -80, 3000)
    rgb_land = ls.shade(zl, cmap=land, vert_exag=0.10, dx=460, dy=460, blend_mode="overlay", vmin=-80, vmax=3000)
    rgb_sea = sea(np.clip((z + 2000) / 2000, 0, 1))
    rgb = np.where(ocean[..., None], rgb_sea, rgb_land)
    below = (z < 0) & ~ocean                                                   # Salton trough below sea level
    rgb[below, :3] = rgb[below, :3] * 0.75 + np.array([0.25, 0.20, 0.08]) * 0.25
    return rgb, (lon[0], lon[-1], lat[0], lat[-1])


def discovery(n_intro=10, n_draw=36, hold=24, seed=0):
    sys.path.insert(0, str(REPO / "discovery/figures/src"))
    from common import SALTON, G, GEO, load_lines  # noqa: E402
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle
    import matplotlib.patheffects as pe

    df = pd.read_csv(REPO / "discovery/data/structure_residual_socal/traces_with_structure.csv").dropna(
        subset=["beta_resid"])
    xl, yl = (-118.9, -115.0), (32.45, 34.75)
    df = df[df.path_mid_lon.between(*xl) & df.path_mid_lat.between(*yl)]
    df = df.assign(_o=np.abs(df.beta_resid) + np.random.default_rng(seed).uniform(0, 0.02, len(df)))
    df = df.sort_values("_o").reset_index(drop=True)          # weak residuals first, strong ones end on top
    faults = load_lines(GEO / "qfaults_socal.geojson")
    oos_f = REPO / "discovery/results/salton_oos_per_station.csv"
    oos = pd.read_csv(oos_f) if oos_f.exists() else None
    halo = [pe.withStroke(linewidth=2.2, foreground="#05080F")]

    fig = plt.figure(figsize=(8.4, 3.95), dpi=100)
    ax = fig.add_axes([0.005, 0.01, 0.635, 0.98]); axb = fig.add_axes([0.70, 0.17, 0.285, 0.66])
    _dark(fig, [ax, axb])
    rgb, ext = _basemap(xl, yl)
    ax.imshow(rgb, extent=ext, origin="lower", interpolation="bilinear", zorder=0)
    ax.add_collection(LineCollection(faults, colors="#C7D2FE", lw=0.35, alpha=0.35, zorder=1))
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect(1 / np.cos(np.deg2rad(33.6)))

    ev = df.drop_duplicates(["src_lon", "src_lat"])
    st = df.drop_duplicates("site")
    ev_sc = ax.scatter(ev.src_lon, ev.src_lat, s=2.0, color="#FDE68A", alpha=0.0, lw=0, zorder=4)
    st_sc = ax.scatter(st.rcv_lon, st.rcv_lat, s=26, marker="^", color="#F8FAFC", ec="#0F172A", lw=0.5, alpha=0.0,
                       zorder=5)
    labels = []
    for name, lo, la in CITIES:
        labels.append(ax.plot(lo, la, "o", ms=3.2, color="white", mec="#05080F", mew=0.6, alpha=0, zorder=6)[0])
        labels.append(ax.text(lo + 0.04, la + 0.03, name, color="white", fontsize=7, alpha=0, zorder=6,
                              path_effects=halo))
    for name, lo, la, rot in FAULT_LABELS:
        labels.append(ax.text(lo, la, name, color="#C7D2FE", fontsize=6.4, style="italic", rotation=rot, alpha=0,
                              ha="center", zorder=6, path_effects=halo))
    labels.append(ax.text(-115.83, 33.33, "Salton\nSea", color="#93C5FD", fontsize=6.6, style="italic", alpha=0,
                          ha="center", zorder=6, path_effects=halo))
    labels.append(ax.text(-118.55, 32.75, "Pacific\nOcean", color="#64748B", fontsize=7.5, style="italic", alpha=0,
                          ha="center", zorder=6))
    # scale bar (50 km) and north arrow
    km = 1 / (111.32 * np.cos(np.deg2rad(33.6)))
    sb = [ax.plot([-118.75, -118.75 + 50 * km], [32.55, 32.55], color="white", lw=2.2, alpha=0, zorder=6)[0],
          ax.text(-118.75 + 25 * km, 32.585, "50 km", color="white", fontsize=7, ha="center", alpha=0, zorder=6,
                  path_effects=halo),
          ax.annotate("N", xy=(-115.17, 34.62), xytext=(-115.17, 34.44), color="white", fontsize=8, ha="center",
                      weight="bold", alpha=0, zorder=6, arrowprops=dict(arrowstyle="-|>", color="white", lw=1.2))]
    t1 = ax.text(0.015, 0.975, "", transform=ax.transAxes, color="white", fontsize=10.5, weight="bold", va="top",
                 zorder=8, path_effects=halo)
    t2 = ax.text(0.015, 0.915, "", transform=ax.transAxes, color="#CBD5E1", fontsize=7.4, va="top", zorder=8,
                 path_effects=halo)

    norm = TwoSlopeNorm(vcenter=0, vmin=-0.12, vmax=0.12)
    cmap = LinearSegmentedColormap.from_list("b", [FAST, "#64748B", SLOW])
    chunks = np.array_split(np.arange(len(df)), n_draw)
    box = Rectangle((SALTON[0] - G / 2, SALTON[1] - G / 2), G, G, fill=False, ec=GOLD, lw=2.2, alpha=0.0, zorder=9)
    ax.add_patch(box)
    lab = ax.text(SALTON[0] - G * 0.7, SALTON[1] + G * 0.15, "Salton cell\nSan Jacinto\nfault zone", color=GOLD,
                  fontsize=7.8, alpha=0.0, weight="bold", zorder=9, ha="right", va="center", path_effects=halo)

    axb.set_title("same-station Δβ, Salton cell", color=INK, fontsize=9)
    axb.axhline(0, color=MUTED, lw=0.6)
    axb.set_xticks([0, 1]); axb.set_xticklabels(["discovery\n(STEAD ≤2018)", "pre-registered\n2019–2025"], fontsize=7.5)
    axb.set_ylim(-0.16, 0.10); axb.set_xlim(-0.6, 1.6)
    disc_vals = oos["disc_delta"].dropna().values if oos is not None else None
    oos_vals = oos["oos_delta"].dropna().values if oos is not None else None
    rng = np.random.default_rng(1)
    total = n_intro + n_draw + 2 * hold + 30

    def update(k):
        if k < n_intro:                                   # basemap context fades in
            a = (k + 1) / n_intro
            for art in labels + sb:
                art.set_alpha(a)
            ev_sc.set_alpha(0.4 * a); st_sc.set_alpha(a)
            t1.set_text("Southern California"); t2.set_text(f"{len(ev):,} earthquakes · {len(st)} stations")
            return []
        j = k - n_intro
        if j < n_draw:                                     # paths sweep in
            if j == 0:
                t1.set_text(f"Coda residual along {len(df):,} paths")
                t2.set_text("red: coda decays faster than the same station's other paths")
                ev_sc.set_alpha(0.15)
            idx = chunks[j]
            seg = np.stack([df.loc[idx, ["src_lon", "src_lat"]].values, df.loc[idx, ["rcv_lon", "rcv_lat"]].values], 1)
            b = df.loc[idx, "beta_resid"].values
            col = cmap(norm(b)); col[:, 3] = np.clip(0.04 + 4.0 * np.abs(b), 0.04, 0.85)
            ax.add_collection(LineCollection(seg, colors=col, lw=0.55, zorder=3))
        elif j < n_draw + hold:                            # highlight the cell
            a = min(1.0, (j - n_draw) / 6)
            box.set_alpha(a * (0.65 + 0.35 * np.sin((j - n_draw) / 2.0) ** 2)); lab.set_alpha(a)
        else:                                              # discovery vs pre-registered replication
            box.set_alpha(0.65 + 0.35 * np.sin(j / 2.0) ** 2)
            i = j - n_draw - hold
            for xi, vals, colr, start in ((0, disc_vals, "#CBD5E1", 0), (1, oos_vals, GOLD, 18)):
                if vals is None or i != start:
                    continue
                jit = rng.uniform(-0.18, 0.18, len(vals))
                axb.scatter(xi + jit, np.clip(vals, -0.155, 0.095), s=12, color=colr, alpha=0.85, lw=0)
                med, neg = np.median(vals), int((vals < 0).sum())
                axb.plot([xi - 0.3, xi + 0.3], [med, med], color=colr, lw=2.4)
                axb.text(xi, 0.088, f"median {med:+.3f}\n{neg}/{len(vals)} negative", ha="center", va="top",
                         color=colr, fontsize=7.2)
        return []

    _save(FuncAnimation(fig, update, frames=total, blit=False), "discovery_demo", fps=12)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["wavefront", "picking", "discovery"]
    for name in which:
        globals()[name]()
