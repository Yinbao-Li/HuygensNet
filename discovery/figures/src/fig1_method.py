#!/usr/bin/env python3
"""Fig. 1 - Measurement and what beta_res means.

a  Processing chain from waveform to the path residual beta_res (schematic; edit BOXES to change wording).
b  Salton cell: S-aligned, peak-normalised envelopes of in-cell paths vs the same stations' other paths.
c  Same for the eastern Transverse Ranges cell.

Envelope stacks use ALL eligible stations of each cell (not a selection): for every station with >= 2 in-cell
and >= 2 control traces, up to MAX_PER_ARM traces per arm are drawn at random (seed 0), envelopes are averaged
in log10 per station and arm, and the station curves are then averaged with equal weight.

Inputs: discovery/data/structure_residual_socal/traces_with_structure.csv, discovery/data/shape_labels/socal/panel_selection.csv,
        STEAD HDF5 waveforms (huygensnet.stead_picking_dataset.STEAD_DIR)
Cache : src/cache/envelope_stacks.npz (delete to rebuild; needs the STEAD files)
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import *

MAX_PER_ARM = 40
T = np.linspace(-2.0, 20.0, 441)            # time after catalogue S (s)
BOXES = [
    ("STEAD local-\nearthquake waveform\n(60 s, 3 components)", "#F5F5F4"),
    ("Frozen picker:\nP and S times", "#ECFDF5"),
    ("Coda slope:\nlog$_{10}$ energy slope\nfrom S to S + 8 s", "#EFF6FF"),
    ("Detrend on distance;\nridge on depth, M,\nfault distance, station", "#FFF7ED"),
    (r"$\beta_{\mathrm{res}}$ mapped at the" + "\npath midpoint;\nsame-station tests", "#F5F3FF"),
]


def envelope(w):
    e = np.sqrt(np.mean(np.square(w.astype(np.float64)), axis=1) + 1e-12)
    return np.convolve(e, np.ones(21) / 21, mode="same")


def s_aligned(w, s_sample):
    t_abs = (np.arange(w.shape[0]) - s_sample) / 100.0
    if t_abs[0] > T[0] or t_abs[-1] < T[-1]:
        return None
    y = np.interp(T, t_abs, envelope(w))
    peak = y[(T >= 0) & (T <= 8)].max()
    return np.log10(y / peak) if peak > 0 else None


def build_stacks():
    import h5py
    from huygensnet.stead_picking_dataset import STEAD_DIR
    df = pd.read_csv(SOCAL / "traces_with_structure.csv")
    meta = pd.read_csv(REPO / "discovery/data/shape_labels/socal/panel_selection.csv",
                       usecols=["trace_name", "chunk", "s_arrival_sample"]).drop_duplicates("trace_name").set_index("trace_name")
    gx, gy = cell_index(df.path_mid_lon, df.path_mid_lat)
    h5 = {}
    def wave(name):
        r = meta.loc[name]; c = int(r.chunk)
        if c not in h5: h5[c] = h5py.File(f"{STEAD_DIR}/chunk{c}_eofextract/chunk{c}.hdf5", "r")
        return h5[c]["data"][name][()], float(r.s_arrival_sample)
    out = {}
    rng = np.random.default_rng(0)
    for key, cell in (("salton", SALTON), ("etr", ETR)):
        inm = (gx == cell[0]) & (gy == cell[1])
        st_in, st_out, n_in, n_out = [], [], 0, 0
        for site, g in df.groupby("site"):
            a = g[inm[g.index]]; b = g[~inm[g.index]]
            if len(a) < 2 or len(b) < 2: continue
            arms = []
            for sub in (a, b):
                names = [n for n in sub.trace_name if n in meta.index]
                names = list(rng.choice(names, size=min(MAX_PER_ARM, len(names)), replace=False)) if names else []
                ys = [y for y in (s_aligned(*wave(n)) for n in names) if y is not None]
                arms.append(ys)
            if len(arms[0]) >= 1 and len(arms[1]) >= 1:
                st_in.append(np.mean(arms[0], axis=0)); st_out.append(np.mean(arms[1], axis=0))
                n_in += len(arms[0]); n_out += len(arms[1])
        out[key] = dict(st_in=np.array(st_in), st_out=np.array(st_out), n_in=n_in, n_out=n_out)
        print(f"{key}: {len(st_in)} stations, {n_in} in-cell / {n_out} control traces")
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / "envelope_stacks.npz", **{f"{k}__{q}": v for k, d in out.items() for q, v in d.items()})
    return out


def load_stacks():
    f = CACHE / "envelope_stacks.npz"
    if not f.exists():
        return build_stacks()
    z = np.load(f)
    return {k: {q: z[f"{k}__{q}"] for q in ("st_in", "st_out", "n_in", "n_out")} for k in ("salton", "etr")}


def stack_panel(ax, d, col, name, letter):
    i, o = d["st_in"], d["st_out"]
    for arr, c, lab in ((o, MUTED, "same stations, other paths"), (i, col, "paths through the cell")):
        m = arr.mean(0); se = arr.std(0, ddof=1) / np.sqrt(len(arr))
        ax.fill_between(T, m - 1.96 * se, m + 1.96 * se, color=c, alpha=0.18, lw=0)
        ax.plot(T, m, color=c, lw=1.1, label=lab)
    ax.axvspan(0, 8, color="#F5F5F4", zorder=0)
    ax.text(4, 0.12, "coda-slope window", ha="center", fontsize=5.6, color=MUTED)
    ax.set_xlim(T[0], T[-1]); ax.set_ylim(-2.2, 0.25)
    ax.set_xlabel("Time after S (s)"); ax.set_ylabel(r"log$_{10}$ envelope / peak")
    ax.legend(loc="lower left", frameon=False)
    panel(ax, letter, f"{name}: {len(i)} stations ({int(d['n_in'])} / {int(d['n_out'])} traces)")


def main():
    style()
    st = load_stacks()
    fig = plt.figure(figsize=(W2, 0.62 * W2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.5, 1.0], hspace=0.42, wspace=0.28)
    ax = fig.add_subplot(gs[0, :]); ax.set_axis_off(); ax.set_xlim(0, 101); ax.set_ylim(0, 20)
    w, gap = 18.4, 2.0
    for k, (txt, col) in enumerate(BOXES):
        x = k * (w + gap)
        ax.add_patch(FancyBboxPatch((x + 0.6, 3), w, 13, boxstyle="round,pad=0.4,rounding_size=1.2", fc=col, ec=LINE, lw=0.8))
        ax.text(x + w / 2, 9.5, txt, ha="center", va="center", fontsize=5.7, color=INK, linespacing=1.3)
        if k < len(BOXES) - 1:
            ax.annotate("", xy=(x + w + gap - 0.3, 9.5), xytext=(x + w + 0.5, 9.5), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    ax.text(0, 19.5, "a", fontsize=9, fontweight="bold", color=INK, va="top")
    ax.text(2.5, 19.5, r"From waveform to the path residual $\beta_{\mathrm{res}}$ (all settings frozen before mapping)", fontsize=7.5, color=INK, va="top")
    ax.text(50, 0.0, r"$\beta_{\mathrm{res}}<0$: coda decays faster than the same station's other paths;   $\beta_{\mathrm{res}}>0$: slower (longer ringing)",
            ha="center", fontsize=6.2, color=MUTED)
    stack_panel(fig.add_subplot(gs[1, 0]), st["salton"], FAST, "Salton Trough cell", "b")
    stack_panel(fig.add_subplot(gs[1, 1]), st["etr"], RING, "E. Transverse Ranges cell", "c")
    save(fig, "fig1_method")


if __name__ == "__main__":
    main()
