#!/usr/bin/env python3
"""Fig. 4 - Pre-registered post-2018 out-of-sample test (discovery/protocols/SALTON_OOS_PREREG.md).

a  Salton cell, per station: discovery (STEAD, to 2018; open) vs 2019-2025 (filled), frozen pipeline.
b  Median over stations with 95% station-bootstrap intervals for the primary test and its variants,
   plus the E. Transverse Ranges cell; dashed line = pre-registered threshold.
Also writes the Supplementary station table to ../../tables/table_s_oos_stations.tex.

Inputs: discovery/data/scedc_post2018/traces_beta_resid.csv (discovery/salton_oos_analyze.py test),
        discovery/data/structure_residual_socal/traces_with_structure.csv
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from common import *
from discovery.salton_oos_analyze import cell_test, refit

THRESH = -0.02
TABLES = FIGDIR.parent / "tables"


def src_in(df, cell):
    return df.lon.between(cell[0] - G / 2, cell[0] + G / 2, inclusive="left") & df.lat.between(cell[1] - G / 2, cell[1] + G / 2, inclusive="left")


def write_table(t):
    TABLES.mkdir(exist_ok=True)
    f = lambda v: "--" if pd.isna(v) else (r"\(-\)" if v < 0 else r"\(+\)") + f"{abs(v):.3f}"
    n = lambda a, b: "--" if pd.isna(a) else f"{int(a)}/{int(b)}"
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Station & \multicolumn{2}{c}{Discovery (to 2018)} & \multicolumn{3}{c}{2019--2025, frozen pipeline} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
         r" & \(n\) in/ctrl & \(\Delta\beta\) & \(n\) in/ctrl & \(\Delta\beta\) & path-only \(\Delta\beta\) \\", r"\midrule"]
    for s, r in t.iterrows():
        L.append(f"{s} & {n(r.disc_n_in, r.disc_n_ctrl)} & {f(r.disc_delta)} & {n(r.oos_n_in, r.oos_n_ctrl)} & {f(r.oos_delta)} & {f(r.oos_path_delta)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "table_s_oos_stations.tex").write_text("\n".join(L) + "\n")
    print(f"wrote {TABLES / 'table_s_oos_stations.tex'}")


def main():
    style()
    new = pd.read_csv(REPO / "discovery/data/scedc_post2018/traces_beta_resid.csv")
    old = pd.read_csv(SOCAL / "traces_with_structure.csv").rename(
        columns={"path_mid_lon": "mid_lon", "path_mid_lat": "mid_lat", "src_lon": "lon", "src_lat": "lat"})
    yr = new.time.str[:4].astype(int); new["beta_refit"] = refit(new)
    R = {"disc": cell_test(old, SALTON), "oos": cell_test(new, SALTON),
         "path": cell_test(new, SALTON, mask_in=~src_in(new, SALTON)),
         "y1": cell_test(new[yr <= 2021], SALTON), "y2": cell_test(new[yr >= 2022], SALTON),
         "refit": cell_test(new, SALTON, beta="beta_refit"),
         "etr_disc": cell_test(old, ETR), "etr_oos": cell_test(new, ETR)}
    d0, d1, d2 = (R[k][1].set_index("site") for k in ("disc", "oos", "path"))
    t = pd.DataFrame(index=sorted(set(d0.index) | set(d1.index)))
    t["disc_n_in"], t["disc_n_ctrl"], t["disc_delta"] = d0.n_in, d0.n_ctrl, d0.delta
    t["oos_n_in"], t["oos_n_ctrl"], t["oos_delta"], t["oos_path_delta"] = d1.n_in, d1.n_ctrl, d1.delta, d2.delta
    t = t.sort_values("oos_delta", na_position="last")
    t.to_csv(REPO / "discovery/results/salton_oos_per_station.csv", index_label="station")

    fig = plt.figure(figsize=(W2, 0.66 * W2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.75)
    ax = fig.add_subplot(gs[0])
    tt = t[t.oos_delta.notna()].iloc[::-1]; y = np.arange(len(tt))
    ax.axvline(0, color=INK, lw=0.5); ax.axvline(THRESH, color=MUTED, lw=0.7, ls="--")
    for yi, (s, r) in zip(y, tt.iterrows()):
        if pd.notna(r.disc_delta):
            ax.plot([r.disc_delta, r.oos_delta], [yi, yi], color=LINE, lw=0.7, zorder=1)
            ax.scatter(r.disc_delta, yi, s=11, facecolor="white", edgecolor=DISC, lw=0.8, zorder=2)
        ax.scatter(r.oos_delta, yi, s=11, color=FAST if r.oos_delta < 0 else RING, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(tt.index, fontsize=5)
    ax.set_ylim(-1, len(tt)); ax.set_xlim(-0.11, 0.07); ax.set_xticks([-0.10, -0.05, 0, 0.05])
    ax.set_xlabel(r"Same-station median $\Delta\beta_{\mathrm{res}}$ (cell $-$ control)")
    ax.text(THRESH - 0.002, len(tt) - 0.5, "pre-registered\nthreshold", fontsize=5.5, color=MUTED, ha="right", va="top")
    ax.scatter([], [], s=11, facecolor="white", edgecolor=DISC, label="discovery (STEAD, to 2018)")
    ax.scatter([], [], s=11, color=FAST, label="2019–2025, frozen pipeline")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.115), ncol=2, frameon=False)
    panel(ax, "a", "Salton cell, by station")

    bx = fig.add_subplot(gs[1])
    items = [("disc", "Discovery (to 2018)", DISC), ("oos", "2019–2025 (primary)", FAST), ("path", "  source outside cell", FAST),
             ("y1", "  2019–2021", FAST), ("y2", "  2022–2025", FAST), ("refit", "  refitted structure model", FAST),
             (None, "", None), ("etr_disc", "E. Transv. Ranges, to 2018", DISC), ("etr_oos", "E. Transv. Ranges, 2019–25", RING)]
    yy = np.arange(len(items))[::-1]
    for yi, (k, lab, col) in zip(yy, items):
        if k is None: continue
        r, st = R[k]; lo, hi = boot_ci(st.delta.values)
        bx.plot([lo, hi], [yi, yi], color=col, lw=1.3)
        bx.scatter(r["med"], yi, s=20, color="white" if k in ("disc", "etr_disc") else col, edgecolor=col, lw=1.1, zorder=3)
        bx.text(0.108, yi, f"{r['n_neg'] if r['med'] < 0 else r['n_pos']}/{r['n_st']}", fontsize=5.6, va="center", ha="right", color=MUTED)
        print(f"{k:9s} med {r['med']:+.4f} CI [{lo:+.4f}, {hi:+.4f}] {r['n_neg']}/{r['n_pos']} p {r['p2']:.2g}")
    bx.axvline(0, color=INK, lw=0.5); bx.axvline(THRESH, color=MUTED, lw=0.7, ls="--")
    bx.set_yticks([yi for yi, it in zip(yy, items) if it[0]]); bx.set_yticklabels([it[1] for it in items if it[0]], fontsize=6)
    bx.set_xlim(-0.06, 0.11); bx.set_xticks([-0.05, 0, 0.05, 0.10]); bx.set_xlabel("Median over stations\n(95% station-bootstrap interval)")
    bx.text(0.108, yy[0] + 0.7, "stations\nagreeing", fontsize=5.4, ha="right", va="bottom", color=MUTED)
    panel(bx, "b", "Estimates")
    save(fig, "fig4_oos")


if __name__ == "__main__":
    main()
