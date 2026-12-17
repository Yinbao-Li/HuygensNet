#!/usr/bin/env python3
"""Fig. 3 - Is the leftover just classical coda Q, V_S or direct-wave Q_S?

a  beta_res vs classical single-trace coda slope q_c (5000-trace subset); Salton and ETR cells highlighted.
b  Station-level same-station delta-beta before and after q_c is regressed out (Salton, ETR).
c  beta_res vs Berg et al. (2021) upper-crust V_S (0-8 km mean at path midpoints); shared V_S band shaded.
d  beta_res vs Lin & Jordan (2023) Q_S (resolved nodes only, 0-8 km mean).

Inputs: discovery/data/structure_residual_socal/beta_vs_{classical_qc,berg2021,lin2023_q}.csv
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from common import *

VS_BAND = (3.05, 3.21)      # shared Berg V_S band quoted in the text (km/s)
BUF = 0.5                   # control buffer around the cell, in cells (as in the audit)


def in_cell(df, cell):
    return (df.gx.round(3) == cell[0]) & (df.gy.round(3) == cell[1])


def scatter(ax, df, x, xlabel, title, letter):
    sal, etr = in_cell(df, SALTON), in_cell(df, ETR)
    ok = df[x].notna() & df.beta_resid.notna()
    ax.scatter(df.loc[ok & ~sal & ~etr, x], df.loc[ok & ~sal & ~etr, "beta_resid"], s=1.2, color=LINE, rasterized=True, lw=0)
    ax.scatter(df.loc[ok & etr, x], df.loc[ok & etr, "beta_resid"], s=3, color=RING, alpha=0.8, lw=0, label="E. Transverse Ranges", rasterized=True)
    ax.scatter(df.loc[ok & sal, x], df.loc[ok & sal, "beta_resid"], s=3, color=FAST, alpha=0.8, lw=0, label="Salton Trough", rasterized=True)
    r = pearsonr(df.loc[ok, x], df.loc[ok, "beta_resid"])[0]
    ax.axhline(0, color=MUTED, lw=0.4)
    ax.set_xlabel(xlabel); ax.set_ylabel(r"$\beta_{\mathrm{res}}$")
    panel(ax, letter, f"{title}   r = {r:.2f}, n = {int(ok.sum())}")
    return r


def main():
    style()
    qc = pd.read_csv(SOCAL / "beta_vs_classical_qc.csv")
    mids = pd.read_csv(SOCAL / "traces_with_structure.csv", usecols=["trace_name", "path_mid_lon", "path_mid_lat"])
    qc = qc.merge(mids, on="trace_name", how="left")
    berg = pd.read_csv(SOCAL / "beta_vs_berg2021.csv")
    linq = pd.read_csv(SOCAL / "beta_vs_lin2023_q.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 0.78 * W2), gridspec_kw=dict(hspace=0.5, wspace=0.3))

    a = axs[0, 0]
    scatter(a, qc, "qc_slope", r"Classical coda slope $q_c$ (log$_{10}$ energy s$^{-1}$; more negative = faster)", r"Classical $q_c$", "a")
    a.set_xlim(-0.45, 0.15); a.legend(loc="upper left", frameon=False, markerscale=3)

    b = axs[0, 1]
    rows = []
    for k, (cell, name, col) in enumerate(((SALTON, "Salton Trough", FAST), (ETR, "E. Transverse\nRanges", RING))):
        inm = in_cell(qc, cell)
        ctrl = ~inbox(qc.path_mid_lon, qc.path_mid_lat, cell, G / 2 + BUF * G)   # outside cell + 0.5-cell buffer
        for j, beta in enumerate(("beta_resid", "beta_after_qc")):
            st = station_deltas(qc, inm, pd.Series(ctrl, index=qc.index), beta=beta); s = sign_summary(st)
            x = k * 3 + j
            jit = np.random.default_rng(k).uniform(-0.18, 0.18, len(st))
            b.scatter(x + jit, st.delta, s=6, color=col, alpha=0.75 if j == 0 else 0.45, lw=0)
            b.plot([x - 0.3, x + 0.3], [s["med"]] * 2, color=INK, lw=1.2)
            agree = s["neg"] if s["med"] < 0 else s["pos"]
            b.text(x, 0.115, f"{agree}/{s['n']}\np = {s['p']:.2g}", ha="center", fontsize=5.6, color=INK)
            rows.append((name.replace("\n", " "), beta, s))
    b.axhline(0, color=MUTED, lw=0.4)
    b.set_xticks([0, 1, 3, 4]); b.set_xticklabels(["all", r"after $q_c$", "all", r"after $q_c$"])
    b.text(0.5, -0.135, "Salton Trough", ha="center", color=FAST, fontsize=6.5, fontweight="bold")
    b.text(3.5, -0.135, "E. Transverse Ranges", ha="center", color=RING, fontsize=6.5, fontweight="bold")
    b.set_ylim(-0.15, 0.14); b.set_xlim(-0.7, 4.7)
    b.set_ylabel(r"Same-station median $\Delta\beta_{\mathrm{res}}$")
    panel(b, "b", r"Station level, before and after removing $q_c$")

    c = axs[1, 0]
    c.axvspan(*VS_BAND, color="#FEF3C7", zorder=0)
    scatter(c, berg, "vs_0to8", r"Berg et al. (2021) $V_S$, 0–8 km mean at path midpoint (km s$^{-1}$)", r"Upper-crust $V_S$", "c")
    c.set_xlim(2.55, 3.45)
    c.text(np.mean(VS_BAND), 0.17, "shared\n$V_S$ band", ha="center", fontsize=5.8, color=ACCENT)

    d = axs[1, 1]
    scatter(d, linq, "qs_0to8", r"Lin & Jordan (2023) $Q_S$, 0–8 km mean (resolved nodes)", r"Direct-wave $Q_S$", "d")
    for ax in (a, c, d):
        ax.set_ylim(-0.2, 0.22)
    for name, beta, s in rows:
        print(f"{name:22s} {beta:14s} {s}")
    save(fig, "fig3_independence")


if __name__ == "__main__":
    main()
