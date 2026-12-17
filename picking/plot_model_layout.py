#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Architecture diagram of a c2f Huygens picker checkpoint (CPU only; parameter counts read from the model).

  python picking/plot_model_layout.py --checkpoint checkpoints/huygensnet_c2f.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import torch  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from picking.sweep_stead_c2f_threshold import load_model  # noqa: E402

PHYS, CNN, IO, FUSE = "#f6c28b", "#a9c9ee", "#dddddd", "#b9e3b0"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/huygensnet_c2f.pt"))
    p.add_argument("--output", type=Path, default=Path("outputs/picking/final/interp/model_layout.png"))
    return p.parse_args()


def set_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Noto Sans CJK SC", "Noto Sans CJK TC", "Noto Sans CJK JP"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False


def main():
    args = parse_args()
    set_font()
    model = load_model(args.checkpoint, torch.device("cpu"))[0]
    n = lambda *mods: sum(p.numel() for m in mods for p in m.parameters())  # noqa: E731
    k = lambda v: f"{v / 1000:.1f}k"  # noqa: E731
    total = n(model)
    enc = model.encoder
    win = model.p_layers[0].kernel.local_window_sec
    pool = model.refine_pool_bins / 100.0

    fig, ax = plt.subplots(figsize=(15, 12))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, color, double=False, fs=9):
        if double:
            ax.add_patch(FancyBboxPatch((x - w / 2 + 0.8, y - h / 2 - 0.8), w, h, boxstyle="round,pad=0.4",
                                        fc=color, ec="k", lw=0.8, alpha=0.6))
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4", fc=color, ec="k", lw=1.0))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs)

    def arrow(x0, y0, x1, y1, text=None, color="k", ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.2,
                                     ls=ls, connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text((x0 + x1) / 2 + 0.6, (y0 + y1) / 2, text, fontsize=7.5, color="#444", ha="left", va="center")

    # input + encoder
    box(50, 96, 34, 3.5, "输入波形  6000 × 3（100 Hz，60 s，ENZ，逐道去均值/标准差归一化）", IO)
    box(50, 87.5, 70, 5.5,
        f"多尺度 CNN 编码器  {k(n(enc))}\n"
        "stem(k7,5,3) → 6000×64    ↓2↓2 → 1500×64    ↓2 → 750×96", CNN)
    arrow(50, 94, 50, 90.6)

    # skips
    box(12, 76, 17, 5, f"高分辨率跳连 6000×64\n瓶颈压缩 → 6000×8  ({n(model.skip_bn)})", CNN, fs=8.5)
    box(31, 76, 15, 5, "中分辨率跳连\n1500×64", CNN, fs=8.5)
    arrow(22, 84.6, 13, 78.8)
    arrow(38, 84.6, 31, 78.8)

    # coarse physics path
    box(68, 76, 30, 5, f"粗尺度投影 750×96 → 复波场 u = h + i·0  ({k(n(model.coarse_proj))})\n"
                       f"介质吸收 ρ(t) = softplus(W·h)  ({n(model.medium_from_h)})", PHYS, fs=8.5)
    arrow(62, 84.6, 68, 78.8)
    box(66, 64.5, 32, 6.5,
        f"共享惠更斯–菲涅耳传播块 ×{len(model.shared)}  ({k(n(model.shared))})\n"
        f"u ← LN(u + W·Σ_τ K(τ)·e^(−ρτ)·u(t−τ))，因果窗口 {win:g} s\n"
        "K(τ) = iω/(2πτ)·χ(θ)·e^(−γτ²)·e^(iωτ)，可学习 c, γ, ω, α", PHYS, fs=8.5)
    arrow(68, 73.3, 68, 68)
    box(93, 64.5, 11, 6.5, f"检测头  ({k(n(model.det_head))})\n波场能量 +\n总能量 → det", PHYS, fs=8.5)
    arrow(82.6, 64.5, 86.2, 64.5)

    # branches
    box(68, 52, 34, 5.5,
        f"P / S 分支传播块 ×{len(model.p_layers)}（结构相同、权重独立）\n"
        f"每支 {k(n(model.p_layers))}；学到：S 三层 γ→下限（长记忆），P 两短一长", PHYS, double=True, fs=8.5)
    arrow(68, 61, 68, 55.3)

    # progressive decode (CNN)
    box(31, 52, 22, 5, f"中尺度融合 FuseUp\n上采样场 ⊕ 中跳连 → 1500×96\n每支 {k(n(model.fuse_mid_p))}", FUSE,
        double=True, fs=8.5)
    arrow(50.8, 52, 42.4, 52, "实部")
    arrow(31, 73.3, 31, 54.8)
    box(31, 40, 22, 5, f"细尺度融合 FuseUp\n⊕ 高跳连(8维) → 6000×96\n每支 {k(n(model.fuse_hi_p))}", FUSE,
        double=True, fs=8.5)
    arrow(31, 49.3, 31, 42.8)
    arrow(12, 73.3, 22, 42.8, rad=0.15)

    # heads
    box(68, 38, 30, 6,
        f"波场拾取头（物理提议 w）  每支 {k(n(model.p_wave_head))}\n"
        "输入：上采样的传播场 实部+虚部 6000×96\n（不经过 CNN 跳连）", PHYS, double=True, fs=8.5)
    arrow(68, 49.2, 68, 41.2, "上采样 ×8")
    box(24, 27, 26, 6,
        f"时序 CNN 精修头 r  每支 {k(n(model.p_time_head))}\n"
        f"+ 跳连起跳残差 ({n(model.p_skip_head)})\n训练时整头随机丢弃 {model.time_head_drop:.0%}", CNN, double=True,
        fs=8.5)
    arrow(31, 37.2, 26, 30.2)
    arrow(12, 73.3, 14, 30.2, rad=0.1, ls="--")

    # fusion + outputs
    box(55, 16, 46, 6.5,
        "提议–精修融合（每支）\n"
        f"logit = w′ + σ(w′)·{model.refine_max:g}·tanh(r/{model.refine_max:g})，  w′ = maxpool±{pool:g}s(w)\n"
        "物理决定“有没有、在哪一带”，CNN 只在物理支持处修正精确时刻", FUSE, fs=8.5)
    arrow(68, 34.8, 60, 19.4, "w")
    arrow(30, 23.8, 42, 19.4, "r")
    box(55, 5, 46, 4, "输出：P 概率 6000，S 概率 6000，det 标量；另有 ρ、w、r 供诊断", IO, fs=9)
    arrow(55, 12.6, 55, 7.2)
    arrow(92, 61, 78, 7.2, rad=-0.25, ls="--")

    # legend
    for i, (c, t) in enumerate([(PHYS, "物理路径（惠更斯传播、物理提议）"), (CNN, "CNN 路径（编码、精修）"),
                                (FUSE, "融合 / 解码"), (IO, "输入 / 输出")]):
        ax.add_patch(FancyBboxPatch((2, 18 - i * 3.6), 3, 2, boxstyle="round,pad=0.2", fc=c, ec="k", lw=0.8))
        ax.text(6.2, 19 - i * 3.6, t, fontsize=8.5, va="center")
    ax.text(2, 4, "叠影框 = P、S 各一份", fontsize=8.5)
    ax.set_title(f"惠更斯粗到细拾取器（{args.checkpoint.parent.name}），总参数 {total:,}", fontsize=13)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140, bbox_inches="tight")
    print(f"[done] → {args.output}  params={total:,}")


if __name__ == "__main__":
    main()
