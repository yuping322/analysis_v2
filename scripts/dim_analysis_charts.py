#!/usr/bin/env python3
"""
维度分析图表: alpha 贡献热力图 + 累计曲线 + 多周期对比

3 张图:
  Fig1 - Alpha 热力图: 维度 × 月份, ✓ = 该月正 alpha
  Fig2 - Alpha 累计曲线: 每个维度的累计 alpha 随时间变化
  Fig3 - Alpha 多时间窗口: 5d/20d/60d 滚动 alpha 对比

输出:
  data_cache/temp/evaluation/market_analysis/dim_alpha_heatmap.png
  data_cache/temp/evaluation/market_analysis/dim_alpha_cumulative.png
  data_cache/temp/evaluation/market_analysis/dim_alpha_windows.png
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CN = {
    "Defense": "防御底仓",
    "Alpha": "进攻Alpha",
    "SMB": "小盘SMB",
    "Theme": "短线题材",
    "Growth": "成长性",
    "Leverage": "杠杆风险",
    "Accounting": "会计质量",
    "Activity": "交易活跃",
    "Oscillator": "技术摆动",
    "Liquidity": "流动性偿债",
    "Efficiency": "运营效率",
    "CashFlow": "现金流质量",
    "Analyst": "分析师预期",
}

ALL_DIMS = list(CN.keys())
# CSV 列名格式为 "Defense_alpha"
COL_MAP = {dim: f"{dim}_alpha" for dim in ALL_DIMS}
OUT_DIR = Path("data_cache/temp/evaluation/market_analysis")


def setup_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    _FONT_CANDIDATES = [
        "PingFang SC",
        "PingFang HK",
        "Heiti TC",
        "STHeiti",
        "Kaiti SC",
        "Arial Unicode MS",
        "SimHei",
        "Noto Sans CJK SC",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in _FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    else:
        plt.rcParams["font.sans-serif"] = ["PingFang HK", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def fig1_alpha_heatmap(alphas: pd.DataFrame) -> str:
    """Fig1: 维度 × 月份 热力图, ✓ = alpha > 0"""
    plt = setup_plt()
    df = alphas.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")

    dims = [COL_MAP[d] for d in ALL_DIMS]
    monthly = df.groupby("month")[dims].mean()
    months_str = [str(m) for m in monthly.index]

    data = monthly.values.T  # dims × months
    p90 = np.percentile(np.abs(data), 90)
    vmax = max(p90, 1e-6)

    fig, ax = plt.subplots(figsize=(max(14, len(months_str) * 0.32), 8))

    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_yticks(range(len(ALL_DIMS)))
    ax.set_yticklabels([CN[d] for d in ALL_DIMS], fontsize=9)
    ax.set_xticks(range(len(months_str)))
    ax.set_xticklabels(months_str, rotation=45, ha="right", fontsize=6)

    for i in range(len(ALL_DIMS)):
        for j in range(len(months_str)):
            val = data[i, j]
            pct = val * 100
            color = "white" if abs(pct) > vmax * 100 * 0.6 else "black"
            ax.text(
                j,
                i,
                f"{pct:.2f}%",
                ha="center",
                va="center",
                fontsize=6,
                color=color,
                fontweight="bold",
            )

    ax.set_title(
        "维度 Alpha 热力图 (%)\n"
        "【怎么看】绿色=该月维度跑赢大盘, 红色=跑输。数值=月度平均 alpha\n"
        "横向看: 某维度持续绿色=靠谱; 纵向看: 某月全绿=市场容易赚钱",
        fontsize=11,
        pad=18,
    )
    fig.colorbar(im, ax=ax, shrink=0.6, label="月度 alpha")

    plt.tight_layout()
    path = OUT_DIR / "dim_alpha_heatmap.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Fig1 Alpha 热力图: {path}")
    return str(path)


def fig2_alpha_cumulative(alphas: pd.DataFrame) -> str:
    """Fig2: 累计 alpha 曲线, 按梯队分色"""
    plt = setup_plt()
    df = alphas.copy()
    df["date"] = pd.to_datetime(df["date"])

    fig, axes = plt.subplots(3, 1, figsize=(16, 14), sharex=True)

    tiers = {
        "🥇 主力维度 (贡献率>=50%)": [
            "Defense",
            "SMB",
            "Leverage",
            "Efficiency",
            "CashFlow",
        ],
        "🥈 中等贡献 (30-50%)": [
            "Accounting",
            "Alpha",
            "Growth",
            "Analyst",
            "Liquidity",
        ],
        "🥉 高弹性 (<30%)": ["Theme", "Oscillator", "Activity"],
    }

    tier_desc = {
        "🥇 主力维度 (贡献率>=50%)": "怎么看: 曲线向上=持续赚钱, 向下=持续亏钱。斜率越陡=赚/亏越快。\n这组是稳定器: 波动小, 大多数月份正贡献",
        "🥈 中等贡献 (30-50%)": "怎么看: 同左。这组是轮动者: 时赚时亏, 但拉长看亏不多。适合用来做风格择时",
        "🥉 高弹性 (<30%)": "怎么看: 同左。这组是爆发型: 平时亏, 但一赚钱就猛赚。适合在特定时期(如抱团期)配置",
    }

    colors = [
        "#2196F3",
        "#FF9800",
        "#4CAF50",
        "#9C27B0",
        "#00BCD4",
        "#F44336",
        "#3F51B5",
        "#FF5722",
        "#795548",
        "#607D8B",
        "#E91E63",
        "#009688",
        "#CDDC39",
    ]

    for ti, (tier_name, dims) in enumerate(tiers.items()):
        ax = axes[ti]
        for di, dim in enumerate(dims):
            col = COL_MAP[dim]
            cum = df[col].cumsum() * 100
            ax.plot(
                df["date"],
                cum,
                label=f"{CN[dim]}({dim})",
                color=colors[(ti * 5 + di) % len(colors)],
                linewidth=1.2,
                alpha=0.9,
            )
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_ylabel("累计 alpha (%)", fontsize=9)
        ax.set_title(f"{tier_name}\n{tier_desc[tier_name]}", fontsize=10, loc="left")
        ax.legend(fontsize=7, ncol=3, loc="lower left")
        ax.grid(True, alpha=0.2)

    axes[-1].set_xlabel("日期", fontsize=9)
    fig.suptitle(
        "累计 Alpha 曲线: 每个维度选 Top10% 股票能赚多少钱?\n"
        "数值 = (Top10% 平均涨幅 - 全市场平均涨幅) 的累计和。>0 = 选股有效, 曲线越陡越有效",
        fontsize=12,
        y=1.01,
    )

    plt.tight_layout()
    path = OUT_DIR / "dim_alpha_cumulative.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Fig2 累计 Alpha 曲线: {path}")
    return str(path)


def fig3_alpha_windows(alphas: pd.DataFrame) -> str:
    """Fig3: 多时间窗口对比 (5d / 20d / 60d 滚动 alpha)"""
    plt = setup_plt()
    df = alphas.copy()
    df["date"] = pd.to_datetime(df["date"])

    fig, axes = plt.subplots(5, 3, figsize=(18, 18))
    axes = axes.flatten()

    windows = [5, 20, 60]
    w_labels = ["5天滚动", "20天滚动", "60天滚动"]
    w_colors = ["#FF9800", "#2196F3", "#4CAF50"]
    w_widths = [0.5, 0.8, 1.5]

    for idx, dim in enumerate(ALL_DIMS):
        ax = axes[idx]
        col = COL_MAP[dim]
        for _wi, (w, wl, wc, lw) in enumerate(
            zip(windows, w_labels, w_colors, w_widths, strict=False)
        ):
            roll = df[col].rolling(w, min_periods=max(3, w // 3)).mean() * 100
            ax.plot(df["date"], roll, label=wl, color=wc, linewidth=lw, alpha=0.8)

        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.4)
        ax.set_title(f"{CN[dim]}", fontsize=9, fontweight="bold")
        ax.legend(fontsize=5, loc="upper left")
        ax.tick_params(axis="x", labelsize=5, rotation=45)
        ax.tick_params(axis="y", labelsize=6)

    # Extra subplot: legend + description
    if len(ALL_DIMS) < len(axes):
        ax = axes[len(ALL_DIMS)]
        ax.axis("off")
        desc = (
            "【怎么看这张图】\n"
            "每条线 = 不同天数的滚动平均 alpha\n"
            "  橙色(5天) = 短期表现, 波动大\n"
            "  蓝色(20天) = 中期趋势, 较平滑\n"
            "  绿色(60天) = 长期趋势, 最平滑\n\n"
            "线在 0 以上 = 这个维度最近在赚钱\n"
            "线在 0 以下 = 这个维度最近在亏钱\n"
            "三条线方向一致 = 涨跌趋势明确\n"
            "三条线方向混乱 = 近期无明确方向\n\n"
            "用法: 看哪个维度的绿线在 0 以上,\n"
            "说明该维度长期有效, 可重配\n"
            "绿线在 0 以下的维度少碰\n"
            "橙线突然上穿绿线 = 短期爆发信号"
        )
        ax.text(
            0.05,
            0.95,
            desc,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
        )

    for j in range(len(ALL_DIMS) + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        "每个维度在不同时间周期的 Alpha 表现\n"
        "【怎么看】线 > 0 = 能赚钱, < 0 = 亏钱。橙(5天)波动大, 绿(60天)趋势稳",
        fontsize=12,
        y=1.01,
    )
    plt.tight_layout()
    path = OUT_DIR / "dim_alpha_windows.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Fig3 多时间窗口 Alpha: {path}")
    return str(path)


def main():
    print("=" * 70)
    print("  维度分析图表生成: Alpha 热力图 + 累计曲线 + 多窗口对比")
    print("=" * 70)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    alphas = pd.read_csv(OUT_DIR / "dim_daily_alpha.csv")
    print(f"  加载 alpha 数据: {len(alphas)} 天")

    fig1_alpha_heatmap(alphas)
    fig2_alpha_cumulative(alphas)
    fig3_alpha_windows(alphas)

    print(f"\n  {'=' * 70}")
    print(f"  3 张图已生成到 {OUT_DIR}/")
    print("  - dim_alpha_heatmap.png    (维度×月份 热力图)")
    print("  - dim_alpha_cumulative.png (累计alpha曲线, 按梯队分色)")
    print("  - dim_alpha_windows.png    (5d/20d/60d 滚动alpha)")
    print(f"  {'=' * 70}")


if __name__ == "__main__":
    main()
