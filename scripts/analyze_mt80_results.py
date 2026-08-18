"""使用 analyzer 模块分析 mt80 结果并生成图表

用法:
  uv run python scripts/analyze_mt80_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# Add QuantGPT to path for analyzer import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "QuantGPT"))

from analyzer.config import CJK_FONTS

# CJK font setup
for f in CJK_FONTS:
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.family"] = f
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "analysis_v2"
    / "output"
    / "research"
    / "multi_period"
    / "mt80"
)
OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "analysis_v2"
    / "output"
    / "research"
    / "mt80_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    returns = pd.read_csv(DATA_DIR / "returns.csv", index_col=0, parse_dates=True)
    ic = pd.read_csv(DATA_DIR / "ic.csv", index_col=0, parse_dates=True)
    with open(DATA_DIR / "summary.json") as f:
        summary = json.load(f)
    return returns, ic, summary


def plot_equity_and_drawdown(returns, output_dir):
    """净值曲线 + 回撤图"""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [2, 1]}
    )

    colors = {"top50": "#1f77b4", "top20": "#ff7f0e", "baseline": "#999999"}
    labels = {
        "top50": "Top-50",
        "top20": "Top-20",
        "baseline": "基准 (csi500+hs300等权)",
    }

    for col in ["top50", "top20", "baseline"]:
        s = returns[col].dropna()
        eq = (1 + s).cumprod()
        ax1.plot(
            eq.index,
            eq.values,
            label=labels[col],
            color=colors[col],
            lw=1.5 if col == "top50" else 1.0,
        )

    ax1.axhline(1.0, color="gray", ls=":", alpha=0.4)
    ax1.set_title(
        "策略净值曲线 (min_train=80, OOF 预测)", fontsize=13, fontweight="bold"
    )
    ax1.set_ylabel("净值")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax1.grid(True, alpha=0.2)

    # Drawdown
    for col in ["top50", "top20", "baseline"]:
        s = returns[col].dropna()
        eq = (1 + s).cumprod()
        dd = (eq / eq.expanding().max() - 1) * 100
        ax2.fill_between(
            dd.index, 0, dd.values, label=labels[col], color=colors[col], alpha=0.3
        )
        ax2.plot(dd.index, dd.values, color=colors[col], lw=0.8)

    ax2.set_title("回撤 (%)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("回撤 %")
    ax2.axhline(0, color="gray", ls=":", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    fig.savefig(
        output_dir / "chart01_equity_drawdown.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    print("  ✓ chart01_equity_drawdown.png")


def plot_yearly_returns(returns, output_dir):
    """逐年收益柱状图"""
    fig, ax = plt.subplots(figsize=(14, 6))

    years = sorted(set(returns.index.year))
    x = np.arange(len(years))
    width = 0.25

    for i, (col, label, c) in enumerate(
        [
            ("top50", "Top-50", "#1f77b4"),
            ("top20", "Top-20", "#ff7f0e"),
            ("baseline", "基准", "#999999"),
        ]
    ):
        s = returns[col].dropna()
        yr_rets = []
        for yr in years:
            yr_data = s[s.index.year == yr]
            yr_rets.append((1 + yr_data).prod() - 1 if len(yr_data) > 0 else 0)
        bars = ax.bar(
            x + i * width,
            [r * 100 for r in yr_rets],
            width,
            label=label,
            color=c,
            alpha=0.85,
        )
        for bar, val in zip(bars, yr_rets, strict=False):
            if abs(val) > 0.03:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (1 if val > 0 else -3),
                    f"{val:+.1%}",
                    ha="center",
                    fontsize=7,
                )

    ax.set_xticks(x + width)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_title("逐年收益对比", fontsize=13, fontweight="bold")
    ax.set_ylabel("收益 %")
    ax.axhline(0, color="gray", ls="-", alpha=0.3)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    fig.savefig(output_dir / "chart02_yearly_returns.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart02_yearly_returns.png")


def plot_ic_timeseries(ic, output_dir):
    """IC 时间序列 + 滚动均值"""
    fig, ax = plt.subplots(figsize=(16, 5))

    ax.bar(
        ic.index,
        ic["ic"].values,
        color=["#2ca02c" if v > 0 else "#d62728" for v in ic["ic"]],
        alpha=0.5,
        width=5,
    )
    rolling = ic["ic"].rolling(26).mean()
    ax.plot(ic.index, rolling.values, color="#1f77b4", lw=2, label="26周滚动均值")

    ax.axhline(0, color="gray", ls="-", alpha=0.5)
    ax.axhline(
        ic["ic"].mean(),
        color="#ff7f0e",
        ls="--",
        lw=1.5,
        label=f"全期均值 {ic['ic'].mean():.4f}",
    )
    ax.set_title(
        f"OOF Rank IC 时间序列 (均值={ic['ic'].mean():.4f}, 正比例={(ic['ic'] > 0).mean():.1%})",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_ylabel("Rank IC")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    fig.savefig(output_dir / "chart03_ic_timeseries.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart03_ic_timeseries.png")


def plot_rolling_performance(returns, output_dir):
    """滚动 52 周收益 + 夏普"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8))

    for col, label, c in [
        ("top50", "Top-50", "#1f77b4"),
        ("top20", "Top-20", "#ff7f0e"),
    ]:
        s = returns[col].dropna()
        roll_ret = s.rolling(52).apply(lambda x: (1 + x).prod() - 1) * 100
        ax1.plot(roll_ret.index, roll_ret.values, label=label, color=c, lw=1.5)

        roll_sharpe = s.rolling(52).apply(
            lambda x: x.mean() / x.std() * np.sqrt(52) if x.std() > 0 else 0
        )
        ax2.plot(roll_sharpe.index, roll_sharpe.values, label=label, color=c, lw=1.5)

    ax1.axhline(0, color="gray", ls=":", alpha=0.4)
    ax1.set_title("滚动 52 周收益 (%)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.2)

    ax2.axhline(0, color="gray", ls=":", alpha=0.4)
    ax2.set_title("滚动 52 周夏普比率", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    fig.savefig(
        output_dir / "chart04_rolling_performance.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    print("  ✓ chart04_rolling_performance.png")


def plot_monthly_heatmap(returns, output_dir):
    """月度收益热力图"""
    s = returns["top50"].dropna()
    monthly = s.resample("ME").apply(lambda x: (1 + x).prod() - 1)

    years = sorted(set(monthly.index.year))
    months = range(1, 13)
    data = np.full((len(months), len(years)), np.nan)

    for i, m in enumerate(months):
        for j, y in enumerate(years):
            idx = pd.Timestamp(year=y, month=m, day=1)
            if idx in monthly.index:
                data[i, j] = monthly.loc[idx]

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(data * 100, cmap="RdYlGn", aspect="auto", vmin=-15, vmax=15)

    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(y) for y in years])
    ax.set_yticks(range(len(months)))
    ax.set_yticklabels([f"{m}月" for m in months])
    ax.set_title("Top-50 月度收益热力图 (%)", fontsize=13, fontweight="bold")

    for i in range(len(months)):
        for j in range(len(years)):
            if not np.isnan(data[i, j]):
                ax.text(
                    j,
                    i,
                    f"{data[i, j] * 100:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black" if abs(data[i, j]) < 0.08 else "white",
                )

    plt.colorbar(im, ax=ax, label="收益 %")
    plt.tight_layout()
    fig.savefig(
        output_dir / "chart05_monthly_heatmap.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    print("  ✓ chart05_monthly_heatmap.png")


def plot_excess_returns(returns, output_dir):
    """超额收益分析"""
    common = returns.dropna(subset=["top50", "baseline"])
    excess = common["top50"] - common["baseline"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8))

    # 累计超额
    cum_excess = (1 + excess).cumprod()
    ax1.plot(cum_excess.index, cum_excess.values, color="#1f77b4", lw=1.5)
    ax1.axhline(1.0, color="gray", ls=":", alpha=0.4)
    ax1.set_title("累计超额收益 (Top-50 vs 基准)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("累计超额")
    ax1.grid(True, alpha=0.2)

    # 周超额分布
    ax2.bar(
        excess.index,
        excess.values * 100,
        color=["#2ca02c" if v > 0 else "#d62728" for v in excess],
        alpha=0.5,
        width=5,
    )
    ax2.axhline(0, color="gray", ls="-", alpha=0.4)
    ax2.set_title(
        f"周超额收益 (均值={excess.mean() * 100:+.2f}%, 胜率={(excess > 0).mean():.1%})",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_ylabel("超额 %")
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    fig.savefig(output_dir / "chart06_excess_returns.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart06_excess_returns.png")


def plot_dashboard(returns, ic, summary, output_dir):
    """综合仪表盘"""
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

    # (0,0): 净值曲线
    ax1 = fig.add_subplot(gs[0, :2])
    for col, label, c in [
        ("top50", "Top-50", "#1f77b4"),
        ("top20", "Top-20", "#ff7f0e"),
        ("baseline", "基准", "#999999"),
    ]:
        s = returns[col].dropna()
        eq = (1 + s).cumprod()
        ax1.plot(
            eq.index, eq.values, label=label, color=c, lw=1.5 if col == "top50" else 1.0
        )
    ax1.axhline(1.0, color="gray", ls=":", alpha=0.4)
    ax1.set_title("净值曲线", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax1.grid(True, alpha=0.2)

    # (0,2): 关键指标表
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis("off")
    metrics_text = f"""关键指标 (min_train=80)

Top-50:
  年化: {summary["top50"]["ann_ret%"]}%
  夏普: {summary["top50"]["sharpe"]}
  回撤: {summary["top50"]["mdd%"]}%
  卡玛: {summary["top50"]["calmar"]}
  周胜率: {summary["top50"]["win_rate%"]}%

Top-20:
  年化: {summary["top20"]["ann_ret%"]}%
  夏普: {summary["top20"]["sharpe"]}
  回撤: {summary["top20"]["mdd%"]}%

基准:
  年化: {summary["baseline"]["ann_ret%"]}%
  夏普: {summary["baseline"]["sharpe"]}

OOF IC: {summary["ic"]:.4f}
IC 周数: {summary["ic_weeks"]}"""
    ax2.text(
        0,
        1,
        metrics_text,
        transform=ax2.transAxes,
        fontsize=8,
        verticalalignment="top",
        bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.8},
    )

    # (1,0): 逐年收益
    ax3 = fig.add_subplot(gs[1, 0])
    s = returns["top50"].dropna()
    years = sorted(set(s.index.year))
    yr_rets = [(1 + s[s.index.year == yr]).prod() - 1 for yr in years]
    colors_bar = ["#2ca02c" if r > 0 else "#d62728" for r in yr_rets]
    ax3.bar(range(len(years)), [r * 100 for r in yr_rets], color=colors_bar, alpha=0.8)
    ax3.set_xticks(range(len(years)))
    ax3.set_xticklabels([str(y) for y in years], fontsize=7)
    ax3.set_title("Top-50 逐年收益 (%)", fontsize=10, fontweight="bold")
    ax3.axhline(0, color="gray", ls="-", alpha=0.3)
    ax3.grid(True, alpha=0.2, axis="y")

    # (1,1): 回撤
    ax4 = fig.add_subplot(gs[1, 1])
    eq = (1 + s).cumprod()
    dd = (eq / eq.expanding().max() - 1) * 100
    ax4.fill_between(dd.index, 0, dd.values, color="#d62728", alpha=0.3)
    ax4.plot(dd.index, dd.values, color="#d62728", lw=0.8)
    ax4.set_title(f"Top-50 回撤 (最大 {dd.min():.1f}%)", fontsize=10, fontweight="bold")
    ax4.set_ylabel("%")
    ax4.grid(True, alpha=0.2)

    # (1,2): IC 分布
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.hist(
        ic["ic"].values * 100, bins=25, color="#1f77b4", alpha=0.7, edgecolor="white"
    )
    ax5.axvline(
        ic["ic"].mean() * 100,
        color="#ff7f0e",
        ls="--",
        lw=1.5,
        label=f"均值 {ic['ic'].mean():.4f}",
    )
    ax5.axvline(0, color="gray", ls="-", alpha=0.5)
    ax5.set_title("IC 分布", fontsize=10, fontweight="bold")
    ax5.set_xlabel("IC")
    ax5.legend(fontsize=7)
    ax5.grid(True, alpha=0.2, axis="y")

    # (2,0): 月度收益热力图
    ax6 = fig.add_subplot(gs[2, :2])
    monthly = s.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    years_m = sorted(set(monthly.index.year))
    months_m = range(1, 13)
    data = np.full((len(months_m), len(years_m)), np.nan)
    for i, m in enumerate(months_m):
        for j, y in enumerate(years_m):
            idx = pd.Timestamp(year=y, month=m, day=1)
            if idx in monthly.index:
                data[i, j] = monthly.loc[idx]
    im = ax6.imshow(data * 100, cmap="RdYlGn", aspect="auto", vmin=-15, vmax=15)
    ax6.set_xticks(range(len(years_m)))
    ax6.set_xticklabels([str(y) for y in years_m], fontsize=8)
    ax6.set_yticks(range(len(months_m)))
    ax6.set_yticklabels([f"{m}月" for m in months_m], fontsize=8)
    ax6.set_title("Top-50 月度收益热力图 (%)", fontsize=10, fontweight="bold")
    for i in range(len(months_m)):
        for j in range(len(years_m)):
            if not np.isnan(data[i, j]):
                ax6.text(
                    j,
                    i,
                    f"{data[i, j] * 100:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="black" if abs(data[i, j]) < 0.08 else "white",
                )
    plt.colorbar(im, ax=ax6)

    # (2,2): 超额 vs 基准散点
    ax7 = fig.add_subplot(gs[2, 2])
    common = returns.dropna(subset=["top50", "baseline"])
    ax7.scatter(
        common["baseline"] * 100, common["top50"] * 100, alpha=0.4, s=15, c="#1f77b4"
    )
    ax7.axhline(0, color="gray", ls=":", alpha=0.4)
    ax7.axvline(0, color="gray", ls=":", alpha=0.4)
    lim = (
        max(
            abs(common[["top50", "baseline"]].max().max()),
            abs(common[["top50", "baseline"]].min().min()),
        )
        * 100
        * 1.1
    )
    ax7.plot([-lim, lim], [-lim, lim], color="gray", ls="--", alpha=0.3)
    ax7.set_xlim(-lim, lim)
    ax7.set_ylim(-lim, lim)
    ax7.set_xlabel("基准周收益 %", fontsize=8)
    ax7.set_ylabel("Top-50 周收益 %", fontsize=8)
    ax7.set_title(
        f"周收益散点 (r={common['top50'].corr(common['baseline']):.2f})",
        fontsize=10,
        fontweight="bold",
    )
    ax7.grid(True, alpha=0.2)

    fig.suptitle(
        "QuantGPT 30因子 Walk-Forward Ridge 综合分析 (min_train=80, OOF)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(output_dir / "chart07_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ chart07_dashboard.png")


def main():
    print("加载数据...")
    returns, ic, summary = load_data()

    s = returns["top50"].dropna()
    print("\n数据概览:")
    print(f"  Top-50: {len(s)}周, {s.index[0].date()} → {s.index[-1].date()}")
    print(f"  IC: {len(ic)}周, 均值={ic['ic'].mean():.4f}")
    print("\n生成图表...")

    plot_equity_and_drawdown(returns, OUTPUT_DIR)
    plot_yearly_returns(returns, OUTPUT_DIR)
    plot_ic_timeseries(ic, OUTPUT_DIR)
    plot_rolling_performance(returns, OUTPUT_DIR)
    plot_monthly_heatmap(returns, OUTPUT_DIR)
    plot_excess_returns(returns, OUTPUT_DIR)
    plot_dashboard(returns, ic, summary, OUTPUT_DIR)

    print(f"\n全部图表已生成: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
