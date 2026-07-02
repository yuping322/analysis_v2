"""
可视化报告模块 (Tear Sheet) — 已废弃

基于 alphalens-reloaded plotting.py 的关键图表函数 (matplotlib)。

# deprecated: use FactorReport from factor_report.py
"""

from __future__ import annotations

import warnings
import logging

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from ..core import ic_core

from .unified_types import EvaluationResult, QualityGateResult

warnings.warn(
    "reporting.py is deprecated — use FactorReport from factor_report.py "
    "or ReportBuilder from report_builder.py instead. "
    "This will be removed in v2.0.",
    DeprecationWarning, stacklevel=2,
)

logger = logging.getLogger(__name__)


# ── 中文/Unicode 字体检测 ──────────────────────────────────────────
def _setup_cjk_font():
    """尝试设置支持 CJK 的 matplotlib 字体"""
    import platform

    system = platform.system()
    font_candidates = []
    if system == "Darwin":  # macOS
        font_candidates = [
            "PingFang SC",
            "Heiti SC",
            "STHeiti",
            "Apple LiGothic",
            "Apple SD Gothic Neo",
        ]
    elif system == "Windows":
        font_candidates = ["Microsoft YaHei", "SimHei", "SimSun"]
    else:  # Linux
        font_candidates = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]

    for fname in font_candidates:
        try:
            matplotlib.font_manager.findfont(fname, fallback_to_default=False)
            matplotlib.rcParams["font.family"] = fname
            return
        except Exception:
            continue


_setup_cjk_font()
matplotlib.rcParams["axes.unicode_minus"] = False

DECIMAL_TO_BPS = 10000


# ── IC 图表 ─────────────────────────────────────────────────────────


def plot_ic_timeseries(
    ic_series: pd.Series,
    rolling_window: int = 22,
    ax: plt.Axes | None = None,
    title: str = "IC Time Series",
) -> plt.Axes:
    """IC 时序图 + 滚动均线 (alphalens plot_ic_ts)"""
    warnings.warn(
        "plot_ic_timeseries is deprecated — use FactorReport from factor_report.py instead. "
        "This will be removed in v2.0.",
        DeprecationWarning, stacklevel=2,
    )
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(14, 4))

    ic_series.plot(alpha=0.7, ax=ax, lw=0.7, color="steelblue")
    ic_series.rolling(window=rolling_window).mean().plot(
        ax=ax, color="forestgreen", lw=2, alpha=0.8
    )

    ax.set_ylabel("IC")
    ax.set_title(title)
    ax.axhline(0.0, linestyle="-", color="black", lw=1, alpha=0.8)
    ax.legend(["IC", f"{rolling_window}d MA"], loc="upper right")
    ax.text(
        0.05,
        0.95,
        f"Mean {ic_series.mean():.4f}\nStd {ic_series.std():.4f}",
        fontsize=12,
        bbox={"facecolor": "white", "alpha": 1, "pad": 5},
        transform=ax.transAxes,
        verticalalignment="top",
    )
    return ax


def plot_ic_distribution(
    ic_series: pd.Series,
    ax: plt.Axes | None = None,
    title: str = "IC Distribution",
) -> plt.Axes:
    """IC 分布直方图 + KDE (alphalens plot_ic_hist)"""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(14, 4))

    ic_clean = ic_series.replace([np.nan, np.inf, -np.inf], 0.0)
    ax.hist(ic_clean, bins=50, density=True, alpha=0.6, color="steelblue", label="IC")
    kde_x = np.linspace(ic_clean.min(), ic_clean.max(), 200)
    kde = scipy_stats.gaussian_kde(ic_clean)
    ax.plot(kde_x, kde(kde_x), color="darkred", lw=2, label="KDE")

    ax.set_title(title)
    ax.set_xlabel("IC")
    ax.axvline(ic_clean.mean(), color="w", linestyle="dashed", linewidth=2)
    ax.text(
        0.05,
        0.95,
        f"Mean {ic_clean.mean():.4f}\nStd {ic_clean.std():.4f}",
        fontsize=12,
        bbox={"facecolor": "white", "alpha": 1, "pad": 5},
        transform=ax.transAxes,
        verticalalignment="top",
    )
    ax.legend()
    return ax


def plot_ic_qq(
    ic_series: pd.Series,
    ax: plt.Axes | None = None,
    title: str = "IC Q-Q Plot",
) -> plt.Axes:
    """IC Q-Q 图 (alphalens plot_ic_qq)"""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(14, 4))

    ic_clean = ic_series.replace([np.nan, np.inf, -np.inf], 0.0).values
    scipy_stats.probplot(ic_clean, dist=scipy_stats.norm, plot=ax)
    ax.set_title(title)
    ax.set_ylabel("Observed Quantile")
    ax.set_xlabel("Normal Distribution Quantile")
    return ax


def plot_monthly_ic_heatmap(
    ic_series: pd.Series,
    ax: plt.Axes | None = None,
    title: str = "Monthly IC Heatmap",
) -> plt.Axes:
    """月度 IC 热力图"""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(14, 5))

    ic_df = pd.DataFrame({"ic": ic_series})
    ic_df["year"] = ic_df.index.year
    ic_df["month"] = ic_df.index.month
    pivot = ic_df.pivot_table(
        values="ic", index="year", columns="month", aggfunc="mean"
    )

    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=-0.1, vmax=0.1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"M{m:02d}" for m in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="IC")
    return ax


# ── 分组收益图表 ────────────────────────────────────────────────────


def plot_quantile_returns_bar(
    q_returns: dict[str, float],
    ax: plt.Axes | None = None,
    title: str = "Mean Return by Quantile",
) -> plt.Axes:
    """分位数收益柱状图 (alphalens plot_quantile_returns_bar)"""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(14, 4))

    q_keys = sorted(q_returns.keys())
    values = [q_returns[k] * DECIMAL_TO_BPS for k in q_keys]
    colors = ["#d7191c" if v < 0 else "#1a9641" for v in values]

    bars = ax.bar(q_keys, values, color=colors, alpha=0.7)
    ax.axhline(0, color="black", lw=1)
    ax.set_title(title)
    ax.set_ylabel("Mean Return (bps)")
    ax.set_xlabel("Quantile")

    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    return ax


def plot_cumulative_returns(
    cumulative_series: pd.Series,
    ax: plt.Axes | None = None,
    title: str = "Cumulative Return (Long-Short)",
) -> plt.Axes:
    """多空累计收益曲线"""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(14, 4))

    cumulative_series.plot(ax=ax, lw=2, color="steelblue")
    ax.axhline(1.0, linestyle="-", color="black", lw=1, alpha=0.5)
    ax.set_title(title)
    ax.set_ylabel("Cumulative Return")
    ax.set_xlabel("Date")
    ax.legend(["Long-Short"])
    return ax


def plot_spread_timeseries(
    spread_series: pd.Series,
    ax: plt.Axes | None = None,
    title: str = "Spread Return Time Series",
) -> plt.Axes:
    """多空收益时间序列"""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(14, 4))

    spread_series.plot(ax=ax, lw=0.7, alpha=0.6, color="steelblue")
    ax.axhline(0, color="black", lw=1)
    ax.set_title(title)
    ax.set_ylabel("Spread Return")
    return ax


def plot_decay_curve(
    ic_by_period: dict[int, float],
    ax: plt.Axes | None = None,
    title: str = "IC Decay Curve",
) -> plt.Axes:
    """IC 衰减柱状图"""
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(8, 4))

    periods = sorted(ic_by_period.keys())
    values = [ic_by_period[p] for p in periods]
    colors = ["#d7191c" if v < 0 else "#1a9641" for v in values]

    ax.bar([str(p) for p in periods], values, color=colors, alpha=0.7)
    ax.axhline(0, color="black", lw=1)
    ax.set_title(title)
    ax.set_xlabel("Holding Period (days)")
    ax.set_ylabel("IC")
    max_abs = max(abs(v) for v in values) if values else 0.01
    for p, v in zip(periods, values):
        ax.text(str(p), v + max_abs * 0.02, f"{v:.4f}", ha="center", fontsize=9)
    return ax


# ── 信息表 ──────────────────────────────────────────────────────────


def plot_information_table(
    ic_series: pd.Series,
    return_df: bool = False,
) -> pd.DataFrame | None:
    """IC 统计表 (alphalens plot_information_table)"""
    ic_t = pd.DataFrame({"IC": ic_series.dropna()})
    summary = pd.DataFrame(
        {
            "IC Mean": [ic_t["IC"].mean()],
            "IC Std": [ic_t["IC"].std()],
            "Risk-Adjusted IC (IR)": [ic_t["IC"].mean() / ic_t["IC"].std()],
        }
    )
    t_stat, p_val = ic_core.ic_significance(ic_t["IC"], return_t_stat=True)
    summary["t-stat(IC)"] = t_stat
    summary["p-value(IC)"] = p_val
    summary["IC Skew"] = scipy_stats.skew(ic_t["IC"])
    summary["IC Kurtosis"] = scipy_stats.kurtosis(ic_t["IC"])
    return summary if return_df else None


# ── 综合 Tear Sheet ─────────────────────────────────────────────────


def create_tear_sheet(
    qg_result: QualityGateResult,
    title: str = "Factor Evaluation Report",
    figsize: tuple[int, int] = (16, 14),
    save_path: str | None = None,
) -> plt.Figure:
    """生成综合 Tear Sheet (matplotlib 多面板报告).

    # deprecated: use FactorReport from factor_report.py

    布局:
    Row 1: IC 时序图 | IC 分布直方图
    Row 2: 分组收益柱状图 | 多空累计收益曲线
    Row 3: IC 衰减图 | IC 热力图 (optional)
    Row 4: 信息表 (text)
    """
    warnings.warn(
        "create_tear_sheet is deprecated — use FactorReport from factor_report.py instead. "
        "This will be removed in v2.0.",
        DeprecationWarning, stacklevel=2,
    )
    ic = qg_result.ic_analysis
    grp = qg_result.group_analysis

    fig, axes = plt.subplots(3, 2, figsize=figsize)
    fig.suptitle(title, fontsize=16, y=0.98)

    # Row 1: IC
    if ic.rolling_ic is not None and len(ic.rolling_ic) > 0:
        plot_ic_timeseries(ic.rolling_ic, ax=axes[0, 0], title="Rank IC Time Series")
        plot_ic_distribution(ic.rolling_ic, ax=axes[0, 1], title="IC Distribution")
    else:
        axes[0, 0].text(
            0.5, 0.5, "No IC data", ha="center", va="center",
            transform=axes[0, 0].transAxes,
        )
        axes[0, 1].text(
            0.5, 0.5, "No IC data", ha="center", va="center",
            transform=axes[0, 1].transAxes,
        )

    # Row 2: Group Returns
    if grp.q_returns:
        plot_quantile_returns_bar(
            grp.q_returns, ax=axes[1, 0], title="Mean Return by Quantile"
        )
    else:
        axes[1, 0].text(
            0.5, 0.5, "No group return data", ha="center", va="center",
            transform=axes[1, 0].transAxes,
        )

    if grp.cumulative_returns is not None:
        plot_cumulative_returns(
            grp.cumulative_returns, ax=axes[1, 1],
            title="Cumulative Spread (Long-Short)",
        )
    else:
        axes[1, 1].text(
            0.5, 0.5, "No cumulative data", ha="center", va="center",
            transform=axes[1, 1].transAxes,
        )

    # Row 3: Decay + Monthly IC
    if ic.ic_by_period:
        plot_decay_curve(ic.ic_by_period, ax=axes[2, 0], title="IC Decay by Period")
    else:
        axes[2, 0].text(
            0.5, 0.5, "No decay data", ha="center", va="center",
            transform=axes[2, 0].transAxes,
        )

    if ic.monthly_ic is not None:
        plot_monthly_ic_heatmap(
            ic.rolling_ic, ax=axes[2, 1], title="Monthly IC Heatmap"
        )
    else:
        axes[2, 1].text(
            0.5, 0.5, "No monthly IC data", ha="center", va="center",
            transform=axes[2, 1].transAxes,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Tear sheet saved to {save_path}")

    return fig

def create_summary_table(
    result: EvaluationResult | QualityGateResult,
    factor_name: str = "factor",
) -> pd.DataFrame:
    warnings.warn(
        "create_summary_table is deprecated — use FactorReport from factor_report.py instead. "
        "This will be removed in v2.0.",
        DeprecationWarning, stacklevel=2,
    )
    # Forward to EvaluationResult.summary() to eliminate duplicate extraction code
    if isinstance(result, QualityGateResult):
        # Wrap in minimal EvaluationResult for uniformity
        er = EvaluationResult(
            factor_name=factor_name,
            factor_id=factor_name,
            quality_gate=result,
        )
        return er.summary()
    return result.summary()
