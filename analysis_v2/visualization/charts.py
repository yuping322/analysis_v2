"""Factor analysis visualization charts."""
from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from scipy import stats


def plot_ic_timeseries(
    ic_series: pd.Series,
    title: str = "IC Time Series",
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """Plot daily IC values with rolling mean and std bands."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(ic_series.index, ic_series.values, label="Daily IC", color="steelblue", linewidth=0.8)

    rolling_mean = ic_series.rolling(20).mean()
    rolling_std = ic_series.rolling(20).std()
    ax.plot(ic_series.index, rolling_mean, label="20d Rolling Mean", color="coral", linestyle="--", linewidth=1.2)
    ax.fill_between(
        ic_series.index,
        rolling_mean - rolling_std,
        rolling_mean + rolling_std,
        alpha=0.15,
        color="coral",
        label="±1 Std",
    )

    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.7)

    ic_mean = ic_series.mean()
    ic_ir = ic_mean / ic_series.std() if ic_series.std() != 0 else 0.0
    ic_positive_ratio = (ic_series > 0).mean()
    ax.set_title(
        f"{title}\nIC Mean: {ic_mean:.4f} | IC IR: {ic_ir:.4f} | IC Positive: {ic_positive_ratio:.2%}",
        fontsize=11,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("IC")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_ic_decay(
    ic_decay: dict[int, float],
    title: str = "IC Decay Curve",
    figsize: tuple = (8, 5),
) -> plt.Figure:
    """Bar chart of IC by holding period."""
    fig, ax = plt.subplots(figsize=figsize)
    periods = list(ic_decay.keys())
    values = list(ic_decay.values())
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in values]

    bars = ax.bar(periods, values, color=colors, width=0.6, edgecolor="gray", linewidth=0.5)
    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.7)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.002 if val >= 0 else -0.008),
            f"{val:.4f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9,
        )

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Holding Period (Days)")
    ax.set_ylabel("IC")
    ax.set_xticks(periods)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_group_returns(
    group_returns: list[float],
    quantile_labels: list[str] | None = None,
    title: str = "Group Returns",
    figsize: tuple = (8, 5),
) -> plt.Figure:
    """Bar chart of cumulative returns per quantile group."""
    fig, ax = plt.subplots(figsize=figsize)
    n = len(group_returns)
    if quantile_labels is None:
        quantile_labels = [f"Q{i + 1}" for i in range(n)]

    colors = ["#3498db" if i == 0 else "#e74c3c" if i == n - 1 else "#95a5a6" for i in range(n)]
    bars = ax.bar(quantile_labels, group_returns, color=colors, width=0.6, edgecolor="gray", linewidth=0.5)

    for bar, val in zip(bars, group_returns):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.001 if val >= 0 else -0.005),
            f"{val:.4f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9,
        )

    spread = group_returns[-1] - group_returns[0]
    ax.annotate(
        f"Spread (Q{n} - Q1): {spread:.4f}",
        xy=(0.5, 0.95),
        xycoords="axes fraction",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    ax.set_title(title, fontsize=12)
    ax.set_ylabel("Cumulative Return")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "Factor Correlation Matrix",
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """Heatmap of factor correlations."""
    fig, ax = plt.subplots(figsize=figsize)
    n = corr_matrix.shape[0]
    im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Correlation", fontsize=10)

    for i in range(n):
        for j in range(n):
            val = corr_matrix.values[i, j]
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr_matrix.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(corr_matrix.index, fontsize=9)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    return fig


def plot_factor_radar(
    scores: dict[str, float],
    title: str = "Factor Quality Radar",
    figsize: tuple = (8, 8),
) -> plt.Figure:
    """Radar chart for multi-dimensional factor scoring."""
    dimensions = ["IC_mean", "IC_IR", "IC_positive_ratio", "Sharpe", "Calmar", "Stability"]
    values = [scores.get(d, 0.0) for d in dimensions]
    values = [min(max(v, 0), 100) for v in values]

    n = len(dimensions)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))
    ax.fill(angles, values, alpha=0.25, color="#3498db")
    ax.plot(angles, values, color="#3498db", linewidth=2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dimensions, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)], fontsize=8)
    ax.set_title(title, fontsize=12, pad=20)
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_equity_curve(
    equity: pd.Series,
    benchmark: pd.Series | None = None,
    title: str = "Equity Curve",
    figsize: tuple = (12, 6),
) -> plt.Figure:
    """Line chart of cumulative returns with optional benchmark and drawdown shading."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(equity.index, equity.values, label="Strategy", color="#2ecc71", linewidth=1.2)
    if benchmark is not None:
        common_idx = equity.index.intersection(benchmark.index)
        ax1.plot(
            common_idx,
            benchmark.loc[common_idx].values,
            label="Benchmark",
            color="#95a5a6",
            linewidth=1.0,
            linestyle="--",
        )

    total_return = (equity.iloc[-1] / equity.iloc[0]) - 1 if len(equity) > 1 else 0.0
    running_max = equity.expanding().max()
    drawdown = (equity - running_max) / running_max
    max_dd = drawdown.min()

    ax1.fill_between(equity.index, 0, equity.values, alpha=0.1, color="#2ecc71")
    ax1.set_title(
        f"{title}\nTotal Return: {total_return:.2%} | Max Drawdown: {max_dd:.2%}",
        fontsize=11,
    )
    ax1.set_ylabel("Cumulative Return")
    ax1.legend(loc="best", fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(drawdown.index, drawdown.values, 0, color="#e74c3c", alpha=0.4)
    ax2.set_ylabel("Drawdown")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_rolling_metrics(
    returns: pd.Series,
    window: int = 60,
    figsize: tuple = (12, 8),
) -> plt.Figure:
    """Subplots of rolling Sharpe, volatility, max drawdown, and win rate."""
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)

    rolling_sharpe = returns.rolling(window).apply(
        lambda x: x.mean() / x.std() if x.std() != 0 else 0.0
    )
    axes[0].plot(rolling_sharpe.index, rolling_sharpe.values, color="#3498db", linewidth=0.8)
    axes[0].axhline(y=0, color="gray", linestyle="-", linewidth=0.5)
    axes[0].set_ylabel(f"Rolling Sharpe ({window}d)")
    axes[0].grid(True, alpha=0.3)

    rolling_vol = returns.rolling(window).std()
    axes[1].plot(rolling_vol.index, rolling_vol.values, color="#e67e22", linewidth=0.8)
    axes[1].set_ylabel(f"Rolling Volatility ({window}d)")
    axes[1].grid(True, alpha=0.3)

    rolling_max = returns.expanding().max()
    rolling_dd = (returns - rolling_max) / rolling_max
    rolling_max_dd = rolling_dd.rolling(window).min()
    axes[2].fill_between(
        rolling_max_dd.index, rolling_max_dd.values, 0, color="#e74c3c", alpha=0.4
    )
    axes[2].set_ylabel(f"Rolling Max DD ({window}d)")
    axes[2].grid(True, alpha=0.3)

    rolling_win = returns.rolling(window).apply(lambda x: (x > 0).mean())
    axes[3].plot(rolling_win.index, rolling_win.values, color="#2ecc71", linewidth=0.8)
    axes[3].axhline(y=0.5, color="gray", linestyle="--", linewidth=0.5)
    axes[3].set_ylabel(f"Rolling Win Rate ({window}d)")
    axes[3].set_xlabel("Date")
    axes[3].grid(True, alpha=0.3)

    fig.suptitle("Rolling Performance Metrics", fontsize=12, y=1.01)
    fig.tight_layout()
    return fig


def plot_ic_distribution(
    ic_series: pd.Series,
    title: str = "IC Distribution",
    figsize: tuple = (8, 5),
) -> plt.Figure:
    """Histogram of IC values with fitted normal overlay."""
    fig, ax = plt.subplots(figsize=figsize)
    values = ic_series.dropna()

    ax.hist(values, bins=50, density=True, alpha=0.6, color="#3498db", edgecolor="white", linewidth=0.5)

    mu, sigma = values.mean(), values.std()
    x = np.linspace(values.min(), values.max(), 200)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), color="#e74c3c", linewidth=2, label="Fitted Normal")

    ax.axvline(mu, color="#e74c3c", linestyle="--", linewidth=1.2, label=f"Mean: {mu:.4f}")
    ax.axvline(0, color="gray", linestyle="-", linewidth=0.8, label="Zero")

    skewness = values.skew()
    kurtosis = values.kurtosis()
    ax.set_title(
        f"{title}\nSkewness: {skewness:.4f} | Kurtosis: {kurtosis:.4f}",
        fontsize=11,
    )
    ax.set_xlabel("IC")
    ax.set_ylabel("Density")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
