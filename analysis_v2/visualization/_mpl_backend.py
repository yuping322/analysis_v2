"""Factor analysis visualization charts."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    ax.plot(
        ic_series.index,
        ic_series.values,
        label="Daily IC",
        color="steelblue",
        linewidth=0.8,
    )

    rolling_mean = ic_series.rolling(20).mean()
    rolling_std = ic_series.rolling(20).std()
    ax.plot(
        ic_series.index,
        rolling_mean,
        label="20d Rolling Mean",
        color="coral",
        linestyle="--",
        linewidth=1.2,
    )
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

    bars = ax.bar(
        periods, values, color=colors, width=0.6, edgecolor="gray", linewidth=0.5
    )
    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.7)

    for bar, val in zip(bars, values, strict=False):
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

    colors = [
        "#3498db" if i == 0 else "#e74c3c" if i == n - 1 else "#95a5a6"
        for i in range(n)
    ]
    bars = ax.bar(
        quantile_labels,
        group_returns,
        color=colors,
        width=0.6,
        edgecolor="gray",
        linewidth=0.5,
    )

    for bar, val in zip(bars, group_returns, strict=False):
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
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "lightyellow", "alpha": 0.8},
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
            ax.text(
                j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color
            )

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
    dimensions = [
        "IC_mean",
        "IC_IR",
        "IC_positive_ratio",
        "Sharpe",
        "Calmar",
        "Stability",
    ]
    values = [scores.get(d, 0.0) for d in dimensions]
    values = [min(max(v, 0), 100) for v in values]

    n = len(dimensions)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"polar": True})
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
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=figsize, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.plot(
        equity.index, equity.values, label="Strategy", color="#2ecc71", linewidth=1.2
    )
    if benchmark is not None:
        common_idx = equity.index.intersection(benchmark.index)
        ax1.plot(
            common_idx,
            benchmark.loc[common_idx].to_numpy(),
            label="Benchmark",
            color="#95a5a6",
            linewidth=1.0,
            linestyle="--",
        )

    init_val = equity.iloc[0]
    total_return = (
        (equity.iloc[-1] / init_val) - 1 if len(equity) > 1 and init_val != 0 else 0.0
    )
    running_max = equity.expanding().max()
    safe_max = running_max.replace(0, pd.NA)
    drawdown = (equity - running_max) / safe_max
    drawdown = drawdown.fillna(0)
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
    axes[0].plot(
        rolling_sharpe.index, rolling_sharpe.values, color="#3498db", linewidth=0.8
    )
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

    ax.hist(
        values,
        bins=50,
        density=True,
        alpha=0.6,
        color="#3498db",
        edgecolor="white",
        linewidth=0.5,
    )

    mu, sigma = values.mean(), values.std()
    x = np.linspace(values.min(), values.max(), 200)
    ax.plot(
        x,
        stats.norm.pdf(x, mu, sigma),
        color="#e74c3c",
        linewidth=2,
        label="Fitted Normal",
    )

    ax.axvline(
        mu, color="#e74c3c", linestyle="--", linewidth=1.2, label=f"Mean: {mu:.4f}"
    )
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


def plot_equity_curves_multi(
    equity_dict: dict[str, np.ndarray | list[float] | pd.Series],
    dates_dict: dict[str, pd.DatetimeIndex | list[str]],
    title: str = "Strategy Comparison",
    figsize: tuple = (12, 6),
) -> plt.Figure:
    """Multiple equity curves on a single chart (normalised to 1)."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(equity_dict)))

    for (label, equity), color in zip(equity_dict.items(), colors, strict=False):
        equity_arr = np.asarray(equity, dtype=float)
        normalised = equity_arr / equity_arr[0]
        dates = dates_dict.get(label, [])
        ax.plot(dates, normalised, label=label, color=color, linewidth=1.5)

    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (Normalised)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cumulative_returns_comparison(
    equity_dict: dict[str, np.ndarray | list[float] | pd.Series],
    dates_dict: dict[str, pd.DatetimeIndex | list[str]],
    title: str = "Cumulative Return Comparison",
    figsize: tuple = (12, 6),
) -> plt.Figure:
    """Cumulative return in percent for multiple strategies."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(equity_dict)))

    for (label, equity), color in zip(equity_dict.items(), colors, strict=False):
        equity_arr = np.asarray(equity, dtype=float)
        cumret = (equity_arr / equity_arr[0] - 1) * 100
        dates = dates_dict.get(label, [])
        ax.plot(dates, cumret, label=label, color=color, linewidth=1.5)

    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (%)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_holdings_count(
    holdings_dict: dict[str, list[int] | np.ndarray],
    dates_dict: dict[str, pd.DatetimeIndex | list[str]],
    title: str = "Daily Holdings Count",
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """Number of holdings over time for each strategy."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(holdings_dict)))

    for (label, holdings), color in zip(holdings_dict.items(), colors, strict=False):
        dates = dates_dict.get(label, [])
        if len(holdings) > 0:
            ax.plot(dates, holdings, label=label, color=color, linewidth=1.2, alpha=0.7)

    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("# Stocks Held", fontsize=12)
    ax.legend(loc="upper left", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_monthly_distribution(
    daily_rets_dict: dict[str, pd.Series],
    title: str = "Monthly Return Distribution",
    figsize: tuple = (10, 6),
) -> plt.Figure:
    """Histogram of monthly returns for multiple strategies."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(daily_rets_dict)))

    for (label, daily_rets), color in zip(daily_rets_dict.items(), colors, strict=False):
        monthly = daily_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100
        ax.hist(
            monthly.values,
            bins=8,
            alpha=0.4,
            label=label,
            color=color,
            edgecolor="black",
        )

    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Monthly Return (%)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def plot_metrics_comparison_bar(
    metrics: dict[str, dict],
    title: str = "Metrics Comparison",
    figsize: tuple = (16, 10),
) -> plt.Figure:
    """Bar chart grid comparing key metrics across strategies."""
    metric_names = [
        ("annual_return", "Annual Return", lambda x: f"{x:.1%}"),
        ("sharpe", "Sharpe Ratio", lambda x: f"{x:.2f}"),
        ("max_drawdown", "Max Drawdown", lambda x: f"{x:.1%}"),
        ("win_rate", "Win Rate", lambda x: f"{x:.1%}"),
        ("volatility", "Volatility", lambda x: f"{x:.1%}"),
        ("calmar", "Calmar Ratio", lambda x: f"{x:.2f}"),
    ]

    n_metrics = len(metric_names)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols
    labels = list(metrics.keys())
    n_strategies = len(labels)
    fig_width = max(figsize[0], n_strategies * 4 + 4)
    fig_height = max(figsize[1], n_rows * 5 + 2)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
    axes = axes.flatten()

    colors = plt.cm.tab10(np.linspace(0, 1, n_strategies))

    tick_font = 12 if n_strategies <= 12 else 10
    label_font = 11 if n_strategies <= 12 else 9
    for idx, (key, name, fmt) in enumerate(metric_names):
        ax = axes[idx]
        values = [metrics[label].get(key, 0) for label in labels]
        bars = ax.bar(
            range(n_strategies),
            values,
            color=colors[:n_strategies],
            alpha=0.7,
            edgecolor="black",
        )
        ax.set_title(name, fontsize=18)
        ax.set_xticks(range(n_strategies))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=tick_font)
        ax.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, values, strict=False):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                fmt(val),
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=label_font,
            )

    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(title, fontsize=20, y=1.02, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_drawdown_curve(
    equity: np.ndarray | list[float] | pd.Series,
    dates: pd.DatetimeIndex | list[str],
    label: str = "Strategy",
    title: str | None = None,
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """Drawdown curve for a single strategy."""
    equity_arr = np.asarray(equity, dtype=float)
    cummax = np.maximum.accumulate(equity_arr)
    dd = (equity_arr / cummax - 1) * 100

    fig, ax = plt.subplots(figsize=figsize)
    ax.fill_between(dates, dd, 0, color="red", alpha=0.3)
    ax.plot(dates, dd, color="red", linewidth=1)
    ax.set_title(title or f"Drawdown - {label}", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_monthly_returns_bar(
    daily_rets: pd.Series,
    label: str = "Strategy",
    title: str | None = None,
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """Bar chart of monthly returns for a single strategy."""
    monthly = daily_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["green" if v >= 0 else "red" for v in monthly.values]
    ax.bar(range(len(monthly)), monthly.values, color=colors, alpha=0.7)

    ax.set_title(title or f"Monthly Return - {label} (%)", fontsize=14)
    ax.set_xlabel("Month")
    ax.set_ylabel("Return (%)")
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(
        [d.strftime("%Y-%m") for d in monthly.index],
        rotation=45,
        ha="right",
    )
    ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig
