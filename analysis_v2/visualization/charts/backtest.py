"""Backtest and performance visualization charts.

Provides both matplotlib and plotly backends for all chart functions.
"""
# ruff: noqa: F403, F405

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.visualization.theme import *

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _empty_figure(engine="plotly", message="No data available"):
    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": FONT_SUBTITLE_SIZE, "color": COLOR_NEUTRAL},
        )
        fig.update_layout(template=TEMPLATE)
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=12,
    )
    ax.set_title("No Data")
    return fig


def _apply_layout(fig, title="", width=None, height=None):
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
        },
        font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
        margin=MARGIN,
        template=TEMPLATE,
        width=width,
        height=height,
        legend={"font": {"size": FONT_LEGEND_SIZE}},
        hovermode="x unified",
    )
    fig.update_xaxes(
        title_font={"size": FONT_AXIS_TITLE_SIZE},
        tickfont={"size": FONT_TICK_SIZE},
    )
    fig.update_yaxes(
        title_font={"size": FONT_AXIS_TITLE_SIZE},
        tickfont={"size": FONT_TICK_SIZE},
    )
    return fig


# ---------------------------------------------------------------------------
# 1.  2x2 backtest report  (signature QuantGPT pattern)
# ---------------------------------------------------------------------------


def plot_backtest_report(result: dict, engine="plotly"):
    if result is None or not all(
        k in result for k in ("_ls_dates", "_ls_cum", "ls_quintile", "ic")
    ):
        return _empty_figure(engine, "Incomplete backtest result data")

    if engine == "plotly":
        return _plot_backtest_report_plotly(result)
    return _plot_backtest_report_mpl(result)


def _plot_backtest_report_mpl(result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    dates = pd.to_datetime(result["_ls_dates"])
    ls_cum = np.array(result["_ls_cum"])
    ls_peak = np.maximum.accumulate(ls_cum)

    # [0,0]  LS cumulative + underwater fill
    ax = axes[0, 0]
    ax.plot(dates, ls_cum, lw=2, color="#1f77b4")
    ax.fill_between(
        dates,
        ls_cum,
        ls_peak,
        where=(ls_cum < ls_peak),
        color="red",
        alpha=0.12,
    )
    ax.axhline(1, color="gray", ls="--", alpha=0.5)
    ls = result["ls_quintile"]
    ax.set_title(
        f"LS Quintile  Sharpe={ls['sharpe']}  Ann={ls['annual_return_pct']:+.1f}%"
    )
    ax.grid(True, alpha=0.3)

    # [1,0]  LS drawdown
    ls_dd = (ls_cum - ls_peak) / ls_peak
    ax2 = axes[1, 0]
    ax2.fill_between(dates, ls_dd * 100, 0, color="red", alpha=0.25)
    ax2.set_title(f"LS Drawdown  Max={ls['max_drawdown_pct']:.1f}%")
    ax2.grid(True, alpha=0.3)

    # [0,1]  Factor IC horizontal bar
    ic = result["ic"]
    rows = sorted(ic["factors"], key=lambda x: x["ic"])
    ax3 = axes[0, 1]
    colors = ["#2ca02c" if x["ic"] > 0 else "#d62728" for x in rows]
    ax3.barh(range(len(rows)), [x["ic"] for x in rows], color=colors)
    ax3.set_yticks(range(len(rows)))
    ax3.set_yticklabels([x["factor"] for x in rows], fontsize=9)
    ax3.axvline(0, color="gray", alpha=0.5)
    ax3.set_title(f"Factor IC  Avg={ic['avg_ic']:.4f}  Avg|IC|={ic['avg_abs_ic']:.4f}")

    # [1,1]  IC correlation text
    ax4 = axes[1, 1]
    ax4.text(
        0.5,
        0.5,
        f"Avg IC Corr: {ic['avg_corr']}",
        ha="center",
        va="center",
        fontsize=14,
    )
    ax4.set_title("IC Correlation")

    fig.tight_layout()
    return fig


def _plot_backtest_report_plotly(result):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "LS Quintile Cumulative",
            "Factor IC",
            "LS Drawdown",
            "IC Correlation",
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.15,
    )

    dates = pd.to_datetime(result["_ls_dates"])
    ls_cum = np.array(result["_ls_cum"])
    ls_peak = np.maximum.accumulate(ls_cum)
    ls = result["ls_quintile"]
    ic = result["ic"]

    # [0,0]  LS cumulative
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=ls_cum,
            mode="lines",
            name="LS Cumulative",
            line={"color": "#1f77b4", "width": 2},
        ),
        row=1,
        col=1,
    )
    underwater = np.where(ls_cum < ls_peak, ls_cum, np.nan)
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=underwater,
            mode="lines",
            name="Underwater",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(255,0,0,0.12)",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=1, line={"color": "gray", "dash": "dash", "width": 1}, row=1, col=1)
    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_yaxes(title_text="Cum Return", row=1, col=1)

    # [1,0]  LS drawdown
    ls_dd = (ls_cum - ls_peak) / ls_peak
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=ls_dd * 100,
            mode="lines",
            name="Drawdown",
            line={"color": "red", "width": 1},
            fill="tozeroy",
            fillcolor="rgba(255,0,0,0.15)",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)

    # [0,1]  Factor IC horizontal bar
    rows = sorted(ic["factors"], key=lambda x: x["ic"])
    bar_colors = ["#2ca02c" if x["ic"] > 0 else "#d62728" for x in rows]
    fig.add_trace(
        go.Bar(
            x=[x["ic"] for x in rows],
            y=[x["factor"] for x in rows],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{x['ic']:.4f}" for x in rows],
            textposition="outside",
            name="Factor IC",
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=0, line={"color": "gray", "width": 1}, row=1, col=2)
    fig.update_xaxes(title_text="IC", row=1, col=2)
    fig.update_yaxes(title_text="", row=1, col=2)

    # [1,1]  IC correlation text
    fig.add_annotation(
        x=0.5,
        y=0.5,
        xref="x4 domain",
        yref="y4 domain",
        text=f"<b>Avg IC Corr: {ic['avg_corr']}</b>",
        showarrow=False,
        font={"size": 16, "color": COLOR_NEUTRAL},
        row=2,
        col=2,
    )

    title_suffix = (
        f"Sharpe={ls['sharpe']}  Ann={ls['annual_return_pct']:+.1f}%  "
        f"Avg IC={ic['avg_ic']:.4f}"
    )
    _apply_layout(fig, title=f"Backtest Report<br><sup>{title_suffix}</sup>")
    return fig


# ---------------------------------------------------------------------------
# 2.  Equity curve with drawdown sub-panel
# ---------------------------------------------------------------------------


def plot_equity_curve(equity, benchmark=None, engine="plotly"):
    if equity is None or (
        isinstance(equity, (pd.Series, pd.DataFrame)) and equity.empty
    ):
        return _empty_figure(engine, "No equity data")

    if engine == "plotly":
        return _plot_equity_curve_plotly(equity, benchmark)
    return _plot_equity_curve_mpl(equity, benchmark)


def _plot_equity_curve_mpl(equity, benchmark=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 6), gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.plot(
        equity.index,
        equity.values,
        label="Strategy",
        color="#2ecc71",
        linewidth=1.2,
    )
    if benchmark is not None and not benchmark.empty:
        common = equity.index.intersection(benchmark.index)
        ax1.plot(
            common,
            benchmark.loc[common].values,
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
        f"Equity Curve\nTotal Return: {total_return:.2%} | Max Drawdown: {max_dd:.2%}",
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


def _plot_equity_curve_plotly(equity, benchmark=None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    running_max = equity.expanding().max()
    safe_max = running_max.replace(0, pd.NA)
    dd = (equity - running_max) / safe_max
    dd = dd.fillna(0)
    total_ret = equity.iloc[-1] / equity.iloc[0] - 1 if equity.iloc[0] != 0 else 0.0
    max_dd = dd.min()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.7, 0.3],
        subplot_titles=("Equity Curve", "Drawdown"),
    )

    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity.values,
            mode="lines",
            name="Strategy",
            line={"color": COLOR_PROFIT, "width": 2},
            fill="tozeroy",
            fillcolor=BOX_FILL_COLOR,
        ),
        row=1,
        col=1,
    )

    if benchmark is not None and not benchmark.empty:
        common = equity.index.intersection(benchmark.index)
        fig.add_trace(
            go.Scatter(
                x=common,
                y=benchmark.loc[common].values,
                mode="lines",
                name="Benchmark",
                line={"color": COLOR_BENCHMARK, "width": 1.5, "dash": "dash"},
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd.values,
            mode="lines",
            name="Drawdown",
            line={"color": COLOR_LOSS, "width": 1},
            fill="tozeroy",
            fillcolor="rgba(180, 40, 40, 0.3)",
        ),
        row=2,
        col=1,
    )

    _apply_layout(
        fig,
        title=f"Equity & Drawdown<br><sup>Total Return: {total_ret:.2%} | Max DD: {max_dd:.2%}</sup>",
    )
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Equity", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown", row=2, col=1, tickformat=".1%")
    return fig


# ---------------------------------------------------------------------------
# 3.  Single-panel drawdown
# ---------------------------------------------------------------------------


def plot_drawdown(equity, engine="plotly"):
    if equity is None or (
        isinstance(equity, (pd.Series, pd.DataFrame)) and equity.empty
    ):
        return _empty_figure(engine, "No equity data")

    dd = (equity / equity.expanding().max().replace(0, pd.NA) - 1).fillna(0)

    if engine == "plotly":
        max_dd = dd.min()
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=dd.index,
                y=dd.values * 100,
                mode="lines",
                name="Drawdown",
                line={"color": COLOR_LOSS, "width": 1.5},
                fill="tozeroy",
                fillcolor="rgba(180, 40, 40, 0.3)",
            )
        )
        fig.add_hline(
            y=0,
            line={"color": COLOR_NEUTRAL, "width": 1},
        )
        _apply_layout(
            fig,
            title=f"Drawdown<br><sup>Max Drawdown: {max_dd:.2%}</sup>",
        )
        fig.update_xaxes(title_text="Date")
        fig.update_yaxes(title_text="Drawdown %", tickformat=".1%")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    max_dd = dd.min()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(dd.index, dd.values * 100, 0, color="red", alpha=0.3)
    ax.plot(dd.index, dd.values * 100, color="red", linewidth=1)
    ax.axhline(0, color="gray", linestyle="-", linewidth=0.7)
    ax.set_title(f"Drawdown\nMax Drawdown: {max_dd:.2%}", fontsize=11)
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4.  Quantile return bar chart
# ---------------------------------------------------------------------------


def plot_quantile_returns(group_returns, quantile_labels=None, engine="plotly"):
    if group_returns is None or len(group_returns) == 0:
        return _empty_figure(engine, "No group return data")

    n = len(group_returns)
    if quantile_labels is None:
        quantile_labels = [f"Q{i + 1}" for i in range(n)]

    if engine == "plotly":
        import plotly.graph_objects as go

        colors = [
            "#3498db" if i == 0 else "#e74c3c" if i == n - 1 else "#95a5a6"
            for i in range(n)
        ]
        spread = group_returns[-1] - group_returns[0]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=quantile_labels,
                y=group_returns,
                marker_color=colors,
                text=[f"{v:.4f}" for v in group_returns],
                textposition="outside",
                hovertemplate="%{x}: %{y:.4f}",
            )
        )
        fig.add_hline(
            y=0,
            line={"color": COLOR_NEUTRAL, "width": 1},
        )
        _apply_layout(
            fig,
            title=f"Group Returns<br><sup>Spread (Q{n} - Q1): {spread:.4f}</sup>",
        )
        fig.update_xaxes(title_text="Group")
        fig.update_yaxes(title_text="Cumulative Return")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = [
        "#3498db" if i == 0 else "#e74c3c" if i == n - 1 else "#95a5a6"
        for i in range(n)
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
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

    ax.set_title("Group Returns", fontsize=12)
    ax.set_ylabel("Cumulative Return")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5.  Monthly return bar chart
# ---------------------------------------------------------------------------


def plot_monthly_returns(daily_rets, engine="plotly"):
    if daily_rets is None or daily_rets.empty:
        return _empty_figure(engine, "No daily return data")

    monthly = daily_rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)

    if engine == "plotly":
        import plotly.graph_objects as go

        colors = [COLOR_PROFIT_LIGHT if v >= 0 else COLOR_LOSS for v in monthly.values]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=[d.strftime("%Y-%m") for d in monthly.index],
                y=monthly.values,
                marker_color=colors,
                text=[f"{v:.2%}" for v in monthly.values],
                textposition="outside",
                hovertemplate="%{x}: %{y:.2%}",
            )
        )
        fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 1})
        _apply_layout(fig, title="Monthly Returns")
        fig.update_xaxes(title_text="Month")
        fig.update_yaxes(title_text="Return", tickformat=".1%")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 5))
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in monthly.values]
    ax.bar(range(len(monthly)), monthly.values * 100, color=colors, alpha=0.7)
    ax.set_title("Monthly Returns (%)", fontsize=12)
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(
        [d.strftime("%Y-%m") for d in monthly.index],
        rotation=45,
        ha="right",
    )
    ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax.set_ylabel("Return (%)")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6.  Rolling metrics  (4-panel: Sharpe, Vol, Max DD, Win Rate)
# ---------------------------------------------------------------------------


def plot_rolling_metrics(returns, window=60, engine="plotly"):
    if returns is None or returns.empty or len(returns) < window:
        return _empty_figure(engine, f"Insufficient data (need {window} periods)")

    rolling_sharpe = returns.rolling(window).apply(
        lambda x: x.mean() / x.std() if x.std() != 0 else 0.0
    )
    rolling_vol = returns.rolling(window).std()
    rolling_max = returns.expanding().max()
    rolling_dd = (returns - rolling_max) / rolling_max
    rolling_max_dd = rolling_dd.rolling(window).min()
    rolling_win = returns.rolling(window).apply(lambda x: (x > 0).mean())

    if engine == "plotly":
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=(
                f"Rolling Sharpe ({window}d)",
                f"Rolling Volatility ({window}d)",
                f"Rolling Max DD ({window}d)",
                f"Rolling Win Rate ({window}d)",
            ),
        )

        fig.add_trace(
            go.Scatter(
                x=rolling_sharpe.index,
                y=rolling_sharpe.values,
                mode="lines",
                name="Sharpe",
                line={"color": COLOR_PROFIT, "width": 1.5},
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 0.5}, row=1, col=1)

        fig.add_trace(
            go.Scatter(
                x=rolling_vol.index,
                y=rolling_vol.values,
                mode="lines",
                name="Volatility",
                line={"color": COLOR_MEAN_LINE, "width": 1.5},
                showlegend=False,
            ),
            row=2,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=rolling_max_dd.index,
                y=rolling_max_dd.values,
                mode="lines",
                name="Max DD",
                line={"color": COLOR_LOSS, "width": 1},
                fill="tozeroy",
                fillcolor="rgba(180, 40, 40, 0.2)",
                showlegend=False,
            ),
            row=3,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=rolling_win.index,
                y=rolling_win.values,
                mode="lines",
                name="Win Rate",
                line={"color": COLOR_BENCHMARK, "width": 1.5},
                showlegend=False,
            ),
            row=4,
            col=1,
        )
        fig.add_hline(
            y=0.5,
            line={"color": COLOR_NEUTRAL, "width": 0.5, "dash": "dash"},
            row=4,
            col=1,
        )

        _apply_layout(fig, title="Rolling Performance Metrics")
        fig.update_xaxes(title_text="Date", row=4, col=1)
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(
        rolling_sharpe.index,
        rolling_sharpe.values,
        color="#3498db",
        linewidth=0.8,
    )
    axes[0].axhline(y=0, color="gray", linestyle="-", linewidth=0.5)
    axes[0].set_ylabel(f"Rolling Sharpe ({window}d)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        rolling_vol.index,
        rolling_vol.values,
        color="#e67e22",
        linewidth=0.8,
    )
    axes[1].set_ylabel(f"Rolling Volatility ({window}d)")
    axes[1].grid(True, alpha=0.3)

    axes[2].fill_between(
        rolling_max_dd.index,
        rolling_max_dd.values,
        0,
        color="#e74c3c",
        alpha=0.4,
    )
    axes[2].set_ylabel(f"Rolling Max DD ({window}d)")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(
        rolling_win.index,
        rolling_win.values,
        color="#2ecc71",
        linewidth=0.8,
    )
    axes[3].axhline(y=0.5, color="gray", linestyle="--", linewidth=0.5)
    axes[3].set_ylabel(f"Rolling Win Rate ({window}d)")
    axes[3].set_xlabel("Date")
    axes[3].grid(True, alpha=0.3)

    fig.suptitle("Rolling Performance Metrics", fontsize=12, y=1.01)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7.  Daily returns line chart
# ---------------------------------------------------------------------------


def plot_daily_returns(daily_returns, engine="plotly"):
    if daily_returns is None or daily_returns.empty:
        return _empty_figure(engine, "No daily return data")

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=daily_returns.index,
                y=daily_returns.values,
                mode="lines",
                name="Daily Return",
                line={"color": COLOR_PROFIT, "width": 1},
            )
        )
        fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 1})
        _apply_layout(fig, title="Daily Returns")
        fig.update_xaxes(title_text="Date")
        fig.update_yaxes(title_text="Daily Return", tickformat=".2%")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        daily_returns.index,
        daily_returns.values,
        color="steelblue",
        linewidth=0.8,
    )
    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.7)
    ax.set_title("Daily Returns", fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Return")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 8.  Monthly returns heatmap  (year x month)
# ---------------------------------------------------------------------------


def plot_monthly_returns_heatmap(monthly_returns, engine="plotly"):
    if monthly_returns is None or monthly_returns.empty:
        return _empty_figure(engine, "No monthly return data")

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure(
            data=go.Heatmap(
                z=monthly_returns.values,
                x=monthly_returns.columns.astype(str),
                y=monthly_returns.index.astype(str),
                colorscale=HEATMAP_COLORSCALE,
                zmid=0,
                text=np.round(monthly_returns.values, 4),
                texttemplate="%{text}",
                textfont={"size": FONT_TICK_SIZE},
                hovertemplate="Year=%{y}<br>Month=%{x}<br>Return=%{z:.2%}",
            )
        )
        _apply_layout(fig, title="Monthly Returns Heatmap")
        fig.update_xaxes(title_text="Month")
        fig.update_yaxes(title_text="Year")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    years = monthly_returns.index.astype(str)
    months = [f"{m:02d}" for m in monthly_returns.columns]
    data = monthly_returns.values

    max_abs = max(abs(data.min()), abs(data.max()), 1e-8)

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=-max_abs, vmax=max_abs)

    ax.set_xticks(range(len(months)))
    ax.set_xticklabels(months, fontsize=9)
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels(years, fontsize=9)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            text_color = "white" if abs(val) > max_abs * 0.6 else "black"
            ax.text(
                j,
                i,
                f"{val:.2%}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )

    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Monthly Returns Heatmap", fontsize=12)
    ax.set_xlabel("Month")
    ax.set_ylabel("Year")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 9.  Rolling Returns  (cumulative + 1m/3m/6m)
# ---------------------------------------------------------------------------


def plot_rolling_returns(
    equity: pd.Series,
    engine: str = "plotly",
    title: str = "Rolling Returns Analysis",
    figsize: tuple = (12, 8),
):
    """2-panel chart: cumulative return + 1m/3m/6m rolling returns."""
    if equity is None or len(equity) < 2:
        return _empty_figure(engine, "Insufficient equity data")

    if engine == "plotly":
        return _plot_rolling_returns_plotly(equity, title)
    return _plot_rolling_returns_mpl(equity, title, figsize)


def _plot_rolling_returns_plotly(equity, title):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    pct = equity / equity.iloc[0] - 1
    ret_1m = equity.pct_change(21).fillna(0)
    ret_3m = equity.pct_change(63).fillna(0)
    ret_6m = equity.pct_change(126).fillna(0)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Cumulative Return (%)", "Rolling Returns (%)"),
    )

    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=pct * 100,
            mode="lines",
            name="Cumulative Return",
            line={"color": "#3b82f6", "width": 2},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=ret_1m * 100,
            mode="lines",
            name="1-Month",
            line={"color": "#10b981", "width": 1},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=ret_3m * 100,
            mode="lines",
            name="3-Month",
            line={"color": "#f59e0b", "width": 1},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=ret_6m * 100,
            mode="lines",
            name="6-Month",
            line={"color": "#ef4444", "width": 1},
        ),
        row=2,
        col=1,
    )

    fig.add_hline(y=0, row=2, col=1, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(title=title, height=600, template=TEMPLATE, showlegend=True)
    return fig


def _plot_rolling_returns_mpl(equity, title, figsize):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pct = equity / equity.iloc[0] - 1
    ret_1m = equity.pct_change(21).fillna(0)
    ret_3m = equity.pct_change(63).fillna(0)
    ret_6m = equity.pct_change(126).fillna(0)

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    ax1, ax2 = axes

    ax1.plot(equity.index, pct * 100, color="#3b82f6", linewidth=2)
    ax1.set_ylabel("Cumulative Return (%)")
    ax1.set_title(title, fontsize=13, fontweight="600")
    ax1.grid(True, alpha=0.3)

    ax2.plot(equity.index, ret_1m * 100, color="#10b981", linewidth=1, label="1-Month")
    ax2.plot(equity.index, ret_3m * 100, color="#f59e0b", linewidth=1, label="3-Month")
    ax2.plot(equity.index, ret_6m * 100, color="#ef4444", linewidth=1, label="6-Month")
    ax2.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax2.set_ylabel("Rolling Returns (%)")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
