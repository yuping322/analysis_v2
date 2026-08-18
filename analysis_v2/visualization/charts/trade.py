"""Trade-level analysis charts — PnL distribution, duration vs PnL, exit reasons, returns distribution.

All functions support both plotly (default) and matplotlib backends.
"""
# ruff: noqa: F403, F405

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.visualization.theme import *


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
        fontsize=14,
        color="#555555",
    )
    ax.set_title("No Data")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 1.  Trade PnL Distribution  (per-trade bar chart)
# ---------------------------------------------------------------------------


def plot_trade_pnl_distribution(
    pnls: list[float],
    engine: str = "plotly",
    title: str = "Trade PnL Distribution",
    figsize: tuple = (12, 5),
):
    """Bar chart of individual trade PnLs, color-coded green/red."""
    if not pnls:
        return _empty_figure(engine, "No trades")
    if engine == "plotly":
        return _plot_trade_pnl_distribution_plotly(pnls, title)
    return _plot_trade_pnl_distribution_mpl(pnls, title, figsize)


def _plot_trade_pnl_distribution_plotly(pnls, title):
    import plotly.graph_objects as go

    pnl_pct = [p * 100 for p in pnls]
    colors = ["#10b981" if p > 0 else "#ef4444" for p in pnl_pct]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=list(range(len(pnl_pct))),
            y=pnl_pct,
            marker_color=colors,
            text=[f"{p:.2f}%" for p in pnl_pct],
            textposition="outside",
            hovertemplate="Trade %{x}<br>PnL: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        title=title,
        xaxis_title="Trade #",
        yaxis_title="PnL (%)",
        height=400,
        template=TEMPLATE,
    )
    return fig


def _plot_trade_pnl_distribution_mpl(pnls, title, figsize):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pnl_pct = [p * 100 for p in pnls]
    colors = ["#10b981" if p > 0 else "#ef4444" for p in pnl_pct]

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(range(len(pnl_pct)), pnl_pct, color=colors, width=0.7)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Trade #")
    ax.set_ylabel("PnL (%)")
    ax.set_title(title, fontsize=13, fontweight="600")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2.  Duration vs PnL  (scatter + trend line)
# ---------------------------------------------------------------------------


def plot_duration_vs_pnl(
    durations: list[float],
    pnls: list[float],
    labels: list[str] | None = None,
    engine: str = "plotly",
    title: str = "Duration vs PnL",
    figsize: tuple = (10, 6),
):
    """Scatter plot of trade holding duration vs PnL with trend line."""
    if not durations or not pnls or len(durations) != len(pnls):
        return _empty_figure(engine, "No trade data")
    if engine == "plotly":
        return _plot_duration_vs_pnl_plotly(durations, pnls, labels, title)
    return _plot_duration_vs_pnl_mpl(durations, pnls, labels, title, figsize)


def _plot_duration_vs_pnl_plotly(durations, pnls, labels, title):
    import plotly.graph_objects as go

    pnl_pct = [p * 100 for p in pnls]
    colors = ["#10b981" if p > 0 else "#ef4444" for p in pnl_pct]
    text = labels or [
        f"PnL: {p:.2f}%<br>Days: {d:.0f}" for d, p in zip(durations, pnl_pct, strict=False)
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=durations,
            y=pnl_pct,
            mode="markers",
            marker={"size": 10, "color": colors, "opacity": 0.7},
            text=text,
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

    if len(durations) > 1:
        z = np.polyfit(durations, pnl_pct, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(durations), max(durations), 100)
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=p(x_line),
                mode="lines",
                name="Trend",
                line={"color": "#3b82f6", "dash": "dot"},
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Duration (Days)",
        yaxis_title="PnL (%)",
        height=400,
        template=TEMPLATE,
    )
    return fig


def _plot_duration_vs_pnl_mpl(durations, pnls, labels, title, figsize):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pnl_pct = [p * 100 for p in pnls]
    colors = ["#10b981" if p > 0 else "#ef4444" for p in pnl_pct]

    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(durations, pnl_pct, c=colors, s=60, alpha=0.7, edgecolors="none")
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)

    if len(durations) > 1:
        z = np.polyfit(durations, pnl_pct, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(durations), max(durations), 100)
        ax.plot(x_line, p(x_line), "b--", alpha=0.6, label="Trend")
        ax.legend(fontsize=9)

    ax.set_xlabel("Duration (Days)")
    ax.set_ylabel("PnL (%)")
    ax.set_title(title, fontsize=13, fontweight="600")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3.  Exit Reason Pie
# ---------------------------------------------------------------------------


def plot_exit_reason_pie(
    exit_reasons: dict[str, int] | list[str],
    engine: str = "plotly",
    title: str = "Exit Reason Distribution",
    figsize: tuple = (8, 8),
):
    """Donut pie chart of trade exit reasons."""
    if isinstance(exit_reasons, list):
        counts: dict[str, int] = {}
        for r in exit_reasons:
            counts[r] = counts.get(r, 0) + 1
        exit_reasons = counts
    if not exit_reasons:
        return _empty_figure(engine, "No exit reasons")

    if engine == "plotly":
        return _plot_exit_reason_pie_plotly(exit_reasons, title)
    return _plot_exit_reason_pie_mpl(exit_reasons, title, figsize)


def _plot_exit_reason_pie_plotly(exit_reasons, title):
    import plotly.graph_objects as go

    labels = list(exit_reasons.keys())
    values = list(exit_reasons.values())

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.4,
                textinfo="label+percent",
                marker={
                    "colors": ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]
                },
            )
        ]
    )
    fig.update_layout(
        title=title,
        height=400,
        template=TEMPLATE,
    )
    return fig


def _plot_exit_reason_pie_mpl(exit_reasons, title, figsize):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(exit_reasons.keys())
    values = list(exit_reasons.values())
    colors = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]

    fig, ax = plt.subplots(figsize=figsize)
    _wedges, _texts, _autotexts = ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        colors=colors[: len(labels)],
        startangle=90,
        wedgeprops={"width": 0.4, "edgecolor": "white"},
    )
    ax.set_title(title, fontsize=13, fontweight="600")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4.  Returns Distribution  (histogram + stats)
# ---------------------------------------------------------------------------


def plot_returns_distribution(
    returns: list[float] | pd.Series,
    engine: str = "plotly",
    title: str = "Returns Distribution",
    figsize: tuple = (10, 6),
):
    """Histogram of returns with mean/std overlay."""
    if returns is None or (
        isinstance(returns, (list, pd.Series)) and len(returns) == 0
    ):
        return _empty_figure(engine, "No return data")

    if isinstance(returns, pd.Series):
        returns = returns.dropna().values.tolist()
    returns = [float(r) for r in returns if np.isfinite(r)]

    if len(returns) == 0:
        return _empty_figure(engine, "No valid return data")

    if engine == "plotly":
        return _plot_returns_distribution_plotly(returns, title)
    return _plot_returns_distribution_mpl(returns, title, figsize)


def _plot_returns_distribution_plotly(returns, title):
    import plotly.graph_objects as go

    returns_pct = [r * 100 for r in returns]
    mean_ret = np.mean(returns_pct)
    std_ret = np.std(returns_pct)

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=returns_pct,
            nbinsx=50,
            marker_color="#3b82f6",
            opacity=0.75,
            name="Returns",
        )
    )
    fig.add_vline(
        x=mean_ret,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Mean: {mean_ret:.2f}%",
    )
    fig.add_vline(x=mean_ret - std_ret, line_dash="dot", line_color="orange")
    fig.add_vline(x=mean_ret + std_ret, line_dash="dot", line_color="orange")

    fig.update_layout(
        title=title,
        xaxis_title="Return (%)",
        yaxis_title="Frequency",
        height=400,
        bargap=0.1,
        template=TEMPLATE,
    )
    return fig


def _plot_returns_distribution_mpl(returns, title, figsize):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    returns_pct = [r * 100 for r in returns]
    mean_ret = np.mean(returns_pct)
    std_ret = np.std(returns_pct)

    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(returns_pct, bins=50, color="#3b82f6", alpha=0.75, edgecolor="white")
    ax.axvline(
        mean_ret,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean: {mean_ret:.2f}%",
    )
    ax.axvline(mean_ret - std_ret, color="orange", linestyle=":", linewidth=1)
    ax.axvline(mean_ret + std_ret, color="orange", linestyle=":", linewidth=1)
    ax.legend(fontsize=9)
    ax.set_xlabel("Return (%)")
    ax.set_ylabel("Frequency")
    ax.set_title(title, fontsize=13, fontweight="600")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig
