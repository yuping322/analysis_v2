"""Comparison charts — correlation, radar, metrics, industry, holdings, distributions.

All functions support both plotly (default) and matplotlib backends.
"""
# ruff: noqa: F403, F405

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis_v2.visualization.theme import *

_FONT_TICK_SIZE = 14
_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def _empty_figure(engine="plotly", message="No data available"):
    if engine == "plotly":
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


def _plotly_colors(n):
    return [_PALETTE[i % len(_PALETTE)] for i in range(n)]


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    engine: str = "plotly",
) -> go.Figure | object:
    """Heatmap of factor/strategy correlations.

    Parameters
    ----------
    corr_matrix : pd.DataFrame
        Square correlation matrix with index/columns as factor/strategy names.
    engine : str
        ``"plotly"`` (default) or ``"matplotlib"``.

    Returns
    -------
    Figure
    """
    if corr_matrix is None or corr_matrix.empty:
        return _empty_figure(engine, "No correlation data")

    n = corr_matrix.shape[0]

    if engine == "plotly":
        fig = go.Figure(
            data=go.Heatmap(
                z=corr_matrix.values,
                x=list(corr_matrix.columns),
                y=list(corr_matrix.index),
                colorscale="RdBu_r",
                zmin=-1,
                zmax=1,
                text=np.round(corr_matrix.values, 2),
                texttemplate="%{text}",
                textfont={"size": _FONT_TICK_SIZE, "color": "black"},
                hovertemplate="%{x} vs %{y}<br>r=%{z:.2f}",
            )
        )
        fig.update_layout(
            title={
                "text": "Correlation Matrix",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY},
            margin=MARGIN,
            template=TEMPLATE,
            xaxis={"tickangle": 45},
            yaxis={"tickangle": 0},
        )
        fig.update_xaxes(title_text="")
        fig.update_yaxes(title_text="")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 8))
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
    ax.set_title("Factor Correlation Matrix", fontsize=12)
    fig.tight_layout()
    return fig


def plot_factor_radar(
    scores: dict[str, float],
    engine: str = "plotly",
) -> go.Figure | object:
    """Single factor quality radar chart.

    Dimensions: IC_mean, IC_IR, IC_positive_ratio, Sharpe, Calmar, Stability.
    Values are clamped to [0, 100].

    Parameters
    ----------
    scores : dict[str, float]
        Mapping from dimension name to score (0-100 scale).
    engine : str
        ``"plotly"`` (default) or ``"matplotlib"``.

    Returns
    -------
    Figure
    """
    if not scores:
        return _empty_figure(engine, "No factor scores")

    dimensions = [
        "IC_mean",
        "IC_IR",
        "IC_positive_ratio",
        "Sharpe",
        "Calmar",
        "Stability",
    ]
    raw = [scores.get(d, 0.0) for d in dimensions]
    values = [min(max(v, 0), 100) for v in raw]

    n = len(dimensions)
    values_closed = values + values[:1]

    if engine == "plotly":
        angles = dimensions + dimensions[:1]
        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=values_closed,
                theta=angles,
                fill="toself",
                name="Factor",
                line={"color": COLOR_PROFIT, "width": 2},
                fillcolor="rgba(0, 80, 40, 0.2)",
            )
        )
        fig.update_layout(
            title={
                "text": "Factor Quality Radar",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
            polar={
                "radialaxis": {
                    "range": [0, 100],
                    "tickvals": [0, 20, 40, 60, 80, 100],
                    "tickfont": {"size": _FONT_TICK_SIZE},
                },
                "angularaxis": {"tickfont": {"size": _FONT_TICK_SIZE}},
            },
        )
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    ax.fill(angles_closed, values_closed, alpha=0.25, color="#3498db")
    ax.plot(angles_closed, values_closed, color="#3498db", linewidth=2)
    ax.set_xticks(angles)
    ax.set_xticklabels(dimensions, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)], fontsize=8)
    ax.set_title("Factor Quality Radar", fontsize=12, pad=20)
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_factor_radar_multi(
    factors_dict: dict[str, dict[str, float]],
    engine: str = "plotly",
) -> go.Figure | object:
    """Multi-factor radar comparing several factors across 6 quality dimensions.

    Dimensions (Chinese labels)::

        IC均值, IC IR, 单调性, 头组夏普, 回撤控制, 低换手

    Metrics are min-max normalised to [0, 1]. Drawdown and turnover are
    inverted (lower is better → higher radar score). Limited to top 5 factors.

    Parameters
    ----------
    factors_dict : dict[str, dict[str, float]]
        Nested dict: factor name → {metric_key: value}.
    engine : str
        ``"plotly"`` (default) or ``"matplotlib"``.

    Returns
    -------
    Figure
    """
    if not factors_dict:
        return _empty_figure(engine, "No factor data for radar")

    metric_keys = ["IC 均值", "IC IR", "单调性", "头组夏普", "最大回撤", "换手率"]
    metric_labels = ["IC均值", "IC IR", "单调性", "头组夏普", "回撤控制", "低换手"]
    n_metrics = len(metric_keys)

    raw_data: dict[str, list[float]] = {}
    for name, m in list(factors_dict.items())[:5]:
        vals = []
        for k in metric_keys:
            v = m.get(k, 0)
            vals.append(float(v) if isinstance(v, (int, float)) else 0.0)
        raw_data[name] = vals

    if not raw_data:
        return _empty_figure(engine, "No valid factor metrics for radar")

    all_vals = list(raw_data.values())
    mins = []
    maxs = []
    for i in range(n_metrics):
        col = [v[i] for v in all_vals if np.isfinite(v[i])]
        mins.append(min(col) if col else 0.0)
        maxs.append(max(col) if col else 0.0)

    def normalize(vals):
        normed = []
        for i, v in enumerate(vals):
            if maxs[i] == mins[i]:
                normed.append(0.5)
            else:
                n = (v - mins[i]) / (maxs[i] - mins[i])
                if i in (4, 5):
                    n = 1 - n
                normed.append(max(0.0, min(1.0, n)))
        return normed

    colors = _plotly_colors(len(raw_data))
    angles_closed = metric_labels + metric_labels[:1]

    if engine == "plotly":
        fig = go.Figure()
        for idx, (name, vals) in enumerate(raw_data.items()):
            normed = normalize(vals)
            normed_closed = normed + normed[:1]
            fig.add_trace(
                go.Scatterpolar(
                    r=normed_closed,
                    theta=angles_closed,
                    fill="toself",
                    name=name,
                    line={"color": colors[idx], "width": 2},
                    opacity=0.7,
                )
            )
        fig.update_layout(
            title={
                "text": "Top Factors Multi-Dimension Comparison",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
            legend={"x": 1.05, "y": 1, "font": {"size": FONT_LEGEND_SIZE}},
            polar={
                "radialaxis": {
                    "range": [0, 1],
                    "tickvals": [0.25, 0.5, 0.75, 1.0],
                    "tickfont": {"size": _FONT_TICK_SIZE},
                },
                "angularaxis": {"tickfont": {"size": _FONT_TICK_SIZE}},
            },
        )
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    n_radar = len(raw_data)
    cmap = cm.get_cmap("tab10", n_radar)

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles_closed_mpl = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    for idx, (name, vals) in enumerate(raw_data.items()):
        normed = normalize(vals)
        normed_closed = normed + normed[:1]
        color = cmap(idx)
        ax.plot(
            angles_closed_mpl,
            normed_closed,
            "o-",
            linewidth=1.8,
            markersize=4,
            color=color,
            label=name,
        )
        ax.fill(angles_closed_mpl, normed_closed, alpha=0.08, color=color)

    ax.set_xticks(angles)
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7)
    ax.set_title(
        "Top Factors Multi-Dimension Comparison",
        fontsize=13,
        fontweight="600",
        pad=20,
        y=1.08,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9, frameon=False)
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_metrics_comparison(
    metrics: dict[str, dict],
    engine: str = "plotly",
    figsize: tuple = (16, 10),
) -> go.Figure | object:
    """Grid of bar charts comparing key metrics across strategies.

    6 metrics displayed in a 2×3 grid: annual return, Sharpe, max drawdown,
    win rate, volatility, Calmar ratio.

    Parameters
    ----------
    metrics : dict[str, dict]
        Nested dict: strategy name → {metric_key: value}.
    engine : str
        ``"plotly"`` (default) or ``"matplotlib"``.

    Returns
    -------
    Figure
    """
    if not metrics:
        return _empty_figure(engine, "No metrics data")

    metric_defs = [
        ("annual_return", "Annual Return", lambda x: f"{x:.1%}"),
        ("sharpe", "Sharpe Ratio", lambda x: f"{x:.2f}"),
        ("max_drawdown", "Max Drawdown", lambda x: f"{x:.1%}"),
        ("win_rate", "Win Rate", lambda x: f"{x:.1%}"),
        ("volatility", "Volatility", lambda x: f"{x:.1%}"),
        ("calmar", "Calmar Ratio", lambda x: f"{x:.2f}"),
    ]

    labels = list(metrics.keys())
    n_metrics = len(metric_defs)
    colors = _plotly_colors(len(labels))

    if engine == "plotly":
        fig = make_subplots(
            rows=2,
            cols=3,
            subplot_titles=[name for _, name, _ in metric_defs],
            horizontal_spacing=0.12,
            vertical_spacing=0.15,
        )
        for idx, (key, _, fmt) in enumerate(metric_defs):
            row = idx // 3 + 1
            col = idx % 3 + 1
            values = [metrics[label].get(key, 0) for label in labels]
            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=values,
                    marker_color=colors,
                    text=[fmt(v) for v in values],
                    textposition="outside",
                    showlegend=False,
                    hovertemplate="%{x}: %{y:.4f}",
                ),
                row=row,
                col=col,
            )
        fig.update_layout(
            title={
                "text": "Metrics Comparison",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
            height=650,
        )
        fig.update_xaxes(tickangle=45, tickfont={"size": _FONT_TICK_SIZE})
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()

    mpl_colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))

    for idx, (key, name, fmt) in enumerate(metric_defs):
        ax = axes[idx]
        values = [metrics[label].get(key, 0) for label in labels]
        bars = ax.bar(
            range(len(labels)), values, color=mpl_colors, alpha=0.7, edgecolor="black"
        )
        ax.set_title(name, fontsize=12)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
        for bar, val in zip(bars, values, strict=False):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                fmt(val),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Metrics Comparison", fontsize=14, y=1.01)
    fig.tight_layout()
    return fig


def plot_industry_returns(
    industry_returns: dict[str, float],
    engine: str = "plotly",
) -> go.Figure | object:
    """Horizontal bar chart of industry returns, colour-coded by magnitude.

    Parameters
    ----------
    industry_returns : dict[str, float]
        Industry name → return.
    engine : str
        ``"plotly"`` (default) or ``"matplotlib"``.

    Returns
    -------
    Figure
    """
    if not industry_returns:
        return _empty_figure(engine, "No industry return data")

    sorted_items = sorted(industry_returns.items(), key=lambda x: x[1])
    labels = [it[0] for it in sorted_items]
    values = [it[1] for it in sorted_items]

    if engine == "plotly":
        max_abs = max(*values, -min(values), 0.01)
        bar_colors = []
        for v in values:
            if v >= 0:
                intensity = v / max_abs
                bar_colors.append(f"rgba(0, {80 + int(80 * intensity)}, 40, 0.8)")
            else:
                intensity = abs(v) / max_abs
                bar_colors.append(f"rgba({180 - int(40 * intensity)}, 40, 40, 0.8)")

        fig = go.Figure(
            data=go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.2%}" for v in values],
                textposition="outside",
                hovertemplate="%{y}: %{x:.2%}",
            )
        )
        fig.add_vline(x=0, line={"color": COLOR_NEUTRAL, "width": 1})
        fig.update_layout(
            title={
                "text": "Industry Returns",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
            xaxis={"tickformat": ".0%"},
        )
        fig.update_xaxes(title_text="Return")
        fig.update_yaxes(title_text="")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, max(6, len(labels) * 0.35)))
    max_abs = max(*values, -min(values), 0.01)
    bar_colors = []
    for v in values:
        if v >= 0:
            intensity = v / max_abs
            bar_colors.append((0, 0.3 + 0.3 * intensity, 0.15))
        else:
            intensity = abs(v) / max_abs
            bar_colors.append((0.5 + 0.3 * intensity, 0.15, 0.15))

    bars = ax.barh(
        range(len(labels)), values, color=bar_colors, edgecolor="gray", linewidth=0.5
    )
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color="gray", linestyle="-", linewidth=0.7)

    for bar, val in zip(bars, values, strict=False):
        ax.text(
            bar.get_width() + (0.001 if val >= 0 else -0.005),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2%}",
            ha="left" if val >= 0 else "right",
            va="center",
            fontsize=8,
        )

    ax.set_title("Industry Returns", fontsize=12)
    ax.set_xlabel("Return")
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def plot_holdings_count(
    holdings_dict: dict[str, list],
    dates_dict: dict[str, list],
    engine: str = "plotly",
    figsize: tuple = (12, 5),
) -> go.Figure | object:
    """Line chart of holdings count over time for each strategy.

    Parameters
    ----------
    holdings_dict : dict[str, list]
        Strategy name → list of holdings counts.
    dates_dict : dict[str, list]
        Strategy name → list of dates (same length as holdings).
    engine : str
        ``"plotly"`` (default) or ``"matplotlib"``.

    Returns
    -------
    Figure
    """
    if not holdings_dict:
        return _empty_figure(engine, "No holdings data")

    colors = _plotly_colors(len(holdings_dict))

    if engine == "plotly":
        fig = go.Figure()
        for idx, (label, holdings) in enumerate(holdings_dict.items()):
            dates = dates_dict.get(label, [])
            if len(holdings) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=dates,
                        y=holdings,
                        mode="lines",
                        name=label,
                        line={"color": colors[idx], "width": 1.5},
                        opacity=0.7,
                        hovertemplate="%{x}<br>%{y} stocks",
                    )
                )
        fig.update_layout(
            title={
                "text": "Daily Holdings Count",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
            legend={"font": {"size": FONT_LEGEND_SIZE}},
            hovermode="x unified",
        )
        fig.update_xaxes(title_text="Date")
        fig.update_yaxes(title_text="# Stocks Held")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    mpl_colors = plt.cm.tab10(np.linspace(0, 1, len(holdings_dict)))

    for idx, (label, holdings) in enumerate(holdings_dict.items()):
        dates = dates_dict.get(label, [])
        if len(holdings) > 0:
            ax.plot(
                dates,
                holdings,
                label=label,
                color=mpl_colors[idx],
                linewidth=1.2,
                alpha=0.7,
            )

    ax.set_title("Daily Holdings Count", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("# Stocks Held")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_monthly_distribution(
    daily_rets_dict: dict[str, pd.Series],
    engine: str = "plotly",
    figsize: tuple = (10, 6),
) -> go.Figure | object:
    """Overlapping histograms of monthly returns for multiple strategies.

    Parameters
    ----------
    daily_rets_dict : dict[str, pd.Series]
        Strategy name → daily return series.
    engine : str
        ``"plotly"`` (default) or ``"matplotlib"``.

    Returns
    -------
    Figure
    """
    if not daily_rets_dict:
        return _empty_figure(engine, "No daily return data")

    colors = _plotly_colors(len(daily_rets_dict))

    if engine == "plotly":
        fig = go.Figure()
        for idx, (label, daily) in enumerate(daily_rets_dict.items()):
            if daily is None or daily.empty:
                continue
            monthly = daily.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100
            fig.add_trace(
                go.Histogram(
                    x=monthly.values,
                    name=label,
                    marker_color=colors[idx],
                    opacity=0.4,
                    nbinsx=8,
                    histnorm="probability density",
                    hovertemplate="Return: %{x:.2f}%<br>Density: %{y:.4f}",
                )
            )
        fig.update_layout(
            title={
                "text": "Monthly Return Distribution",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
            barmode="overlay",
            legend={"font": {"size": FONT_LEGEND_SIZE}},
        )
        fig.update_xaxes(title_text="Monthly Return (%)")
        fig.update_yaxes(title_text="Density")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    mpl_colors = plt.cm.tab10(np.linspace(0, 1, len(daily_rets_dict)))

    for idx, (label, daily) in enumerate(daily_rets_dict.items()):
        if daily is None or daily.empty:
            continue
        monthly = daily.resample("ME").apply(lambda x: (1 + x).prod() - 1) * 100
        ax.hist(
            monthly.values,
            bins=8,
            alpha=0.4,
            label=label,
            color=mpl_colors[idx],
            edgecolor="black",
        )

    ax.set_title("Monthly Return Distribution", fontsize=14)
    ax.set_xlabel("Monthly Return (%)")
    ax.set_ylabel("Frequency")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def plot_seasonal_box(
    monthly_returns: pd.DataFrame,
    engine: str = "plotly",
) -> go.Figure | object:
    """Box plot of returns by month (1-12).

    Parameters
    ----------
    monthly_returns : pd.DataFrame
        Columns ``"01"``-``"12"`` representing months, values are returns.
    engine : str
        ``"plotly"`` (default) or ``"matplotlib"``.

    Returns
    -------
    Figure
    """
    if monthly_returns is None or monthly_returns.empty:
        return _empty_figure(engine, "No monthly return data")

    if engine == "plotly":
        fig = go.Figure()
        for month in range(1, 13):
            col = f"{month:02d}"
            if col in monthly_returns.columns:
                vals = monthly_returns[col].dropna().values
                if len(vals) > 0:
                    fig.add_trace(
                        go.Box(
                            y=vals,
                            name=f"M{month:02d}",
                            marker_color=COLOR_PROFIT,
                            line={"color": BOX_LINE_COLOR},
                            fillcolor=BOX_FILL_COLOR,
                            boxmean="sd",
                            hovertemplate="Month: %{x}<br>Return: %{y:.4f}",
                        )
                    )
        fig.update_layout(
            title={
                "text": "Seasonal Monthly Returns",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
        )
        fig.update_xaxes(title_text="Month")
        fig.update_yaxes(title_text="Return")
        return fig

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = []
    labels = []
    for month in range(1, 13):
        col = f"{month:02d}"
        if col in monthly_returns.columns:
            vals = monthly_returns[col].dropna().values
            if len(vals) > 0:
                data.append(vals)
                labels.append(f"M{month:02d}")

    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        showmeans=True,
        medianprops={"color": "black", "linewidth": 1.5},
    )

    for patch in bp["boxes"]:
        patch.set_facecolor("#3498db")
        patch.set_alpha(0.4)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.7)
    ax.set_title("Seasonal Monthly Returns", fontsize=14)
    ax.set_xlabel("Month")
    ax.set_ylabel("Return")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 9.  Turnover Comparison  (overlaid lines + mean lines)
# ---------------------------------------------------------------------------


def plot_turnover_comparison(
    df1: pd.DataFrame | None,
    df2: pd.DataFrame | None,
    date_col: str = "trade_date",
    turnover_col: str = "turnover",
    label1: str = "Baseline",
    label2: str = "Rolling",
    engine: str = "plotly",
    title: str = "Turnover Comparison",
    figsize: tuple = (12, 6),
):
    """Overlaid turnover time-series with horizontal mean lines."""
    if df1 is None and df2 is None:
        return _empty_figure(engine, "No data")
    if engine == "plotly":
        return _plot_turnover_comparison_plotly(
            df1,
            df2,
            date_col,
            turnover_col,
            label1,
            label2,
            title,
        )
    return _plot_turnover_comparison_mpl(
        df1,
        df2,
        date_col,
        turnover_col,
        label1,
        label2,
        title,
        figsize,
    )


def _plot_turnover_comparison_plotly(df1, df2, dc, tc, l1, l2, title):
    import plotly.graph_objects as go

    fig = go.Figure()
    palette = ["#3b82f6", "#ef4444"]

    for _i, (df, label, color) in enumerate(
        [
            (df1, l1, palette[0]),
            (df2, l2, palette[1]),
        ]
    ):
        if df is not None and tc in df.columns:
            dates = pd.to_datetime(df[dc]) if dc in df.columns else df.index
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=df[tc] * 100,
                    mode="lines",
                    name=label,
                    line={"color": color, "width": 1.5},
                    opacity=0.7,
                )
            )
            mean_val = df[tc].mean() * 100
            fig.add_hline(
                y=mean_val,
                line_dash="dash",
                line_color=color,
                opacity=0.5,
                annotation_text=f"{label} mean: {mean_val:.1f}%",
            )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Daily Turnover (%)",
        height=400,
        template=TEMPLATE,
    )
    return fig


def _plot_turnover_comparison_mpl(df1, df2, dc, tc, l1, l2, title, figsize):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)

    for _i, (df, label, color) in enumerate(
        [
            (df1, l1, "#3b82f6"),
            (df2, l2, "#ef4444"),
        ]
    ):
        if df is not None and tc in df.columns:
            dates = pd.to_datetime(df[dc]) if dc in df.columns else df.index
            ax.plot(
                dates, df[tc] * 100, color=color, linewidth=1.5, alpha=0.7, label=label
            )
            mean_val = df[tc].mean() * 100
            ax.axhline(
                mean_val,
                color=color,
                linestyle="--",
                alpha=0.5,
                label=f"{label} mean: {mean_val:.1f}%",
            )

    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Turnover (%)")
    ax.set_title(title, fontsize=13, fontweight="600")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 10.  Drawdown Comparison  (overlaid fills + lines)
# ---------------------------------------------------------------------------


def plot_drawdown_comparison(
    df1: pd.DataFrame | None,
    df2: pd.DataFrame | None,
    date_col: str = "trade_date",
    return_col: str = "net_return",
    label1: str = "Baseline",
    label2: str = "Rolling",
    engine: str = "plotly",
    title: str = "Drawdown Comparison",
    figsize: tuple = (12, 6),
):
    """Overlaid drawdown curves comparing two methods."""
    if df1 is None and df2 is None:
        return _empty_figure(engine, "No data")

    def _compute_dd(df, rc):
        cum = (1 + df[rc]).cumprod()
        running_max = cum.expanding().max()
        return (cum - running_max) / running_max

    if engine == "plotly":
        return _plot_drawdown_comparison_plotly(
            df1,
            df2,
            date_col,
            return_col,
            label1,
            label2,
            title,
            _compute_dd,
        )
    return _plot_drawdown_comparison_mpl(
        df1,
        df2,
        date_col,
        return_col,
        label1,
        label2,
        title,
        figsize,
        _compute_dd,
    )


def _plot_drawdown_comparison_plotly(df1, df2, dc, rc, l1, l2, title, compute_dd):
    import plotly.graph_objects as go

    fig = go.Figure()
    palette = ["#3b82f6", "#ef4444"]

    for _i, (df, label, color) in enumerate(
        [
            (df1, l1, palette[0]),
            (df2, l2, palette[1]),
        ]
    ):
        if df is not None and rc in df.columns:
            dates = pd.to_datetime(df[dc]) if dc in df.columns else df.index
            dd = compute_dd(df, rc)
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=dd * 100,
                    mode="lines",
                    name=label,
                    line={"color": color, "width": 1.5},
                    fill="tozeroy",
                    opacity=0.3,
                )
            )

    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        height=400,
        template=TEMPLATE,
    )
    return fig


def _plot_drawdown_comparison_mpl(df1, df2, dc, rc, l1, l2, title, figsize, compute_dd):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)

    for df, label, color in [(df1, l1, "#3b82f6"), (df2, l2, "#ef4444")]:
        if df is not None and rc in df.columns:
            dates = pd.to_datetime(df[dc]) if dc in df.columns else df.index
            dd = compute_dd(df, rc)
            ax.fill_between(dates, dd * 100, 0, alpha=0.2, label=label, color=color)
            ax.plot(dates, dd * 100, color=color, linewidth=1.5, alpha=0.8)

    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.set_title(title, fontsize=13, fontweight="600")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 11.  Method Metrics Comparison  (2x2 grid: annual return, sharpe, max dd, turnover)
# ---------------------------------------------------------------------------


def plot_method_metrics_comparison(
    df1: pd.DataFrame | None,
    df2: pd.DataFrame | None,
    return_col: str = "net_return",
    turnover_col: str = "turnover",
    label1: str = "Baseline",
    label2: str = "Rolling",
    engine: str = "plotly",
    title: str = "Metrics Comparison",
    figsize: tuple = (14, 10),
):
    """2x2 bar grid comparing annual return, Sharpe, max drawdown, avg turnover."""
    if df1 is None and df2 is None:
        return _empty_figure(engine, "No data")

    def _metrics(df):
        cum = (1 + df[return_col]).cumprod()
        total_ret = cum.iloc[-1] - 1
        n = len(df)
        ann_ret = (1 + total_ret) ** (252 / n) - 1
        std = df[return_col].std()
        sharpe = df[return_col].mean() / std * (252**0.5) if std > 0 else 0
        running_max = cum.expanding().max()
        dd = (cum - running_max) / running_max
        max_dd = dd.min()
        avg_turn = df[turnover_col].mean() if turnover_col in df.columns else 0
        return {
            "Annual Return (%)": ann_ret * 100,
            "Sharpe": sharpe,
            "Max Drawdown (%)": max_dd * 100,
            "Avg Turnover (%)": avg_turn * 100,
        }

    metrics = {}
    if df1 is not None and return_col in df1.columns:
        metrics[label1] = _metrics(df1)
    if df2 is not None and return_col in df2.columns:
        metrics[label2] = _metrics(df2)
    if not metrics:
        return _empty_figure(engine, "Insufficient data for metrics")

    metric_names = [
        "Annual Return (%)",
        "Sharpe",
        "Max Drawdown (%)",
        "Avg Turnover (%)",
    ]

    if engine == "plotly":
        return _plot_method_metrics_comparison_plotly(
            metrics,
            metric_names,
            title,
        )
    return _plot_method_metrics_comparison_mpl(
        metrics,
        metric_names,
        title,
        figsize,
    )


def _plot_method_metrics_comparison_plotly(metrics, metric_names, title):
    from plotly.subplots import make_subplots

    palette = [COLOR_PROFIT_LIGHT, COLOR_LOSS]
    fig = make_subplots(rows=2, cols=2, subplot_titles=metric_names)

    for idx, metric in enumerate(metric_names):
        row, col = idx // 2 + 1, idx % 2 + 1
        methods = list(metrics.keys())
        vals = [metrics[m][metric] for m in methods]
        bar_colors = [palette[i % len(palette)] for i in range(len(methods))]

        fig.add_trace(
            go.Bar(
                x=methods,
                y=vals,
                marker_color=bar_colors,
                text=[f"{v:.2f}" for v in vals],
                textposition="outside",
                showlegend=False,
                hovertemplate="%{x}<br>%{y:.2f}<extra></extra>",
            ),
            row=row,
            col=col,
        )

    fig.update_layout(
        title=title,
        height=500,
        template=TEMPLATE,
    )
    return fig


def _plot_method_metrics_comparison_mpl(metrics, metric_names, title, figsize):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    palette = ["#3b82f6", "#ef4444"]

    for idx, metric in enumerate(metric_names):
        ax = axes[idx]
        methods = list(metrics.keys())
        vals = [metrics[m][metric] for m in methods]
        bar_colors = [palette[i % len(palette)] for i in range(len(methods))]

        bars = ax.bar(methods, vals, color=bar_colors, width=0.5)
        for bar, v in zip(bars, vals, strict=False):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_title(metric, fontsize=11, fontweight="600")
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig
