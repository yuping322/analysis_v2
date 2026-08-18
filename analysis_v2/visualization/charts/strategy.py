"""Strategy-related visualization charts."""
# ruff: noqa: F403, F405

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.visualization.theme import *

try:
    from scipy import stats as scipy_stats

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ── Utilities ────────────────────────────────────────────────────────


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
        color=COLOR_NEUTRAL,
    )
    return fig


def _setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    rcParams["font.sans-serif"] = [f.strip() for f in FONT_FAMILY.split(",")]
    rcParams["axes.unicode_minus"] = False
    return plt


def _get_plotly_colors(n):
    import plotly.express as px

    palette = px.colors.qualitative.Plotly
    if n <= len(palette):
        return palette[:n]
    return (palette * (n // len(palette) + 1))[:n]


# ── 1. Strategy NAV ──────────────────────────────────────────────────


def plot_strategy_nav(
    strategies: dict[str, pd.Series],
    benchmark: pd.Series | None = None,
    engine: str = "plotly",
):
    """Multiple strategy NAV curves on one chart, normalized to 1."""
    if not strategies:
        return _empty_figure(engine, "No strategy data")

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        colors = _get_plotly_colors(len(strategies))
        for (name, nav), color in zip(strategies.items(), colors, strict=False):
            normalized = nav / nav.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=nav.index,
                    y=normalized,
                    mode="lines",
                    name=name,
                    line={"color": color, "width": 2},
                )
            )
        if benchmark is not None and not benchmark.empty:
            bench_norm = benchmark / benchmark.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=benchmark.index,
                    y=bench_norm,
                    mode="lines",
                    name="Benchmark",
                    line={"color": COLOR_BENCHMARK, "width": 1.5, "dash": "dash"},
                )
            )
        fig.add_hline(y=1.0, line={"color": COLOR_NEUTRAL, "width": 1, "dash": "dot"})
        fig.update_layout(
            title="Strategy NAV Comparison",
            xaxis_title="Date",
            yaxis_title="NAV (Normalized)",
            template=TEMPLATE,
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            hovermode="x unified",
            legend={"font": {"size": FONT_LEGEND_SIZE}},
            margin=MARGIN,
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

    plt = _setup_mpl()
    fig, ax = plt.subplots(figsize=(12, 6))
    cmap = plt.cm.tab10(np.linspace(0, 1, len(strategies)))
    for (name, nav), color in zip(strategies.items(), cmap, strict=False):
        normalized = nav / nav.iloc[0]
        ax.plot(nav.index, normalized, label=name, color=color, linewidth=1.5)
    if benchmark is not None and not benchmark.empty:
        bench_norm = benchmark / benchmark.iloc[0]
        ax.plot(
            benchmark.index,
            bench_norm,
            label="Benchmark",
            color="gray",
            linestyle="--",
            linewidth=1.2,
        )
    ax.axhline(y=1.0, color="gray", linestyle=":", linewidth=0.7)
    ax.set_title("Strategy NAV Comparison", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("NAV (Normalized)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ── 2. Strategy Comparison (4-panel) ────────────────────────────────


def plot_strategy_comparison(
    jq_data: dict[str, pd.Series] | pd.Series,
    jk2bt_data: dict[str, pd.Series] | pd.Series,
    engine: str = "plotly",
):
    """4-panel data validation chart: time series, scatter, histogram, Q-Q."""
    if isinstance(jq_data, pd.Series) and isinstance(jk2bt_data, pd.Series):
        jq_series, jk2bt_series = jq_data, jk2bt_data
    elif isinstance(jq_data, dict) and isinstance(jk2bt_data, dict):
        common_keys = set(jq_data.keys()) & set(jk2bt_data.keys())
        if not common_keys:
            return _empty_figure(engine, "No common keys between datasets")
        key = list(common_keys)[0]
        raw_jq = jq_data[key]
        raw_jk2bt = jk2bt_data[key]
        jq_series = raw_jq if isinstance(raw_jq, pd.Series) else pd.Series(raw_jq)
        jk2bt_series = (
            raw_jk2bt if isinstance(raw_jk2bt, pd.Series) else pd.Series(raw_jk2bt)
        )
    else:
        return _empty_figure(engine, "Inputs must be dict or Series pairs")

    if jq_series.empty or jk2bt_series.empty:
        return _empty_figure(engine, "Empty input data")

    common_idx = jq_series.dropna().index.intersection(jk2bt_series.dropna().index)
    if len(common_idx) == 0:
        return _empty_figure(engine, "No overlapping dates")

    jq_vals = jq_series.loc[common_idx]
    jk2bt_vals = jk2bt_series.loc[common_idx]
    diff = jk2bt_vals - jq_vals
    diff_clean = diff.dropna()

    if engine == "plotly":
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        specs = [
            [{"type": "scatter"}, {"type": "histogram"}],
            [{"type": "scatter"}, {"type": "scatter"}],
        ]
        fig = make_subplots(
            rows=2,
            cols=2,
            specs=specs,
            subplot_titles=(
                "Time Series",
                "Difference Distribution",
                "Scatter",
                "Q-Q Plot",
            ),
            horizontal_spacing=0.12,
            vertical_spacing=0.12,
        )

        # [0,0] Time series
        fig.add_trace(
            go.Scatter(
                x=common_idx,
                y=jq_vals,
                mode="lines",
                name="JQ",
                line={"color": COLOR_PROFIT, "width": 1.5},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=common_idx,
                y=jk2bt_vals,
                mode="lines",
                name="jk2bt",
                line={"color": COLOR_LOSS, "width": 1.5},
            ),
            row=1,
            col=1,
        )

        # [0,1] Histogram
        if len(diff_clean) > 0:
            fig.add_trace(
                go.Histogram(
                    x=diff_clean,
                    nbinsx=50,
                    name="Difference",
                    marker_color=COLOR_PROFIT_LIGHT,
                    opacity=0.7,
                ),
                row=1,
                col=2,
            )
            fig.add_vline(
                x=0, line={"color": COLOR_LOSS, "width": 1.5, "dash": "dash"}, row=1, col=2
            )
            fig.add_vline(
                x=diff_clean.mean(),
                line={"color": COLOR_MEAN_LINE, "width": 1.5},
                row=1,
                col=2,
            )

        # [1,0] Scatter
        fig.add_trace(
            go.Scatter(
                x=jq_vals,
                y=jk2bt_vals,
                mode="markers",
                name="Data",
                marker={"color": COLOR_PROFIT, "size": 4, "opacity": 0.6},
            ),
            row=2,
            col=1,
        )
        min_v = float(min(jq_vals.min(), jk2bt_vals.min()))
        max_v = float(max(jq_vals.max(), jk2bt_vals.max()))
        fig.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="y=x",
                line={"color": COLOR_LOSS, "width": 1.5, "dash": "dash"},
            ),
            row=2,
            col=1,
        )

        if HAS_SCIPY and len(jq_vals) > 2:
            slope, intercept, r_value, _, _ = scipy_stats.linregress(
                jq_vals, jk2bt_vals
            )
            ann_text = (
                f"R²={r_value**2:.4f}<br>Slope={slope:.4f}<br>Intercept={intercept:.4f}"
            )
            fig.add_annotation(
                xref="x3 domain",
                yref="y3 domain",
                x=0.05,
                y=0.95,
                text=ann_text,
                showarrow=False,
                font={"size": 10, "color": "black"},
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor=COLOR_NEUTRAL,
                borderwidth=1,
            )

        # [1,1] Q-Q Plot
        if HAS_SCIPY and len(diff_clean) > 10:
            (osm, osr), (slope_qq, intercept_qq, _) = scipy_stats.probplot(
                diff_clean, dist="norm", plot=None
            )
            fig.add_trace(
                go.Scatter(
                    x=osm,
                    y=osr,
                    mode="markers",
                    name="Ordered Values",
                    marker={"color": COLOR_PROFIT, "size": 4, "opacity": 0.6},
                ),
                row=2,
                col=2,
            )
            qq_line = osm * slope_qq + intercept_qq
            fig.add_trace(
                go.Scatter(
                    x=osm,
                    y=qq_line,
                    mode="lines",
                    name="Normal",
                    line={"color": COLOR_MEAN_LINE, "width": 1.5},
                ),
                row=2,
                col=2,
            )
        else:
            fig.add_annotation(
                xref="x4 domain",
                yref="y4 domain",
                x=0.5,
                y=0.5,
                text="Insufficient data<br>for Q-Q plot",
                showarrow=False,
                font={"size": 12, "color": COLOR_NEUTRAL},
            )

        fig.update_layout(
            title="Strategy Data Comparison",
            template=TEMPLATE,
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            height=700,
            width=1000,
            margin=MARGIN,
        )
        fig.update_xaxes(
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_xaxes(title_text="Date", row=1, col=1)
        fig.update_yaxes(title_text="Value", row=1, col=1)
        fig.update_xaxes(title_text="Difference", row=1, col=2)
        fig.update_yaxes(title_text="Frequency", row=1, col=2)
        fig.update_xaxes(title_text="JQ", row=2, col=1)
        fig.update_yaxes(title_text="jk2bt", row=2, col=1)
        fig.update_xaxes(title_text="Theoretical Quantiles", row=2, col=2)
        fig.update_yaxes(title_text="Sample Quantiles", row=2, col=2)
        return fig

    plt = _setup_mpl()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # [0,0] Time series
    axes[0, 0].plot(common_idx, jq_vals, label="JQ", alpha=0.7, linewidth=1)
    axes[0, 0].plot(common_idx, jk2bt_vals, label="jk2bt", alpha=0.7, linewidth=1)
    axes[0, 0].set_title("Time Series", fontsize=12)
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].grid(True, alpha=0.3)

    # [0,1] Histogram
    if len(diff_clean) > 0:
        axes[0, 1].hist(
            diff_clean, bins=50, edgecolor="black", alpha=0.7, color="steelblue"
        )
        axes[0, 1].axvline(x=0, color="r", linestyle="--", linewidth=2, label="Zero")
        axes[0, 1].axvline(
            x=diff_clean.mean(),
            color="g",
            linewidth=2,
            label=f"Mean: {diff_clean.mean():.4f}",
        )
        axes[0, 1].legend(fontsize=9)
    axes[0, 1].set_title("Difference Distribution", fontsize=12)
    axes[0, 1].grid(True, alpha=0.3)

    # [1,0] Scatter
    axes[1, 0].scatter(jq_vals, jk2bt_vals, alpha=0.5, s=10)
    min_v = float(min(jq_vals.min(), jk2bt_vals.min()))
    max_v = float(max(jq_vals.max(), jk2bt_vals.max()))
    axes[1, 0].plot([min_v, max_v], [min_v, max_v], "r--", label="y=x", linewidth=2)
    if HAS_SCIPY and len(jq_vals) > 2:
        slope, intercept, r_value, _, _ = scipy_stats.linregress(jq_vals, jk2bt_vals)
        axes[1, 0].annotate(
            f"R²={r_value**2:.4f}\nSlope={slope:.4f}\nIntercept={intercept:.4f}",
            xy=(0.05, 0.95),
            xycoords="axes fraction",
            fontsize=10,
            va="top",
            bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5},
        )
    axes[1, 0].set_xlabel("JQ")
    axes[1, 0].set_ylabel("jk2bt")
    axes[1, 0].set_title("Scatter", fontsize=12)
    axes[1, 0].legend(fontsize=9)
    axes[1, 0].grid(True, alpha=0.3)

    # [1,1] Q-Q Plot
    if HAS_SCIPY and len(diff_clean) > 10:
        scipy_stats.probplot(diff_clean, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title("Q-Q Plot", fontsize=12)
    else:
        axes[1, 1].text(
            0.5,
            0.5,
            "Insufficient data for Q-Q plot",
            ha="center",
            va="center",
            transform=axes[1, 1].transAxes,
            fontsize=12,
        )
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("Strategy Data Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


# ── 3. Strategy Metrics ──────────────────────────────────────────────


def plot_strategy_metrics(
    metrics: dict[str, dict],
    engine: str = "plotly",
):
    """Multiple subplot bar charts, one per metric."""
    if not metrics:
        return _empty_figure(engine, "No metrics data")

    metric_defs = [
        ("total_return", "Total Return", lambda x: f"{x:.2%}"),
        ("annual_return", "Annual Return", lambda x: f"{x:.2%}"),
        ("max_drawdown", "Max Drawdown", lambda x: f"{x:.2%}"),
        ("sharpe_ratio", "Sharpe Ratio", lambda x: f"{x:.2f}"),
        ("win_rate", "Win Rate", lambda x: f"{x:.2%}"),
    ]

    labels = list(metrics.keys())
    n_metrics = len(metric_defs)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols

    if engine == "plotly":
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=[name for _, name, _ in metric_defs],
            horizontal_spacing=0.1,
            vertical_spacing=0.15,
        )
        colors = _get_plotly_colors(len(labels))

        for idx, (key, name, fmt) in enumerate(metric_defs):
            row = idx // n_cols + 1
            col = idx % n_cols + 1
            values = [metrics[label].get(key, 0) for label in labels]

            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=values,
                    marker_color=colors[: len(labels)],
                    text=[fmt(v) for v in values],
                    textposition="outside",
                    showlegend=False,
                    hovertemplate="%{x}<br>%{y:.4f}",
                ),
                row=row,
                col=col,
            )
            fig.add_hline(
                y=0, line={"color": COLOR_NEUTRAL, "width": 0.5}, row=row, col=col
            )

        fig.update_layout(
            title="Strategy Metrics Comparison",
            template=TEMPLATE,
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            height=300 * n_rows,
            margin=MARGIN,
            hovermode="x unified",
        )
        fig.update_xaxes(
            tickangle=45,
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig

    plt = _setup_mpl()
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()
    cmap = plt.cm.tab10(np.linspace(0, 1, len(labels)))

    for idx, (key, name, fmt) in enumerate(metric_defs):
        ax = axes[idx]
        values = [metrics[label].get(key, 0) for label in labels]
        bars = ax.bar(
            range(len(labels)),
            values,
            color=cmap[: len(labels)],
            alpha=0.7,
            edgecolor="black",
        )
        ax.set_title(name, fontsize=12)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, values, strict=False):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt(val),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Strategy Metrics Comparison", fontsize=14, y=1.01)
    fig.tight_layout()
    return fig


# ── 4. Correlation Bar ────────────────────────────────────────────────


def plot_correlation_bar(
    correlations: dict[str, float],
    engine: str = "plotly",
):
    """Horizontal bar chart showing correlation values sorted by |r| desc."""
    if not correlations:
        return _empty_figure(engine, "No correlation data")

    sorted_items = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    labels = [it[0] for it in sorted_items]
    values = [it[1] for it in sorted_items]

    if engine == "plotly":
        import plotly.graph_objects as go

        colors = [COLOR_PROFIT if v >= 0 else COLOR_LOSS for v in values]

        fig = go.Figure(
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.4f}" for v in values],
                textposition="outside",
                hovertemplate="%{y}: r=%{x:.4f}",
            )
        )
        fig.add_vline(x=0, line={"color": COLOR_NEUTRAL, "width": 1.5})
        fig.update_layout(
            title="Correlation Bar",
            xaxis_title="Pearson Correlation",
            yaxis_title="",
            template=TEMPLATE,
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            height=max(300, 30 * len(labels)),
            margin=MARGIN,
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

    plt = _setup_mpl()
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(labels))))
    colors = ["green" if v >= 0 else "red" for v in values]
    bars = ax.barh(range(len(labels)), values, color=colors, alpha=0.7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(x=0, color="black", linewidth=1)
    ax.set_xlabel("Pearson Correlation")
    ax.set_title("Correlation Bar", fontsize=14)
    ax.grid(True, alpha=0.3, axis="x")

    for bar, val in zip(bars, values, strict=False):
        ax.text(
            bar.get_width() + (0.01 if val >= 0 else -0.01),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            ha="left" if val >= 0 else "right",
            va="center",
            fontsize=8,
        )

    fig.tight_layout()
    return fig


# ── 5. Strategy Matrix ──────────────────────────────────────────────


def plot_strategy_matrix(
    matrix_df: pd.DataFrame,
    engine: str = "plotly",
):
    """Strategy classification heatmap (A/B/C or numeric scores)."""
    if matrix_df is None or matrix_df.empty:
        return _empty_figure(engine, "No matrix data")

    vals = matrix_df.copy()
    is_category = vals.isin(["A", "B", "C"]).all().all() if not vals.empty else False

    if is_category:
        cat_map = {"A": 3.0, "B": 2.0, "C": 1.0}
        z_values = np.array(
            [[cat_map.get(v, 0.0) for v in row] for row in vals.values]
        ).astype(float)
        text_labels = vals.values.astype(str)
        zmin, zmax, zmid = 1.0, 3.0, 2.0
    else:
        z_values = vals.select_dtypes(include=[np.number]).values
        if z_values.size == 0:
            return _empty_figure(engine, "No numeric data in matrix")
        text_labels = np.round(z_values, 2).astype(str)
        zmin, zmax, zmid = None, None, None

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure(
            go.Heatmap(
                z=z_values,
                x=list(matrix_df.columns),
                y=list(matrix_df.index),
                text=text_labels,
                texttemplate="%{text}",
                textfont={"size": FONT_TICK_SIZE, "color": "black"},
                colorscale="RdYlGn_r" if is_category else "RdYlGn",
                zmin=zmin,
                zmax=zmax,
                zmid=zmid,
                hovertemplate="Strategy: %{y}<br>Dimension: %{x}<br>Value: %{text}",
            )
        )
        fig.update_layout(
            title="Strategy Classification Matrix",
            template=TEMPLATE,
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            height=max(400, 40 * len(matrix_df)),
            width=max(600, 120 * len(matrix_df.columns)),
            margin=MARGIN,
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

    plt = _setup_mpl()
    fig, ax = plt.subplots(
        figsize=(
            max(8, 2 * len(matrix_df.columns)),
            max(6, 0.5 * len(matrix_df)),
        )
    )

    im = ax.imshow(
        z_values,
        cmap="RdYlGn_r" if is_category else "RdYlGn",
        aspect="auto",
        vmin=zmin,
        vmax=zmax,
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xticks(range(len(matrix_df.columns)))
    ax.set_xticklabels(matrix_df.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(matrix_df.index)))
    ax.set_yticklabels(matrix_df.index, fontsize=9)

    for i in range(z_values.shape[0]):
        for j in range(z_values.shape[1]):
            ax.text(
                j,
                i,
                str(text_labels[i, j]),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if is_category and z_values[i, j] <= 1.5 else "black",
            )

    ax.set_title("Strategy Classification Matrix", fontsize=14)
    fig.tight_layout()
    return fig


# ── 6. Market Sentiment ─────────────────────────────────────────────


def plot_market_sentiment(
    sentiment_data: dict,
    engine: str = "plotly",
):
    """5-panel market sentiment dashboard."""
    required_keys = ["breadth", "crowding", "fed", "graham", "new_high_ratio", "gsisi"]
    if not sentiment_data:
        return _empty_figure(engine, "No sentiment data")

    dates = sentiment_data.get("dates", None)

    if engine == "plotly":
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=5,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            subplot_titles=(
                "Market Breadth",
                "Crowding Rate",
                "FED & Graham Index",
                "New High Ratio",
                "GSISI Sentiment Index",
            ),
        )

        # Panel 1: Market Breadth
        breadth = sentiment_data.get("breadth")
        if breadth is not None and not breadth.empty:
            x = breadth.index if dates is None else dates
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=breadth.values,
                    mode="lines",
                    name="Breadth",
                    line={"color": COLOR_PROFIT, "width": 1.5},
                ),
                row=1,
                col=1,
            )
            fig.add_hline(
                y=70, line={"color": "red", "width": 1, "dash": "dash"}, row=1, col=1
            )
            fig.add_hline(
                y=30, line={"color": "green", "width": 1, "dash": "dash"}, row=1, col=1
            )

        # Panel 2: Crowding Rate
        crowding = sentiment_data.get("crowding")
        if crowding is not None and not crowding.empty:
            x = crowding.index if dates is None else dates
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=crowding.values,
                    mode="lines",
                    name="Crowding",
                    line={"color": COLOR_LOSS, "width": 1.5},
                ),
                row=2,
                col=1,
            )

        # Panel 3: FED + Graham
        fed = sentiment_data.get("fed")
        graham = sentiment_data.get("graham")
        if fed is not None and not fed.empty:
            x = fed.index if dates is None else dates
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=fed.values,
                    mode="lines",
                    name="FED",
                    line={"color": COLOR_PROFIT, "width": 1.5},
                ),
                row=3,
                col=1,
            )
        if graham is not None and not graham.empty:
            x = graham.index if dates is None else dates
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=graham.values,
                    mode="lines",
                    name="Graham",
                    line={"color": COLOR_BENCHMARK, "width": 1.5, "dash": "dash"},
                ),
                row=3,
                col=1,
            )

        # Panel 4: New High Ratio
        new_high = sentiment_data.get("new_high_ratio")
        if new_high is not None and not new_high.empty:
            x = new_high.index if dates is None else dates
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=new_high.values,
                    mode="lines",
                    name="New High Ratio",
                    line={"color": COLOR_MEAN_LINE, "width": 1.5},
                ),
                row=4,
                col=1,
            )

        # Panel 5: GSISI
        gsisi = sentiment_data.get("gsisi")
        if gsisi is not None and not gsisi.empty:
            x = gsisi.index if dates is None else dates
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=gsisi.values,
                    mode="lines",
                    name="GSISI",
                    line={"color": "purple", "width": 1.5},
                ),
                row=5,
                col=1,
            )
            fig.add_hline(
                y=0.3, line={"color": "red", "width": 1, "dash": "dash"}, row=5, col=1
            )
            fig.add_hline(
                y=-0.3, line={"color": "green", "width": 1, "dash": "dash"}, row=5, col=1
            )

        fig.update_layout(
            title="Market Sentiment Dashboard",
            template=TEMPLATE,
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            height=1000,
            margin=MARGIN,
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

    plt = _setup_mpl()
    fig, axes = plt.subplots(5, 1, figsize=(16, 20))

    # Panel 1
    breadth = sentiment_data.get("breadth")
    if breadth is not None and not breadth.empty:
        x = breadth.index if dates is None else dates
        axes[0].plot(x, breadth.values, label="Breadth", color="green", linewidth=1)
        axes[0].axhline(y=70, color="r", linestyle="--", alpha=0.5)
        axes[0].axhline(y=30, color="g", linestyle="--", alpha=0.5)
        axes[0].set_title("Market Breadth")
        axes[0].grid(True, alpha=0.3)

    # Panel 2
    crowding = sentiment_data.get("crowding")
    if crowding is not None and not crowding.empty:
        x = crowding.index if dates is None else dates
        axes[1].plot(x, crowding.values, label="Crowding", color="red", linewidth=1)
        axes[1].set_title("Crowding Rate")
        axes[1].grid(True, alpha=0.3)

    # Panel 3
    fed = sentiment_data.get("fed")
    graham = sentiment_data.get("graham")
    if fed is not None and not fed.empty:
        x = fed.index if dates is None else dates
        axes[2].plot(x, fed.values, label="FED", color="green", linewidth=1.5)
    if graham is not None and not graham.empty:
        x = graham.index if dates is None else dates
        axes[2].plot(
            x,
            graham.values,
            label="Graham",
            color="gray",
            linestyle="--",
            linewidth=1.5,
        )
    axes[2].set_title("FED & Graham Index")
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    # Panel 4
    new_high = sentiment_data.get("new_high_ratio")
    if new_high is not None and not new_high.empty:
        x = new_high.index if dates is None else dates
        axes[3].plot(
            x, new_high.values, label="New High Ratio", color="orange", linewidth=1
        )
        axes[3].set_title("New High Ratio")
        axes[3].grid(True, alpha=0.3)

    # Panel 5
    gsisi = sentiment_data.get("gsisi")
    if gsisi is not None and not gsisi.empty:
        x = gsisi.index if dates is None else dates
        axes[4].plot(x, gsisi.values, label="GSISI", color="purple", linewidth=1)
        axes[4].axhline(y=0.3, color="r", linestyle="--", alpha=0.5)
        axes[4].axhline(y=-0.3, color="g", linestyle="--", alpha=0.5)
    axes[4].set_title("GSISI Sentiment Index")
    axes[4].grid(True, alpha=0.3)

    fig.suptitle("Market Sentiment Dashboard", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


# ── 7. Summary Heatmap ──────────────────────────────────────────────


def plot_summary_heatmap(
    results_df: pd.DataFrame,
    engine: str = "plotly",
):
    """Heatmap visualizing comparison results across multiple dimensions."""
    if results_df is None or results_df.empty:
        return _empty_figure(engine, "No comparison results")

    z = results_df.select_dtypes(include=[np.number])
    if z.empty:
        return _empty_figure(engine, "No numeric columns in results")

    if engine == "plotly":
        import plotly.graph_objects as go

        text_vals = np.round(z.values, 4).astype(str)
        fig = go.Figure(
            go.Heatmap(
                z=z.values,
                x=list(z.columns),
                y=list(z.index),
                text=text_vals,
                texttemplate="%{text}",
                textfont={"size": FONT_TICK_SIZE},
                colorscale="RdYlGn",
                zmid=0,
                hovertemplate="Test: %{y}<br>Metric: %{x}<br>Value: %{text}",
            )
        )
        fig.update_layout(
            title="Summary Comparison Heatmap",
            template=TEMPLATE,
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            height=max(400, 40 * len(z)),
            width=max(600, 100 * len(z.columns)),
            margin=MARGIN,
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

    plt = _setup_mpl()
    fig, ax = plt.subplots(
        figsize=(
            max(10, 1.5 * len(z.columns)),
            max(6, 0.5 * len(z)),
        )
    )

    try:
        import seaborn as sns

        sns.heatmap(
            z,
            annot=True,
            fmt=".4f",
            cmap="RdYlGn",
            center=0,
            ax=ax,
            cbar_kws={"shrink": 0.8},
        )
    except ImportError:
        im = ax.imshow(z.values, cmap="RdYlGn", aspect="auto")
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_xticks(range(len(z.columns)))
        ax.set_xticklabels(z.columns, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(z.index)))
        ax.set_yticklabels(z.index, fontsize=9)
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                ax.text(
                    j, i, f"{z.values[i, j]:.4f}", ha="center", va="center", fontsize=9
                )

    ax.set_title("Summary Comparison Heatmap", fontsize=14)
    fig.tight_layout()
    return fig
