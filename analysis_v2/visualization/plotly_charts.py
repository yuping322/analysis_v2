"""Plotly-based interactive chart functions for factor analysis and backtesting."""
# ruff: noqa: F403, F405

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as scipy_stats

from analysis_v2.visualization.theme import *


def _empty_figure(message: str = "No data available") -> go.Figure:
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


def _apply_layout(
    fig: go.Figure, title: str = "", width: int | None = None, height: int | None = None
) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY}},
        font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
        margin=MARGIN,
        template=TEMPLATE,
        width=width,
        height=height,
        legend={"font": {"size": FONT_LEGEND_SIZE}},
        hovermode="x unified",
    )
    fig.update_xaxes(
        title_font={"size": FONT_AXIS_TITLE_SIZE}, tickfont={"size": FONT_TICK_SIZE}
    )
    fig.update_yaxes(
        title_font={"size": FONT_AXIS_TITLE_SIZE}, tickfont={"size": FONT_TICK_SIZE}
    )
    return fig


# === IC 类 ===


def plot_ic_timeseries(
    ic_df: pd.DataFrame, rolling_window: int = 20, rank_ic: bool = True
) -> go.Figure:  # noqa: FBT001, FBT002
    if ic_df is None or ic_df.empty:
        return _empty_figure()

    fig = go.Figure()
    ic_label = "Rank IC" if rank_ic else "IC"

    for col in ic_df.columns:
        horizon = int(col) if isinstance(col, (int, float)) else str(col)
        fig.add_trace(
            go.Scatter(
                x=ic_df.index,
                y=ic_df[col].values,
                mode="lines",
                name=f"{ic_label} (T={horizon})",
                line={"width": 1},
            )
        )

        rolling = ic_df[col].rolling(rolling_window)
        fig.add_trace(
            go.Scatter(
                x=ic_df.index,
                y=rolling.mean().values,
                mode="lines",
                name=f"{rolling_window}d MA (T={horizon})",
                line={"width": 1.5, "dash": "dash", "color": COLOR_MEAN_LINE},
                showlegend=False,
            )
        )

    fig.add_hline(
        y=0, line={"color": COLOR_NEUTRAL, "width": 1}, annotation_text="Zero"
    )

    all_vals = ic_df.values.flatten()
    all_vals = all_vals[~np.isnan(all_vals)]
    if len(all_vals) > 0:
        m, s = all_vals.mean(), all_vals.std()
        ir = m / s if s != 0 else 0.0
        stats_text = f"Mean IC: {m:.4f} | Std: {s:.4f} | IR: {ir:.4f}"
    else:
        stats_text = ""

    _apply_layout(fig, title=f"{ic_label} Time Series<br><sup>{stats_text}</sup>")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text=ic_label)
    return fig


def plot_ic_cumulative(ic_df: pd.DataFrame) -> go.Figure:
    if ic_df is None or ic_df.empty:
        return _empty_figure()

    fig = go.Figure()
    for col in ic_df.columns:
        cum = ic_df[col].cumsum()
        horizon = int(col) if isinstance(col, (int, float)) else str(col)
        fig.add_trace(
            go.Scatter(
                x=cum.index,
                y=cum.values,
                mode="lines",
                name=f"Cumulative IC (T={horizon})",
                line={"width": 1.5},
            )
        )

    _apply_layout(fig, title="Cumulative IC")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Cumulative IC")
    return fig


def plot_ic_autocorrelation(factor_ranks: pd.DataFrame, max_lag: int = 20) -> go.Figure:
    if factor_ranks is None or factor_ranks.empty:
        return _empty_figure()

    acf_list = []
    for col in factor_ranks.columns:
        series = factor_ranks[col].dropna()
        if len(series) < max_lag + 2:
            continue
        n = len(series)
        mean = series.mean()
        var = series.var()
        if var == 0:
            continue
        acf = []
        for lag in range(1, max_lag + 1):
            cov = ((series[:-lag] - mean) * (series[lag:] - mean)).sum() / n
            acf.append(cov / var)
        acf_list.append(acf)

    if not acf_list:
        return _empty_figure("Insufficient data for autocorrelation")

    acf_mean = np.mean(acf_list, axis=0)
    acf_std = np.std(acf_list, axis=0)
    lags = list(range(1, max_lag + 1))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=lags,
            y=acf_mean,
            name="Auto-correlation",
            marker_color=COLOR_PROFIT,
            error_y={
                "type": "data",
                "array": acf_std,
                "visible": True,
                "color": COLOR_PROFIT_LIGHT,
            },
        )
    )

    ci = 1.96 / np.sqrt(max(len(factor_ranks), 1))
    fig.add_hline(
        y=ci,
        line={"color": COLOR_NEUTRAL, "width": 1, "dash": "dash"},
        annotation_text="95% CI",
    )
    fig.add_hline(y=-ci, line={"color": COLOR_NEUTRAL, "width": 1, "dash": "dash"})

    _apply_layout(fig, title="Factor Rank Autocorrelation")
    fig.update_xaxes(title_text="Lag")
    fig.update_yaxes(title_text="Autocorrelation")
    return fig


def plot_ic_qq(ic_values: np.ndarray | pd.Series) -> go.Figure:
    if ic_values is None:
        return _empty_figure()

    values = np.asarray(ic_values).ravel()
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return _empty_figure()

    mu, sigma = values.mean(), values.std()
    theoretical = np.sort(np.random.normal(mu, sigma, len(values)))
    sample = np.sort(values)

    slope, intercept, r_value, _, _ = scipy_stats.linregress(theoretical, sample)
    regression_line = intercept + slope * theoretical

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=theoretical,
            y=sample,
            mode="markers",
            name="Ordered Values",
            marker={"color": COLOR_PROFIT, "size": 4, "opacity": 0.6},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=theoretical,
            y=regression_line,
            mode="lines",
            name=f"R\u00b2={r_value**2:.4f}",
            line={"color": COLOR_MEAN_LINE, "width": 1.5},
        )
    )

    _apply_layout(
        fig, title=f"IC Q-Q Plot<br><sup>\u03bc={mu:.4f}, \u03c3={sigma:.4f}</sup>"
    )
    fig.update_xaxes(title_text="Theoretical Quantiles")
    fig.update_yaxes(title_text="Sample Quantiles")
    return fig


def plot_ic_heatmap(monthly_ic: pd.DataFrame) -> go.Figure:
    if monthly_ic is None or monthly_ic.empty:
        return _empty_figure()

    fig = go.Figure(
        data=go.Heatmap(
            z=monthly_ic.values,
            x=monthly_ic.columns.astype(str),
            y=monthly_ic.index.astype(str),
            colorscale=HEATMAP_COLORSCALE,
            zmid=0,
            text=np.round(monthly_ic.values, 4),
            texttemplate="%{text}",
            textfont={"size": FONT_TICK_SIZE},
            hovertemplate="Year=%{y}<br>Month=%{x}<br>IC=%{z:.4f}",
        )
    )

    _apply_layout(fig, title="Monthly IC Heatmap")
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="Year")
    return fig


def plot_ic_stats_heatmap(ic_stats: pd.DataFrame) -> go.Figure:
    if ic_stats is None or ic_stats.empty:
        return _empty_figure()

    fig = go.Figure(
        data=go.Heatmap(
            z=ic_stats.values,
            x=ic_stats.columns.astype(str),
            y=ic_stats.index.astype(str),
            colorscale=HEATMAP_COLORSCALE,
            zmid=0,
            text=np.round(ic_stats.values, 4),
            texttemplate="%{text}",
            textfont={"size": FONT_TICK_SIZE},
            hovertemplate="Stat=%{y}<br>Horizon=%{x}<br>Value=%{z:.4f}",
        )
    )

    _apply_layout(fig, title="IC Statistics by Horizon")
    fig.update_xaxes(title_text="Horizon")
    fig.update_yaxes(title_text="Statistic")
    return fig


# === 收益类 ===


def plot_cumulative_returns(
    cum_returns: pd.DataFrame | pd.Series, cost_adjusted: bool = True
) -> go.Figure:  # noqa: FBT001, FBT002
    if cum_returns is None:
        return _empty_figure()
    if isinstance(cum_returns, (pd.DataFrame, pd.Series)) and cum_returns.empty:
        return _empty_figure()

    fig = go.Figure()
    if isinstance(cum_returns, pd.Series):
        fig.add_trace(
            go.Scatter(
                x=cum_returns.index,
                y=cum_returns.values,
                mode="lines",
                name="Cumulative Return",
                line={"color": COLOR_PROFIT, "width": 2},
                fill="tozeroy",
                fillcolor=BOX_FILL_COLOR,
            )
        )
    else:
        for col in cum_returns.columns:
            label = f"T={col}" if isinstance(col, (int, float)) else str(col)
            fig.add_trace(
                go.Scatter(
                    x=cum_returns.index,
                    y=cum_returns[col].values,
                    mode="lines",
                    name=label,
                    line={"width": 1.5},
                )
            )

    title = (
        "Cumulative Returns (Net of Costs)"
        if cost_adjusted
        else "Cumulative Returns (Gross)"
    )
    _apply_layout(fig, title=title)
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Cumulative Return")
    return fig


def plot_turnover_scatter(
    turnover_series: pd.Series, mean_line: bool = True
) -> go.Figure:  # noqa: FBT001, FBT002
    if turnover_series is None or turnover_series.empty:
        return _empty_figure()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=turnover_series.index,
            y=turnover_series.values,
            mode="markers+lines",
            name="Turnover",
            marker={"color": COLOR_PROFIT, "size": 5, "opacity": 0.7},
            line={"color": COLOR_PROFIT, "width": 1},
        )
    )

    if mean_line:
        mean_val = turnover_series.mean()
        fig.add_hline(
            y=mean_val,
            line={"color": COLOR_MEAN_LINE, "width": 1.5, "dash": "dash"},
            annotation_text=f"Mean: {mean_val:.2%}",
        )

    _apply_layout(fig, title="Turnover Over Time")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Turnover", tickformat=".1%")
    return fig


def plot_seasonal_box(monthly_returns: pd.DataFrame) -> go.Figure:
    if monthly_returns is None or monthly_returns.empty:
        return _empty_figure()

    fig = go.Figure()
    for month in range(1, 13):
        col = f"{month:02d}"
        if col in monthly_returns.columns:
            vals = monthly_returns[col].dropna().values
            fig.add_trace(
                go.Box(
                    y=vals,
                    name=f"M{month:02d}",
                    marker_color=COLOR_PROFIT,
                    line={"color": BOX_LINE_COLOR},
                    fillcolor=BOX_FILL_COLOR,
                    boxmean="sd",
                )
            )

    _apply_layout(fig, title="Seasonal Monthly Returns")
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="Return")
    return fig


# === 回测类 ===


def plot_equity_drawdown(
    equity: pd.Series, benchmark: pd.Series | None = None
) -> go.Figure:
    if equity is None or equity.empty:
        return _empty_figure()

    running_max = equity.expanding().max()
    dd = (equity - running_max) / running_max.replace(0, pd.NA)
    dd = dd.fillna(0)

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

    total_ret = equity.iloc[-1] / equity.iloc[0] - 1
    max_dd = dd.min()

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


def plot_monthly_returns_heatmap(monthly_returns: pd.DataFrame) -> go.Figure:
    if monthly_returns is None or monthly_returns.empty:
        return _empty_figure()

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


def plot_rolling_metrics(metrics: dict[str, pd.Series]) -> go.Figure:
    if metrics is None or not metrics:
        return _empty_figure()

    n = len(metrics)
    fig = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=list(metrics.keys()),
    )

    palette = [
        COLOR_PROFIT,
        COLOR_MEAN_LINE,
        COLOR_BENCHMARK,
        "rgb(50, 100, 200)",
        "rgb(200, 100, 50)",
        "rgb(100, 50, 200)",
    ]

    for i, (name, series) in enumerate(metrics.items()):
        row = i + 1
        color = palette[i % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name=name,
                line={"color": color, "width": 1.5},
                showlegend=False,
            ),
            row=row,
            col=1,
        )
        fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 0.5}, row=row, col=1)

    _apply_layout(fig, title="Rolling Metrics")
    fig.update_xaxes(title_text="Date", row=n, col=1)
    return fig


# === 风格/相关类 ===


def plot_correlation_matrix(corr_matrix: pd.DataFrame) -> go.Figure:
    if corr_matrix is None or corr_matrix.empty:
        return _empty_figure()

    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            textfont={"size": FONT_TICK_SIZE},
            hovertemplate="%{x} vs %{y}<br>r=%{z:.2f}",
        )
    )

    _apply_layout(fig, title="Correlation Matrix")
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="")
    return fig


def plot_industry_returns_bar(industry_returns: dict[str, float]) -> go.Figure:
    if industry_returns is None or not industry_returns:
        return _empty_figure()

    sorted_items = sorted(industry_returns.items(), key=lambda x: x[1])
    labels = [it[0] for it in sorted_items]
    values = [it[1] for it in sorted_items]

    max_abs = max(*values, -min(values), 0.01)
    colors = []
    for v in values:
        if v >= 0:
            intensity = v / max_abs
            colors.append(f"rgba(0, {80 + int(80 * intensity)}, 40, 0.8)")
        else:
            intensity = abs(v) / max_abs
            colors.append(f"rgba({180 - int(40 * intensity)}, 40, 40, 0.8)")

    fig = go.Figure(
        data=go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2%}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2%}",
        )
    )

    fig.add_vline(x=0, line={"color": COLOR_NEUTRAL, "width": 1})
    _apply_layout(fig, title="Industry Returns")
    fig.update_xaxes(title_text="Return", tickformat=".0%")
    fig.update_yaxes(title_text="")
    return fig


def plot_stats_heatmap(stats_df: pd.DataFrame) -> go.Figure:
    if stats_df is None or stats_df.empty:
        return _empty_figure()

    fig = go.Figure(
        data=go.Heatmap(
            z=stats_df.values,
            x=stats_df.columns.astype(str),
            y=stats_df.index.astype(str),
            colorscale=HEATMAP_COLORSCALE,
            zmid=0,
            text=np.round(stats_df.values, 4),
            texttemplate="%{text}",
            textfont={"size": FONT_TICK_SIZE},
            hovertemplate="%{y}<br>%{x}<br>%{z:.4f}",
        )
    )

    _apply_layout(fig, title="Statistics Heatmap")
    fig.update_xaxes(title_text="Period")
    fig.update_yaxes(title_text="Metric")
    return fig


# === 工具函数 ===


def make_single_col_layout(
    n_rows: int, title: str, subplot_titles: list[str] | None = None
) -> go.Figure:
    n_rows = max(n_rows, 1)

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=subplot_titles or ["" for _ in range(n_rows)],
    )

    _apply_layout(fig, title=title)
    return fig


# === 新增：IC 分布直方图 ===


def plot_ic_distribution(ic_series: pd.Series) -> go.Figure:
    if ic_series is None or ic_series.empty or ic_series.dropna().empty:
        return _empty_figure("No IC data available")
    valid = ic_series.dropna()
    mean_val = valid.mean()
    std_val = valid.std()
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=valid.values,
            nbinsx=min(30, len(valid)),
            marker_color=COLOR_PROFIT_LIGHT,
            opacity=0.7,
            name="IC",
            histnorm="probability density",
            hovertemplate="IC: %{x:.4f}<br>Density: %{y:.4f}",
        )
    )
    kde_x = np.linspace(valid.min(), valid.max(), 200)
    try:
        kde = scipy_stats.gaussian_kde(valid)
        kde_y = kde(kde_x)
        fig.add_trace(
            go.Scatter(
                x=kde_x,
                y=kde_y,
                mode="lines",
                name="KDE",
                line={"color": COLOR_MEAN_LINE, "width": 2},
                hovertemplate="IC: %{x:.4f}<br>Density: %{y:.4f}",
            )
        )
    except (ValueError, np.linalg.LinAlgError):
        pass
    fig.add_vline(
        x=mean_val,
        line={"color": COLOR_NEUTRAL, "width": 1, "dash": "dash"},
        annotation_text=f"Mean={mean_val:.4f}",
    )
    _apply_layout(
        fig,
        title=f"IC Distribution<br><sup>Mean={mean_val:.4f} | Std={std_val:.4f} | IR={mean_val / std_val:.4f}</sup>",
    )
    fig.update_xaxes(title_text="IC")
    fig.update_yaxes(title_text="Density")
    return fig


# === 新增：IC 衰减柱状图 ===


def plot_ic_decay(ic_by_period: dict[int, float]) -> go.Figure:
    if ic_by_period is None or not ic_by_period:
        return _empty_figure("No IC decay data")
    periods = sorted(ic_by_period.keys())
    values = [ic_by_period[p] for p in periods]
    colors = [COLOR_PROFIT_LIGHT if v >= 0 else COLOR_LOSS for v in values]
    fig = go.Figure(
        data=go.Bar(
            x=[f"T={p}" for p in periods],
            y=values,
            marker_color=colors,
            text=[f"{v:.4f}" for v in values],
            textposition="outside",
            hovertemplate="Holding Period: %{x}<br>IC: %{y:.4f}",
        )
    )
    fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 1})
    _apply_layout(fig, title="IC Decay by Holding Period")
    fig.update_xaxes(title_text="Holding Period")
    fig.update_yaxes(title_text="Mean IC")
    return fig


# === 新增：分位数收益柱状图 ===


def plot_quantile_returns_bar(q_returns: dict[str, float]) -> go.Figure:
    if q_returns is None or not q_returns:
        return _empty_figure("No quantile return data")
    labels = sorted(q_returns.keys(), key=lambda x: (len(x), x))
    values = [q_returns[k] for k in labels]
    colors = [COLOR_PROFIT_LIGHT if v >= 0 else COLOR_LOSS for v in values]
    fig = go.Figure(
        data=go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.4f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.4f}",
        )
    )
    fig.add_vline(x=0, line={"color": COLOR_NEUTRAL, "width": 1})
    _apply_layout(fig, title="Mean Return by Quantile")
    fig.update_xaxes(title_text="Mean Return", tickformat=".2%")
    fig.update_yaxes(title_text="")
    return fig


# === 新增：月度 IC 热力图（从 Series 聚合）===


def plot_ic_monthly_heatmap(ic_series: pd.Series) -> go.Figure:
    if ic_series is None or ic_series.empty:
        return _empty_figure("No IC data for heatmap")
    df = pd.DataFrame({"ic": ic_series.dropna()})
    df["year"] = df.index.year
    df["month"] = df.index.month
    try:
        piv = df.pivot_table(values="ic", index="year", columns="month", aggfunc="mean")
    except Exception:
        return _empty_figure("Cannot pivot IC data")
    if piv.empty or piv.shape[0] < 1:
        return _empty_figure("Not enough monthly IC data")
    fig = go.Figure(
        data=go.Heatmap(
            z=piv.values,
            x=[f"{m:02d}" for m in piv.columns],
            y=piv.index.astype(str),
            colorscale="RdYlGn",
            zmid=0,
            text=np.round(piv.values, 4),
            texttemplate="%{text}",
            textfont={"size": FONT_TICK_SIZE},
            hovertemplate="Year=%{y}<br>Month=%{x}<br>IC=%{z:.4f}",
        )
    )
    _apply_layout(fig, title="Monthly IC Heatmap")
    fig.update_xaxes(title_text="Month")
    fig.update_yaxes(title_text="Year")
    return fig


# === 新增：滚动 IC 稳定性 ===


def plot_rolling_ic_stability(rolling_ic: pd.Series) -> go.Figure:
    if rolling_ic is None or rolling_ic.empty or rolling_ic.dropna().empty:
        return _empty_figure("No rolling IC data")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rolling_ic.index,
            y=rolling_ic.values,
            mode="lines",
            name="Rolling IC",
            line={"color": COLOR_PROFIT, "width": 1.5},
            hovertemplate="Date: %{x}<br>IC: %{y:.4f}",
        )
    )
    fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 1})
    fig.add_hline(
        y=rolling_ic.mean(),
        line={"color": COLOR_MEAN_LINE, "width": 1, "dash": "dash"},
        annotation_text=f"Mean={rolling_ic.mean():.4f}",
    )
    _apply_layout(fig, title="Rolling IC Stability")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Rolling IC")
    return fig


# === 新增：Spread 收益时序 ===


def plot_spread_timeseries(spread_series: pd.Series) -> go.Figure:
    if spread_series is None or spread_series.empty or spread_series.dropna().empty:
        return _empty_figure("No spread return data")
    cum = spread_series.cumsum()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cum.index,
            y=cum.values,
            mode="lines",
            name="Cumulative Spread",
            line={"color": COLOR_PROFIT, "width": 1.5},
            fill="tozeroy",
            fillcolor="rgba(0,80,40,0.15)",
            hovertemplate="Date: %{x}<br>Cum Spread: %{y:.4f}",
        )
    )
    fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 1})
    _apply_layout(fig, title="Cumulative Spread (Long-Short)")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Cumulative Spread")
    return fig


# === 新增：回归制度 IC 对比 ===


def plot_regime_ic_bar(market_regime_ic: dict[str, float]) -> go.Figure:
    if market_regime_ic is None or not market_regime_ic:
        return _empty_figure("No regime IC data")
    labels = list(market_regime_ic.keys())
    values = [market_regime_ic[k] for k in labels]
    colors = [COLOR_PROFIT_LIGHT if v >= 0 else COLOR_LOSS for v in values]
    fig = go.Figure(
        data=go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.4f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: IC=%{x:.4f}",
        )
    )
    fig.add_vline(x=0, line={"color": COLOR_NEUTRAL, "width": 1})
    _apply_layout(fig, title="IC by Market Regime")
    fig.update_xaxes(title_text="Mean IC")
    fig.update_yaxes(title_text="Regime")
    return fig


# === 新增：PnL 分布直方图 ===


def plot_pnl_distribution(
    trade_analysis: pd.DataFrame | None = None, pnl_series: pd.Series | None = None
) -> go.Figure:
    if pnl_series is None and trade_analysis is None:
        return _empty_figure("No trade PnL data")
    if pnl_series is not None and not pnl_series.empty:
        data = pnl_series.dropna()
    else:
        return _empty_figure("No PnL trades to display")
    if len(data) < 2:
        return _empty_figure("Too few trades for PnL distribution")
    mean_pnl = data.mean()
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=data.values,
            nbinsx=min(20, len(data)),
            marker_color=COLOR_PROFIT_LIGHT,
            opacity=0.7,
            name="Trade PnL %",
            histnorm="probability density",
            hovertemplate="PnL: %{x:.2%}<br>Density: %{y:.4f}",
        )
    )
    fig.add_vline(x=0, line={"color": COLOR_NEUTRAL, "width": 1.5})
    fig.add_vline(
        x=mean_pnl,
        line={"color": COLOR_MEAN_LINE, "width": 1, "dash": "dash"},
        annotation_text=f"Mean={mean_pnl:.2%}",
    )
    _apply_layout(fig, title="Trade PnL Distribution")
    fig.update_xaxes(title_text="PnL %", tickformat=".0%")
    fig.update_yaxes(title_text="Frequency")
    return fig


# === 新增：每日收益时序 ===


def plot_daily_returns(daily_returns: pd.Series) -> go.Figure:
    if daily_returns is None or daily_returns.empty or daily_returns.dropna().empty:
        return _empty_figure("No daily return data")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_returns.index,
            y=daily_returns.values,
            mode="lines",
            name="Daily Return",
            line={"color": COLOR_PROFIT, "width": 1},
            hovertemplate="Date: %{x}<br>Return: %{y:.4%}",
        )
    )
    fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 1})
    _apply_layout(fig, title="Daily Returns")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Daily Return", tickformat=".2%")
    return fig


# === 新增：滚动夏普 ===


def plot_rolling_sharpe(rolling_sharpe: pd.Series) -> go.Figure:
    if rolling_sharpe is None or rolling_sharpe.empty or rolling_sharpe.dropna().empty:
        return _empty_figure("No rolling Sharpe data")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rolling_sharpe.index,
            y=rolling_sharpe.values,
            mode="lines",
            name="Rolling Sharpe",
            line={"color": COLOR_PROFIT, "width": 1.5},
            hovertemplate="Date: %{x}<br>Sharpe: %{y:.2f}",
        )
    )
    fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 1})
    fig.add_hline(
        y=rolling_sharpe.mean(),
        line={"color": COLOR_MEAN_LINE, "width": 1, "dash": "dash"},
        annotation_text=f"Mean={rolling_sharpe.mean():.2f}",
    )
    _apply_layout(fig, title="Rolling Sharpe Ratio")
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Sharpe")
    return fig
