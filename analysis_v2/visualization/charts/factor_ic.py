"""All IC-related chart functions with dual matplotlib/plotly backends."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _empty_figure(
    engine: str = "plotly", message: str = "No data available"
) -> "go.Figure | plt.Figure":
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
        )
        fig.update_layout(template="plotly_white")
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
        ax.set_title("No Data")
        return fig


def plot_ic_timeseries(
    ic_series: pd.Series,
    rolling_window: int = 20,
    engine: str = "plotly",
    title: str = "IC Time Series",
    figsize: tuple = (12, 5),
) -> "go.Figure | plt.Figure":
    if ic_series is None or ic_series.empty or ic_series.dropna().empty:
        return _empty_figure(engine, "No IC data")

    valid = ic_series.dropna()
    rolling_mean = valid.rolling(rolling_window).mean()
    rolling_std = valid.rolling(rolling_window).std()

    ic_mean = valid.mean()
    ic_std = valid.std()
    ic_ir = ic_mean / ic_std if ic_std != 0 else 0.0
    ic_pos_ratio = (valid > 0).mean()

    if engine == "plotly":
        import plotly.graph_objects as go
        from analysis_v2.visualization.theme import (
            COLOR_PROFIT,
            COLOR_MEAN_LINE,
            COLOR_NEUTRAL,
            FONT_FAMILY,
            FONT_TITLE_SIZE,
            FONT_LEGEND_SIZE,
            FONT_AXIS_TITLE_SIZE,
            FONT_TICK_SIZE,
            MARGIN,
            TEMPLATE,
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=valid.index,
                y=valid.values,
                mode="lines",
                name="Daily IC",
                line={"width": 0.8, "color": COLOR_PROFIT},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=rolling_mean.index,
                y=rolling_mean.values,
                mode="lines",
                name=f"{rolling_window}d Rolling Mean",
                line={"width": 1.2, "dash": "dash", "color": COLOR_MEAN_LINE},
            )
        )
        upper = rolling_mean + rolling_std
        lower = rolling_mean - rolling_std
        fig.add_trace(
            go.Scatter(
                x=valid.index.tolist() + valid.index[::-1].tolist(),
                y=upper.values.tolist() + lower.values[::-1].tolist(),
                fill="toself",
                fillcolor="rgba(200,50,50,0.12)",
                line={"width": 0},
                name="±1 Std",
                showlegend=True,
            )
        )
        fig.add_hline(
            y=0,
            line={"color": COLOR_NEUTRAL, "width": 0.7},
            annotation_text="Zero",
        )

        stats_text = (
            f"Mean: {ic_mean:.4f} | IR: {ic_ir:.4f} | "
            f"Pos: {ic_pos_ratio:.2%}"
        )
        fig.update_layout(
            title={
                "text": f"{title}<br><sup>{stats_text}</sup>",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
            legend={"font": {"size": FONT_LEGEND_SIZE}},
            hovermode="x unified",
        )
        fig.update_xaxes(
            title_text="Date",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_text="IC",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(
            valid.index,
            valid.values,
            label="Daily IC",
            color="steelblue",
            linewidth=0.8,
        )
        ax.plot(
            rolling_mean.index,
            rolling_mean.values,
            label=f"{rolling_window}d Rolling Mean",
            color="coral",
            linestyle="--",
            linewidth=1.2,
        )
        ax.fill_between(
            valid.index,
            rolling_mean - rolling_std,
            rolling_mean + rolling_std,
            alpha=0.15,
            color="coral",
            label="±1 Std",
        )
        ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.7)

        ax.set_title(
            f"{title}\nIC Mean: {ic_mean:.4f} | IC IR: {ic_ir:.4f} | "
            f"IC Positive: {ic_pos_ratio:.2%}",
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
    engine: str = "plotly",
    title: str = "IC Decay Curve",
    figsize: tuple = (8, 5),
) -> "go.Figure | plt.Figure":
    if ic_decay is None or not ic_decay:
        return _empty_figure(engine, "No IC decay data")

    periods = sorted(ic_decay.keys())
    values = [ic_decay[p] for p in periods]

    if engine == "plotly":
        import plotly.graph_objects as go
        from analysis_v2.visualization.theme import (
            COLOR_PROFIT_LIGHT,
            COLOR_LOSS,
            COLOR_NEUTRAL,
            FONT_FAMILY,
            FONT_TITLE_SIZE,
            FONT_LEGEND_SIZE,
            FONT_AXIS_TITLE_SIZE,
            FONT_TICK_SIZE,
            MARGIN,
            TEMPLATE,
        )

        colors = [COLOR_PROFIT_LIGHT if v >= 0 else COLOR_LOSS for v in values]
        fig = go.Figure(
            data=go.Bar(
                x=[f"T={p}" for p in periods],
                y=values,
                marker_color=colors,
                text=[f"{v:.4f}" for v in values],
                textposition="outside",
            )
        )
        fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 1})
        fig.update_layout(
            title={"text": title, "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY}},
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
        )
        fig.update_xaxes(
            title_text="Holding Period (Days)",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_text="IC",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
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


def plot_ic_distribution(
    ic_series: pd.Series,
    engine: str = "plotly",
    title: str = "IC Distribution",
    figsize: tuple = (8, 5),
) -> "go.Figure | plt.Figure":
    if ic_series is None or ic_series.empty or ic_series.dropna().empty:
        return _empty_figure(engine, "No IC data")

    valid = ic_series.dropna()
    mean_val = valid.mean()
    std_val = valid.std()
    skewness = valid.skew()
    kurtosis_val = valid.kurtosis()

    if engine == "plotly":
        import plotly.graph_objects as go
        from analysis_v2.visualization.theme import (
            COLOR_PROFIT_LIGHT,
            COLOR_MEAN_LINE,
            COLOR_NEUTRAL,
            FONT_FAMILY,
            FONT_TITLE_SIZE,
            FONT_LEGEND_SIZE,
            FONT_AXIS_TITLE_SIZE,
            FONT_TICK_SIZE,
            MARGIN,
            TEMPLATE,
        )
        from scipy import stats

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=valid.values,
                nbinsx=min(50, len(valid)),
                marker_color=COLOR_PROFIT_LIGHT,
                opacity=0.7,
                name="IC",
                histnorm="probability density",
            )
        )

        kde_x = np.linspace(valid.min(), valid.max(), 200)
        try:
            kde = stats.gaussian_kde(valid)
            kde_y = kde(kde_x)
            fig.add_trace(
                go.Scatter(
                    x=kde_x,
                    y=kde_y,
                    mode="lines",
                    name="KDE",
                    line={"color": COLOR_MEAN_LINE, "width": 2},
                )
            )
        except Exception:
            pass

        fig.add_vline(
            x=mean_val,
            line={"color": COLOR_MEAN_LINE, "width": 1.2, "dash": "dash"},
            annotation_text=f"Mean={mean_val:.4f}",
        )
        fig.add_vline(x=0, line={"color": COLOR_NEUTRAL, "width": 0.8})

        stats_text = f"Mean={mean_val:.4f} | Std={std_val:.4f} | Skew={skewness:.4f} | Kurt={kurtosis_val:.4f}"
        fig.update_layout(
            title={
                "text": f"{title}<br><sup>{stats_text}</sup>",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
        )
        fig.update_xaxes(
            title_text="IC",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_text="Density",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy import stats

        fig, ax = plt.subplots(figsize=figsize)

        ax.hist(
            valid,
            bins=50,
            density=True,
            alpha=0.6,
            color="#3498db",
            edgecolor="white",
            linewidth=0.5,
        )

        mu, sigma = mean_val, std_val
        x = np.linspace(valid.min(), valid.max(), 200)
        ax.plot(
            x,
            stats.norm.pdf(x, mu, sigma),
            color="#e74c3c",
            linewidth=2,
            label="Fitted Normal",
        )

        ax.axvline(mu, color="#e74c3c", linestyle="--", linewidth=1.2, label=f"Mean: {mu:.4f}")
        ax.axvline(0, color="gray", linestyle="-", linewidth=0.8, label="Zero")

        ax.set_title(
            f"{title}\nSkewness: {skewness:.4f} | Kurtosis: {kurtosis_val:.4f}",
            fontsize=11,
        )
        ax.set_xlabel("IC")
        ax.set_ylabel("Density")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig


def plot_ic_heatmap(
    monthly_ic: pd.DataFrame,
    engine: str = "plotly",
    title: str = "Monthly IC Heatmap",
    figsize: tuple = (10, 6),
) -> "go.Figure | plt.Figure":
    if monthly_ic is None or monthly_ic.empty:
        return _empty_figure(engine, "No monthly IC data")

    if engine == "plotly":
        import plotly.graph_objects as go
        from analysis_v2.visualization.theme import (
            HEATMAP_COLORSCALE,
            FONT_FAMILY,
            FONT_TITLE_SIZE,
            FONT_LEGEND_SIZE,
            FONT_AXIS_TITLE_SIZE,
            FONT_TICK_SIZE,
            MARGIN,
            TEMPLATE,
        )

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
            )
        )
        fig.update_layout(
            title={"text": title, "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY}},
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
        )
        fig.update_xaxes(
            title_text="Month",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_text="Year",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        data = monthly_ic.values
        im = ax.imshow(data, cmap="RdYlGn", vmin=-max(abs(data.min()), abs(data.max())), vmax=max(abs(data.min()), abs(data.max())), aspect="equal")

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("IC", fontsize=10)

        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                color = "white" if abs(val) > abs(data).max() * 0.6 else "black"
                ax.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=8, color=color)

        ax.set_xticks(range(len(monthly_ic.columns)))
        ax.set_yticks(range(len(monthly_ic.index)))
        ax.set_xticklabels(monthly_ic.columns.astype(str), fontsize=9)
        ax.set_yticklabels(monthly_ic.index.astype(str), fontsize=9)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Month")
        ax.set_ylabel("Year")
        fig.tight_layout()
        return fig


def plot_ic_qq(
    ic_values: pd.Series | np.ndarray,
    engine: str = "plotly",
    title: str = "IC Q-Q Plot",
    figsize: tuple = (8, 6),
) -> "go.Figure | plt.Figure":
    if ic_values is None:
        return _empty_figure(engine, "No IC data")

    values = np.asarray(ic_values).ravel()
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return _empty_figure(engine, "No valid IC data")

    mu, sigma = values.mean(), values.std()

    if engine == "plotly":
        import plotly.graph_objects as go
        from analysis_v2.visualization.theme import (
            COLOR_PROFIT,
            COLOR_MEAN_LINE,
            FONT_FAMILY,
            FONT_TITLE_SIZE,
            FONT_LEGEND_SIZE,
            FONT_AXIS_TITLE_SIZE,
            FONT_TICK_SIZE,
            MARGIN,
            TEMPLATE,
        )
        from scipy import stats

        theoretical = np.sort(np.random.normal(mu, sigma, len(values)))
        sample = np.sort(values)

        slope, intercept, r_value, _, _ = stats.linregress(theoretical, sample)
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

        stats_text = f"\u03bc={mu:.4f}, \u03c3={sigma:.4f}"
        fig.update_layout(
            title={
                "text": f"{title}<br><sup>{stats_text}</sup>",
                "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY},
            },
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
        )
        fig.update_xaxes(
            title_text="Theoretical Quantiles",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_text="Sample Quantiles",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy import stats

        fig, ax = plt.subplots(figsize=figsize)
        slope, intercept, r_value, _, _ = stats.probplot(values, dist="norm", plot=ax)
        ax.get_lines()[0].set_markerfacecolor("#3498db")
        ax.get_lines()[0].set_markeredgecolor("#3498db")
        ax.get_lines()[0].set_alpha(0.6)
        if len(ax.get_lines()) > 1:
            ax.get_lines()[1].set_color("#e74c3c")
            ax.get_lines()[1].set_linewidth(1.5)

        ax.set_title(f"{title}\nR\u00b2={r_value**2:.4f} | \u03bc={mu:.4f}, \u03c3={sigma:.4f}", fontsize=11)
        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Sample Quantiles")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig


def plot_ic_autocorrelation(
    factor_ranks: pd.DataFrame,
    max_lag: int = 20,
    engine: str = "plotly",
    title: str = "Factor Rank Autocorrelation",
    figsize: tuple = (10, 5),
) -> "go.Figure | plt.Figure":
    if factor_ranks is None or factor_ranks.empty:
        return _empty_figure(engine, "No factor rank data")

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
        return _empty_figure(engine, "Insufficient data for autocorrelation")

    acf_mean = np.mean(acf_list, axis=0)
    acf_std = np.std(acf_list, axis=0)
    lags = list(range(1, max_lag + 1))
    ci = 1.96 / np.sqrt(max(len(factor_ranks), 1))

    if engine == "plotly":
        import plotly.graph_objects as go
        from analysis_v2.visualization.theme import (
            COLOR_PROFIT,
            COLOR_PROFIT_LIGHT,
            COLOR_NEUTRAL,
            FONT_FAMILY,
            FONT_TITLE_SIZE,
            FONT_LEGEND_SIZE,
            FONT_AXIS_TITLE_SIZE,
            FONT_TICK_SIZE,
            MARGIN,
            TEMPLATE,
        )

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
        fig.add_hline(
            y=ci,
            line={"color": COLOR_NEUTRAL, "width": 1, "dash": "dash"},
            annotation_text="95% CI",
        )
        fig.add_hline(y=-ci, line={"color": COLOR_NEUTRAL, "width": 1, "dash": "dash"})

        fig.update_layout(
            title={"text": title, "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY}},
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
        )
        fig.update_xaxes(
            title_text="Lag",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_text="Autocorrelation",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        ax.bar(lags, acf_mean, width=0.6, color="#3498db", edgecolor="gray", linewidth=0.5)
        ax.errorbar(
            lags, acf_mean, yerr=acf_std, fmt="none", ecolor="#2ecc71", capsize=2, alpha=0.6
        )
        ax.axhline(y=ci, color="gray", linestyle="--", linewidth=0.8, label="95% CI")
        ax.axhline(y=-ci, color="gray", linestyle="--", linewidth=0.8)
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)

        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Lag")
        ax.set_ylabel("Autocorrelation")
        ax.set_xticks(lags)
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        return fig


def plot_rolling_ic_stability(
    rolling_ic: pd.Series,
    engine: str = "plotly",
    title: str = "Rolling IC Stability",
    figsize: tuple = (12, 5),
) -> "go.Figure | plt.Figure":
    if rolling_ic is None or rolling_ic.empty or rolling_ic.dropna().empty:
        return _empty_figure(engine, "No rolling IC data")

    valid = rolling_ic.dropna()
    mean_val = valid.mean()

    if engine == "plotly":
        import plotly.graph_objects as go
        from analysis_v2.visualization.theme import (
            COLOR_PROFIT,
            COLOR_MEAN_LINE,
            COLOR_NEUTRAL,
            FONT_FAMILY,
            FONT_TITLE_SIZE,
            FONT_LEGEND_SIZE,
            FONT_AXIS_TITLE_SIZE,
            FONT_TICK_SIZE,
            MARGIN,
            TEMPLATE,
        )

        pos_mask = valid >= 0
        neg_mask = valid < 0

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=valid.index,
                y=valid.values,
                mode="lines",
                name="Rolling IC",
                line={"color": COLOR_PROFIT, "width": 1.5},
                fill="tozeroy",
                fillcolor="rgba(0,80,40,0.15)",
            )
        )

        fig.add_hline(
            y=mean_val,
            line={"color": COLOR_MEAN_LINE, "width": 1, "dash": "dash"},
            annotation_text=f"Mean={mean_val:.4f}",
        )
        fig.add_hline(y=0, line={"color": COLOR_NEUTRAL, "width": 1})

        fig.update_layout(
            title={"text": title, "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY}},
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
        )
        fig.update_xaxes(
            title_text="Date",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_text="Rolling IC",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(valid.index, valid.values, label="Rolling IC", color="steelblue", linewidth=1.2)

        pos = valid.where(valid >= 0, 0)
        neg = valid.where(valid < 0, 0)
        ax.fill_between(valid.index, 0, pos, alpha=0.2, color="#2ecc71", label="Positive")
        ax.fill_between(valid.index, 0, neg, alpha=0.2, color="#e74c3c", label="Negative")

        ax.axhline(y=mean_val, color="coral", linestyle="--", linewidth=1.2, label=f"Mean: {mean_val:.4f}")
        ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.7)

        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Date")
        ax.set_ylabel("Rolling IC")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig


def plot_ic_cumulative(
    ic_df: pd.DataFrame,
    engine: str = "plotly",
    title: str = "Cumulative IC",
    figsize: tuple = (12, 5),
) -> "go.Figure | plt.Figure":
    if ic_df is None or ic_df.empty:
        return _empty_figure(engine, "No IC data")

    if engine == "plotly":
        import plotly.graph_objects as go
        from analysis_v2.visualization.theme import (
            FONT_FAMILY,
            FONT_TITLE_SIZE,
            FONT_LEGEND_SIZE,
            FONT_AXIS_TITLE_SIZE,
            FONT_TICK_SIZE,
            MARGIN,
            TEMPLATE,
        )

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

        fig.update_layout(
            title={"text": title, "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY}},
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
        )
        fig.update_xaxes(
            title_text="Date",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_text="Cumulative IC",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        colors = plt.cm.tab10(np.linspace(0, 1, len(ic_df.columns)))

        for col, color in zip(ic_df.columns, colors):
            cum = ic_df[col].cumsum()
            horizon = int(col) if isinstance(col, (int, float)) else str(col)
            ax.plot(cum.index, cum.values, label=f"T={horizon}", color=color, linewidth=1.5)

        ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.7)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative IC")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig


def plot_ic_stats_heatmap(
    ic_stats: pd.DataFrame,
    engine: str = "plotly",
    title: str = "IC Statistics by Horizon",
    figsize: tuple = (10, 6),
) -> "go.Figure | plt.Figure":
    if ic_stats is None or ic_stats.empty:
        return _empty_figure(engine, "No IC statistics data")

    if engine == "plotly":
        import plotly.graph_objects as go
        from analysis_v2.visualization.theme import (
            HEATMAP_COLORSCALE,
            FONT_FAMILY,
            FONT_TITLE_SIZE,
            FONT_LEGEND_SIZE,
            FONT_AXIS_TITLE_SIZE,
            FONT_TICK_SIZE,
            MARGIN,
            TEMPLATE,
        )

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
            )
        )
        fig.update_layout(
            title={"text": title, "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY}},
            font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
            margin=MARGIN,
            template=TEMPLATE,
        )
        fig.update_xaxes(
            title_text="Horizon",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        fig.update_yaxes(
            title_text="Statistic",
            title_font={"size": FONT_AXIS_TITLE_SIZE},
            tickfont={"size": FONT_TICK_SIZE},
        )
        return fig
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        data = ic_stats.values
        v_abs_max = max(abs(data.min()), abs(data.max()))
        im = ax.imshow(data, cmap="RdYlGn", vmin=-v_abs_max, vmax=v_abs_max, aspect="equal")

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Value", fontsize=10)

        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                color = "white" if abs(val) > v_abs_max * 0.6 else "black"
                ax.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=8, color=color)

        ax.set_xticks(range(len(ic_stats.columns)))
        ax.set_yticks(range(len(ic_stats.index)))
        ax.set_xticklabels(ic_stats.columns.astype(str), rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(ic_stats.index.astype(str), fontsize=9)
        ax.set_title(title, fontsize=12)
        fig.tight_layout()
        return fig
