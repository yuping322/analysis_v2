"""
Cross-sectional snapshot diagnostic tool.

对标 AlphaPurify FactorAnalyzer.trace():
给定一个日期，展示该日期附近所有 quantile 分档的内部细节。

报告布局 (每 quantile 一行，每行 3 列):
├── 面板 A: 权重-收益散点图 — 每支股票 (weight, return)
├── 面板 B: 收益贡献柱状图 — weight * return 按股票排序
└── 面板 C: 换仓权重哑铃 (rebalance 日) 或占位
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Color constants ────────────────────────────────────────────────────
COLOR_PROFIT = "#006B3E"
COLOR_LOSS = "#B32424"
COLOR_NEUTRAL = "#CCCCCC"


@dataclass
class TraceResult:
    """trace_snapshot 的返回值"""

    figure: go.Figure
    quantile_returns: pd.DataFrame  # quantile × date mean return
    top_holdings: dict[int, list[tuple[str, float]]] = field(default_factory=dict)


def _compute_quantile_bins(
    factor_values: pd.Series,
    n_quantiles: int = 5,
) -> pd.Series:
    """cross-sectional 分档，等分位，返回 1..n 标签"""
    if factor_values.empty or factor_values.dropna().empty:
        return pd.Series(dtype=float)
    valid = factor_values.dropna()
    ranks = valid.rank(method="average")
    n = len(valid)
    bin_size = n / n_quantiles
    bins = ((ranks - 1) // bin_size).clip(0, n_quantiles - 1).astype(int) + 1
    return bins.reindex(factor_values.index, fill_value=np.nan)


def _compute_forward_returns(
    price_panel: pd.DataFrame,
    date: str,
    holding_period: int = 5,
) -> pd.Series:
    """计算指定日期后 holding_period 天的 forward return"""
    dates = price_panel.index
    if date not in dates:
        return pd.Series(dtype=float)
    loc = dates.get_loc(date)
    end_loc = loc + holding_period
    if end_loc >= len(dates):
        return pd.Series(dtype=float)
    return price_panel.iloc[end_loc] / price_panel.loc[date] - 1.0


def _compute_weights(
    factor_values: pd.Series,
    bins: pd.Series,
    position: str = "l",
) -> dict[int, pd.Series]:
    """等权分配，同一 bin 内 1/n"""
    weights: dict[int, pd.Series] = {}
    unique_bins = sorted(bins.dropna().unique().astype(int))
    if not unique_bins:
        return weights
    for b_raw in unique_bins:
        b = int(b_raw)
        mask = bins == b
        members = factor_values[mask]
        n = len(members)
        if n == 0:
            continue
        w = pd.Series(1.0 / n, index=members.index)
        if position == "s" and b == unique_bins[0]:
            w = -w
        weights[b] = w
    return weights


def _build_weight_return_scatter(
    weights: pd.Series,
    returns: pd.Series,
    bin_label: int,
) -> go.Figure:
    """面板 A: 权重-收益散点图"""
    common = weights.index.intersection(returns.dropna().index)
    w = weights[common]
    r = returns[common]
    if w.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data", showarrow=False, x=0.5, y=0.5)
        fig.update_layout(xaxis_title="Weight", yaxis_title="Return")
        return fig

    colors = [COLOR_PROFIT if v >= 0 else COLOR_LOSS for v in r.values]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=w.values,
            y=r.values,
            mode="markers",
            marker={"color": colors, "size": 6},
            text=common.tolist(),
            hovertemplate="%{text}<br>Weight: %{x:.4f}<br>Return: %{y:.4%}<extra></extra>",
            name=f"Bin {bin_label}",
        )
    )
    fig.add_hline(y=0, line_color=COLOR_NEUTRAL, line_width=0.5)
    fig.update_layout(
        xaxis_title="Weight",
        yaxis_title="Return",
        margin={"l": 30, "r": 10, "t": 20, "b": 30},
        height=200,
        showlegend=False,
    )
    return fig


def _build_contribution_bar(
    weights: pd.Series,
    returns: pd.Series,
    bin_label: int,
    top_n: int = 20,
) -> go.Figure:
    """面板 B: 收益贡献水平柱状图"""
    common = weights.index.intersection(returns.dropna().index)
    w = weights[common]
    r = returns[common]
    if w.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data", showarrow=False, x=0.5, y=0.5)
        return fig

    contribution = w * r
    contribution = contribution.sort_values()
    if len(contribution) > top_n * 2:
        top = contribution.tail(top_n)
        bottom = contribution.head(top_n)
        plot_data = pd.concat([bottom, top])
    else:
        plot_data = contribution

    symbols = plot_data.index.tolist()
    vals = plot_data.values
    colors = [COLOR_PROFIT if v >= 0 else COLOR_LOSS for v in vals]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=vals,
            y=symbols,
            orientation="h",
            marker={"color": colors},
            hovertemplate="%{y}<br>Contrib: %{x:.6f}<extra></extra>",
            name=f"Bin {bin_label}",
        )
    )
    fig.add_vline(x=0, line_color=COLOR_NEUTRAL, line_width=0.5)
    fig.update_layout(
        xaxis_title="Contribution (w × r)",
        margin={"l": 80, "r": 10, "t": 20, "b": 30},
        height=200,
        showlegend=False,
    )
    return fig


def _build_dumbbell(
    old_weights: pd.Series | None,
    new_weights: pd.Series | None,
) -> go.Figure:
    """面板 C: 换仓权重哑铃图"""
    fig = go.Figure()
    if old_weights is None or new_weights is None:
        fig.add_annotation(
            text="Non-rebalance date",
            showarrow=False,
            x=0.5,
            y=0.5,
            font={"color": COLOR_NEUTRAL},
        )
        fig.update_layout(
            xaxis_title="Weight",
            margin={"l": 30, "r": 10, "t": 20, "b": 30},
            height=200,
        )
        return fig

    all_symbols = list(set(old_weights.index) | set(new_weights.index))
    if not all_symbols:
        fig.add_annotation(text="No data", showarrow=False, x=0.5, y=0.5)
        return fig

    for sym in all_symbols:
        ow = old_weights.get(sym, 0)
        nw = new_weights.get(sym, 0)
        if ow == 0 and nw == 0:
            continue
        fig.add_trace(
            go.Scatter(
                x=[ow, nw],
                y=[sym, sym],
                mode="lines+markers",
                line={"color": COLOR_NEUTRAL, "width": 1},
                marker={
                    "size": 6,
                    "color": [
                        COLOR_NEUTRAL,
                        COLOR_PROFIT if nw > 0 else COLOR_LOSS,
                    ],
                },
                showlegend=False,
                hovertemplate="%{y}<br>Old: %{x[0]:.4f}<br>New: %{x[1]:.4f}<extra></extra>",
            )
        )
    fig.add_vline(x=0, line_color=COLOR_NEUTRAL, line_width=0.5)
    fig.update_layout(
        xaxis_title="Weight",
        margin={"l": 80, "r": 10, "t": 20, "b": 30},
        height=200,
    )
    return fig


def _collect_trace_data(  # noqa: PLR0913
    factor_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    window_dates: pd.Index,
    date: str,
    n_quantiles: int,
    position: str,
    holding_period: int,
) -> tuple[
    dict[int, list[float]],
    set[int],
    dict[int, list[tuple[str, float]]],
    dict[int, pd.Series] | None,
]:
    """Collect quantile returns, bins, top holdings, and rebalance weights across the window."""
    quantile_returns_data: dict[int, list[float]] = {}
    all_bins_set: set[int] = set()
    top_holdings: dict[int, list[tuple[str, float]]] = {}
    rebalance_weights: dict[int, pd.Series] | None = None

    for dt in window_dates:
        dt_str = str(dt.date()) if hasattr(dt, "date") else str(dt)
        fvals = factor_panel.loc[dt].dropna()
        if fvals.empty:
            continue

        bins = _compute_quantile_bins(fvals, n_quantiles)
        forward_ret = _compute_forward_returns(price_panel, dt_str, holding_period)
        weights = _compute_weights(fvals, bins, position=position)

        for b, w in weights.items():
            all_bins_set.add(b)
            if b not in quantile_returns_data:
                quantile_returns_data[b] = []
            fr = forward_ret.reindex(w.index)
            mean_ret = fr.mean()
            quantile_returns_data[b].append(mean_ret if pd.notna(mean_ret) else 0.0)

            if dt_str == date and b not in top_holdings:
                contrib = w * fr
                contrib = contrib.dropna().sort_values(ascending=False)
                top_holdings[b] = [
                    (sym, float(val)) for sym, val in contrib.head(10).items()
                ]

        if dt == window_dates[0]:
            rebalance_weights = weights

    return quantile_returns_data, all_bins_set, top_holdings, rebalance_weights


def _build_quantile_returns_df(
    quantile_returns_data: dict[int, list[float]],
    all_bins: list[int],
    window_dates: pd.Index,
) -> pd.DataFrame:
    """Build quantile returns DataFrame from collected data."""
    qr_dict: dict[str, list[float]] = {}
    for b in all_bins:
        vals = quantile_returns_data.get(b, [])
        qr_dict[f"Q{b}"] = vals
    max_len = max(len(v) for v in qr_dict.values()) if qr_dict else 0
    qr_index = [str(d.date()) if hasattr(d, "date") else str(d) for d in window_dates]
    qr_index = qr_index[:max_len] if max_len else []
    # Pad all lists to same length to avoid "Length of values does not match length of index"
    for k, v in qr_dict.items():
        if len(v) < len(qr_index):
            qr_dict[k] = v + [float("nan")] * (len(qr_index) - len(v))
    return pd.DataFrame(qr_dict, index=qr_index or None)


def _build_subplot_figure(  # noqa: PLR0913
    all_bins: list[int],
    factor_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    date: str,
    n_quantiles: int,
    position: str,
    holding_period: int,
    rebalance_weights: dict[int, pd.Series] | None,
) -> go.Figure:
    """Build the multi-panel Plotly figure."""
    n_rows = len(all_bins)
    sub_titles = []
    for b in all_bins:
        sub_titles.append(f"Bin {b} — Scatter")
        sub_titles.append(f"Bin {b} — Contribution")
        sub_titles.append(f"Bin {b} — Turnover")
    fig = make_subplots(
        rows=n_rows,
        cols=3,
        subplot_titles=sub_titles,
        horizontal_spacing=0.05,
        vertical_spacing=0.08,
    )

    for i, b in enumerate(all_bins, start=1):
        fvals = factor_panel.loc[date].dropna()
        bins = _compute_quantile_bins(fvals, n_quantiles)
        forward_ret = _compute_forward_returns(price_panel, str(date), holding_period)
        weights = _compute_weights(fvals, bins, position=position)
        w = weights.get(b, pd.Series(dtype=float))
        fr = forward_ret.reindex(w.index)

        for trace in _build_weight_return_scatter(w, fr, b).data:
            fig.add_trace(trace, row=i, col=1)
        for trace in _build_contribution_bar(w, fr, b).data:
            fig.add_trace(trace, row=i, col=2)
        old_w = rebalance_weights.get(b) if rebalance_weights else None
        for trace in _build_dumbbell(old_w, w).data:
            fig.add_trace(trace, row=i, col=3)

    fig.update_layout(
        height=220 * n_rows,
        title_text=f"Trace Snapshot — {date}",
        showlegend=False,
    )
    return fig


def trace_snapshot(  # noqa: PLR0913
    factor_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    date: str,
    n_quantiles: int = 5,
    position: str = "l",
    window: int = 3,
    holding_period: int = 5,
) -> TraceResult:
    """
    指定日期的 Cross-sectional 快照诊断。

    1. 对目标日期及其前后 window 天的因子值 cross-sectionally 分 quantile
    2. 对每个 quantile 内的持仓计算 forward return、权重贡献
    3. 生成 Plotly figure:
       每 quantile 一行，每行 3 面板:
        - 左: 散点图 (weight, return)，hover= symbol
        - 中: 收益贡献水平柱状图 (排序后)
        - 右: 权重哑铃图 (仅 rebalance 日)

    使用场景:
    - 因子某天异常回撤，快速定位哪些持仓导致的
    - 验证 rebalance 日的换手是否合理
    - 检查是否有单一股票主导组合收益
    """
    if date not in factor_panel.index or date not in price_panel.index:
        return TraceResult(
            figure=_empty_figure(),
            quantile_returns=pd.DataFrame(),
            top_holdings={},
        )

    all_dates = factor_panel.index.sort_values()
    target_loc = all_dates.get_loc(date)
    start_loc = max(0, target_loc - window)
    end_loc = min(len(all_dates), target_loc + window + 1)
    window_dates = all_dates[start_loc:end_loc]

    qr_data, bins_set, top_holdings, rebalance_weights = _collect_trace_data(
        factor_panel,
        price_panel,
        window_dates,
        str(date),
        n_quantiles,
        position,
        holding_period,
    )

    if not bins_set:
        return TraceResult(
            figure=_empty_figure(),
            quantile_returns=pd.DataFrame(),
            top_holdings={},
        )

    all_bins = sorted(bins_set)
    quantile_returns_df = _build_quantile_returns_df(qr_data, all_bins, window_dates)
    fig = _build_subplot_figure(
        all_bins,
        factor_panel,
        price_panel,
        str(date),
        n_quantiles,
        position,
        holding_period,
        rebalance_weights,
    )

    return TraceResult(
        figure=fig,
        quantile_returns=quantile_returns_df,
        top_holdings=top_holdings,
    )


def _empty_figure() -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text="No data available",
        showarrow=False,
        x=0.5,
        y=0.5,
    )
    return fig
