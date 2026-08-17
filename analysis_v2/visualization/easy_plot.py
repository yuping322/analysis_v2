"""Easy plot — 一步完成 "FactorCache → FactorEval → 出图"。

143 个脚本手写 plt.plot，需要这个薄层来做数据加载 + 计算 + 绘图的桥接。

用法:
    from analysis_v2.visualization.easy_plot import compute_and_plot

    # 因子名 → 自动加载 → 出图
    fig = compute_and_plot("pb_ratio", chart_type="ic_timeseries",
                           start="2026-01-01", end="2026-07-01")

    # 图表类型: ic_timeseries, ic_decay, equity_curve, group_returns, ic_heatmap
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.facade import FactorEval

logger = logging.getLogger(__name__)


def compute_and_plot(
    factor_name_or_panel: str | pd.DataFrame,
    chart_type: str = "ic_timeseries",
    start: str | None = None,
    end: str | None = None,
    engine: str = "plotly",
    **kwargs,
) -> Any:
    """从因子名 → 加载数据 → 计算 → 出图，一步完成。

    Args:
        factor_name_or_panel: 因子名 (str) 或 date×symbol 面板 (DataFrame)
        chart_type: 图表类型
            "ic_timeseries" → IC 时间序列
            "ic_decay" → IC 衰减 (需要 close 数据)
            "equity_curve" → Long-Short 权益曲线
            "group_returns" → 分组收益柱状图
            "ic_heatmap" → 月度 IC 热图
        start, end: 日期范围（因子是 str 时必需）
        engine: "plotly" 或 "matplotlib"
        **kwargs: 传给下层 plot 函数

    Returns:
        plotly Figure 或 matplotlib Figure
    """
    from analysis_v2.visualization.core import FactorVisualizer

    cache = FactorCache()
    eval = FactorEval()

    if isinstance(factor_name_or_panel, str):
        if start is None or end is None:
            msg = "start and end required when factor is a name"
            raise ValueError(msg)
        factor = cache.get(factor_name_or_panel, start, end)
        returns = cache.daily_returns(start, end)
    else:
        factor = factor_name_or_panel
        returns = cache.daily_returns(start, end)

    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    if len(common_dates) == 0 or len(common_symbols) == 0:
        logger.warning("No overlapping data between factor and returns")
        return None

    factor = factor.loc[common_dates, common_symbols]
    returns = returns.loc[common_dates, common_symbols]

    viz = FactorVisualizer(engine=engine)

    if chart_type == "ic_timeseries":
        ic = eval.ic(factor, returns)
        return viz.plot_ic_timeseries(ic, **kwargs)

    if chart_type == "ic_decay":
        close = cache.load_market_panel(start, end)["close"]
        decay = eval.ic_decay(factor, close)
        return viz.plot_ic_decay(decay, **kwargs)

    if chart_type == "equity_curve":
        ls = eval.long_short(factor, returns)
        cum = (1 + ls).cumprod()
        return viz.plot_equity_curve(cum, **kwargs)

    if chart_type == "group_returns":
        grp = eval.group_returns(factor, returns)
        return viz.plot_quantile_returns(grp, **kwargs)

    if chart_type == "ic_heatmap":
        ic = eval.ic(factor, returns)
        monthly = ic.groupby(pd.Grouper(freq="ME")).mean().dropna()
        return viz.plot_ic_heatmap(monthly, **kwargs)

    raise ValueError(f"Unknown chart_type: {chart_type}")
