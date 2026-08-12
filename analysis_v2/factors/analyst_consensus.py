"""分析师一致预期快照的业务筛选。

`data_download/consensus_snapshot.py`（Layer 0）只负责按 symbol 并发拉取
原始 `get_analyst_forecast` 结果、原样落盘（可能每个 symbol 多个年份）。
"取最新年份 + 投影固定字段"是业务规则，不属于下载层，放在这里。
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def _as_int(value: Any) -> int | None:
    """NaN / 非数值 → None。直接 int(NaN) 会抛 ValueError。"""
    try:
        if value is None or pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float:
    try:
        if value is None or pd.isna(value):
            return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def select_latest_forecast(
    forecast: pd.DataFrame, symbol: str, date: str
) -> dict[str, Any] | None:
    """从某只股票的（可能多年份）分析师预测中取最新年份，投影成快照字段。

    Args:
        forecast: `DataSource.get_analyst_forecast(symbol)` 返回的原始
            多年份预测（需要包含 year/eps_mean/eps_min/eps_max/num_analysts 列）
        symbol: 股票代码
        date: 快照日期 YYYY-MM-DD

    Returns:
        投影后的单条记录（symbol/year/eps_mean/eps_min/eps_max/num_analysts/date），
        `forecast` 为空时返回 None。
    """
    if forecast is None or forecast.empty:
        return None
    latest = forecast.sort_values("year", ascending=False).iloc[0]
    return {
        "symbol": symbol,
        "year": _as_int(latest.get("year")),
        "eps_mean": _as_float(latest.get("eps_mean")),
        "eps_min": _as_float(latest.get("eps_min")),
        "eps_max": _as_float(latest.get("eps_max")),
        "num_analysts": _as_int(latest.get("num_analysts")),
        "date": date,
    }
