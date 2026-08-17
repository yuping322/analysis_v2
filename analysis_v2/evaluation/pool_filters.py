"""
protocol/v1.yaml 的 pool.filters 的可执行实现。

冻结协议要求 ZZ800 PIT 池排除 ST/停牌/涨跌停、剔除上市 <120 交易日的
新股（pool.filters: exclude_st/exclude_suspension/exclude_limit/
min_trading_days），但升级前这套过滤条件在代码里没有任何实现——协议
写了要求，没人真的做（见 docs/design/eval-pipeline-coherence-design.md A5）。

本模块只做"过滤"这一层：输入 date×symbol 的收盘价面板（以及可选的
ST/停牌标记面板），输出把被排除的格子置为 NaN 的同形状面板。涨跌停判定
复用 indicators/price_limit.check_price_limit（协议 A1.1 指定的同一实现，
不重新发明涨跌幅规则）。

ST/停牌目前没有统一的数据接入点，st_flags/suspended_flags 缺失时那两项
过滤直接跳过（不伪造），min_trading_days 和涨跌停只需要收盘价本身即可
计算，因此这两项总是生效。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.indicators.price_limit import check_price_limit

DEFAULT_MIN_TRADING_DAYS = 120


def filter_by_min_trading_days(
    close: pd.DataFrame, min_days: int = DEFAULT_MIN_TRADING_DAYS
) -> pd.DataFrame:
    """剔除每支股票上市不足 min_days 个交易日的观测（新股过滤）。

    按"该股票在此日期之前累计出现过多少个非空交易日"判断，不依赖外部
    上市日期表——用价格面板自身的可得性做代理，这也是协议要求的
    PIT（point-in-time）语义：某日是否满足 120 天资格，只看那天为止
    已经发生的历史。
    """
    if close.empty:
        return close

    has_data = close.notna()
    days_since_first = has_data.cumsum()
    eligible = days_since_first > min_days
    return close.where(eligible)


def filter_by_limit(
    close: pd.DataFrame,
    limit_pcts: dict[str, float] | None = None,
) -> pd.DataFrame:
    """剔除涨跌停当日的观测（复用 indicators.price_limit.check_price_limit）。"""
    if close.empty or len(close) < 2:
        return close

    limit_pcts = limit_pcts or {}
    result = close.copy()
    prev_close = close.iloc[0]
    for i in range(1, len(close)):
        date_close = close.iloc[i]
        limit_up, limit_down = check_price_limit(date_close, prev_close, limit_pcts)
        hit = (limit_up.astype(bool) | limit_down.astype(bool)).reindex(
            close.columns, fill_value=False
        )
        result.iloc[i] = result.iloc[i].where(~hit)
        prev_close = date_close
    return result


def filter_by_flag(close: pd.DataFrame, flags: pd.DataFrame | None) -> pd.DataFrame:
    """按外部布尔标记面板（ST/停牌）剔除观测；flags 缺失时原样返回。"""
    if flags is None or close.empty:
        return close
    aligned = flags.reindex(index=close.index, columns=close.columns).fillna(False)
    return close.where(~aligned.astype(bool))


def apply_pool_filters(
    close: pd.DataFrame,
    protocol: dict[str, Any],
    *,
    st_flags: pd.DataFrame | None = None,
    suspended_flags: pd.DataFrame | None = None,
    limit_pcts: dict[str, float] | None = None,
) -> pd.DataFrame:
    """按 protocol["pool"]["filters"] 依次应用过滤，返回同形状的收盘价面板。"""
    filters = protocol.get("pool", {}).get("filters", {})
    result = close

    if filters.get("min_trading_days"):
        result = filter_by_min_trading_days(result, int(filters["min_trading_days"]))
    if filters.get("exclude_limit"):
        result = filter_by_limit(result, limit_pcts)
    if filters.get("exclude_st"):
        result = filter_by_flag(result, st_flags)
    if filters.get("exclude_suspension"):
        result = filter_by_flag(result, suspended_flags)

    return result
