"""唯一的 "fetch → compare → 汇总" 流水线。

在此之前，同一套"按 symbol 循环 fetch_from_sources + compare_sources"逻辑
在 `scoring_rules.score_accuracy` / `validation.run_daily_validation` /
`compare.run_compare` / `spot_check.spot_check_daily` 等处各自实现了一份，
kwargs 拼法各写各的。这里统一成一个函数，四处改薄包装调用它。

kwargs 拼法保留各调用点原有的"只传自己要的参数"行为：`start_date` /
`count` / `adjust` 缺省为 `None` 时不会出现在传给 `fetch_from_sources` 的
kwargs 里，与旧代码里各别省略这些参数时的效果一致（下游方法签名本身默认值
也是 `None`）。
"""

from __future__ import annotations

import logging
from typing import Any

from .comparator import ALL_CONFIGS, ComparisonSummary, compare_sources
from .source_registry import registry
from .sources import fetch_from_sources

logger = logging.getLogger(__name__)

_STOCK_DAILY_METHOD = "get_stock_daily"
_DATE_RANGE_METHODS = frozenset(
    {
        "get_valuation",
        "get_finance_indicators",
        "get_money_flow",
        "get_index_daily",
    }
)


def _build_kwargs(
    provider_method: str,
    start_date: str | None,
    end_date: str | None,
    count: int | None,
    adjust: str | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if provider_method == _STOCK_DAILY_METHOD:
        if start_date is not None:
            kwargs["start_date"] = start_date
        if end_date is not None:
            kwargs["end_date"] = end_date
        if count is not None:
            kwargs["count"] = count
        if adjust is not None:
            kwargs["adjust"] = adjust
    elif provider_method in _DATE_RANGE_METHODS:
        if start_date is not None:
            kwargs["start_date"] = start_date
        if end_date is not None:
            kwargs["end_date"] = end_date
    elif start_date is not None or end_date is not None or count is not None:
        # `ALL_CONFIGS` 有 10 个 key，上面两个分支只覆盖了 5 个
        # （stock_daily + 4 个 date-range）。剩下的 north_money / margin_trading
        # / industry_daily / dragon_tiger / fund_nav 走到这里——原来直接
        # `return {}`，调用方传的 start_date/end_date **被静默丢掉**，取回来的
        # 是全量或默认区间的数据，然后照常比对、照常出报告，没有任何迹象表明
        # 时间范围没生效。
        #
        # 这条 else 是从 `compare.run_compare` 原样搬过来的（老代码同样是
        # if/elif 没有 else），重构把一个分散的坑固化成了共享的坑。宁可吵。
        logger.warning(
            "run_comparison: 方法 %r 不在已知的参数形状表里（stock_daily / %s），"
            "传入的 start_date=%r end_date=%r count=%r 不会传给数据源——"
            "比对结果的时间范围不是你指定的那个。"
            "要支持它请把方法名加进 comparison_runner 的形状表。",
            provider_method,
            sorted(_DATE_RANGE_METHODS),
            start_date,
            end_date,
            count,
        )
    return kwargs


def run_comparison(
    method: str,
    symbols: list[str],
    sources: list[str] | None = None,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    count: int | None = None,
    adjust: str | None = None,
    per_source_timeout: int = 25,
) -> list[ComparisonSummary]:
    """对 `symbols` 逐个跑多源 fetch + 比对，返回每个 symbol 的 `ComparisonSummary`。

    Args:
        method: `ALL_CONFIGS` 的 key（如 "stock_daily"/"valuation"），不是
            adapter 的方法名。
        symbols: 待比对的标的列表。
        sources: 参与比对的数据源。None 时按 `registry.get_qa_sources(method)`
            选源（保留可用性过滤）。
        start_date/end_date/count/adjust: 传给 `fetch_from_sources` 的可选
            参数，为 None 时不出现在 kwargs 里（等价于旧代码里省略该参数）。
        per_source_timeout: 单源超时秒数，透传给 `fetch_from_sources`。

    Returns:
        与 `symbols` 一一对应的 `ComparisonSummary` 列表。
    """
    config = ALL_CONFIGS[method]()
    resolved_sources = (
        sources if sources is not None else registry.get_qa_sources(method)
    )
    kwargs = _build_kwargs(config.method, start_date, end_date, count, adjust)

    summaries: list[ComparisonSummary] = []
    for sym in symbols:
        fetch_results = fetch_from_sources(
            resolved_sources,
            config.method,
            sym,
            per_source_timeout=per_source_timeout,
            **kwargs,
        )
        summaries.append(compare_sources(fetch_results, config, symbol=sym))
    return summaries
