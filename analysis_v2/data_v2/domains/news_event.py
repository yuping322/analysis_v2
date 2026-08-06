"""新闻事件域的例外——`get_industry_news_sentiment`/`get_concept_sentiment`
按 industry/concept 语义列过滤（`TableDef.storage_entity_col` 为历史遗留的
`symbol`，与这两张表实际列不符，见 schemas/contracts/news_event.py），照抄旧
`data/storage.py` 对应方法的语义而不是依赖通用 default reader 的 entity
过滤（P5 读取切换，2026-08-06）。

`get_interactive_qa`/`get_news_data`/`get_policy_news` 未纳入：这三个在旧栈
里就没有本地表可读，实现是实时代理调用外部数据源（`NewsNowDataSource` 等），
`View` 是只读本地缓存、不联网（用户 2026-08-06 明确决定"不保留联网兜底"），
结构上表达不了，如实排除不强行做。
见 docs/plans/data_v2_migration_plan_20260803.md P5。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin

if TYPE_CHECKING:
    import pandas as pd


class NewsEventDataMixin(DomainMixin):
    """新闻事件域的例外。"""

    def get_industry_news_sentiment(
        self: Any,
        industry: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        return _read_sentiment_table(self, "industry_news_sentiment", "industry", industry, start_date, end_date)

    def get_concept_sentiment(
        self: Any,
        concept: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        return _read_sentiment_table(self, "concept_sentiment", "concept", concept, start_date, end_date)


def _read_sentiment_table(
    view: Any,
    table_name: str,
    filter_col: str,
    filter_value: str | None,
    start_date: str | None,
    end_date: str | None,
) -> pd.DataFrame:
    import pandas as pd  # noqa: PLC0415

    where: dict[str, Any] = {}
    if filter_value:
        where[filter_col] = filter_value
    if end_date:
        where["date"] = (None, end_date)
    if start_date:
        where["date"] = (start_date, end_date) if end_date else (start_date, None)
    try:
        df = view.manager.read(table_name, where=where, order_by=["date DESC"])
    except Exception:
        return pd.DataFrame()
    if df.empty or "date" not in df.columns:
        return df
    return df.set_index(pd.to_datetime(df["date"]))
