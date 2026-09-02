"""新闻事件域的例外——`get_industry_news_sentiment`/`get_concept_sentiment`
按 industry/concept 语义列过滤，照抄旧 `data/storage.py` 对应方法的语义而
不是依赖通用 default reader 的 entity 过滤（P5 读取切换，2026-08-06）。

2026-09-02 补记：这两张表的 `TableDef.storage_entity_col` 曾经是历史遗留
默认值 `"symbol"`，与两张表实际列（无 symbol，实体是 industry/concept）
不符（见 docs/design/table_contract_dispatch_consolidation_20260902.md
B3）；已在 schemas/contracts/news_event.py 改成 `None`。这里的覆盖继续
保留——不是因为 entity 过滤需要它了，是因为通用 `_default_reader` 的排序
去重方向（升序 + 按主键去重）跟这里的 `order_by=["date DESC"]`（不去重）
不同，删掉覆盖会改变返回顺序，留给后续单独裁决。

`get_interactive_qa`/`get_news_data`/`get_policy_news`/`get_realtime_hot`/
`get_realtime_news`/`get_market_anomalies`/`get_new_high_low_stat` 不在这
里：这几个在旧栈里就没有本地表可读，`schemas/contracts/*.py` 里声明的是
`OperationDef` 不是 `TableDef`，由 `View` 通用转发（见
`mixin.py::_operation_live_reader`），不需要每个手写一个 mixin 方法。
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
        return _read_sentiment_table(
            self, "industry_news_sentiment", "industry", industry, start_date, end_date
        )

    def get_concept_sentiment(
        self: Any,
        concept: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        return _read_sentiment_table(
            self, "concept_sentiment", "concept", concept, start_date, end_date
        )


def _read_sentiment_table(
    view: Any,
    table_name: str,
    filter_col: str,
    filter_value: str | None,
    start_date: str | None,
    end_date: str | None,
) -> pd.DataFrame:
    import pandas as pd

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
