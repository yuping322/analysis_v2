"""NewsMixin 的 TableDef/OperationDef 契约（由 mixin_schema_unification 迁移生成）。"""

from __future__ import annotations

from analysis_v2.schemas.base import OperationDef, RetrySpec, TableDef

TABLES = [
    # data_v2 没有这张表的 Source 实现：tushare_adapter.py::get_news_sources
    # 只打印警告后返回空表（`logger.warning("get_news_sources not available
    # in Tushare Pro"); return pd.DataFrame()`），是从未真正工作过的桩函数；
    # akshare_adapter.py 里没有对应方法。两个源都没有真实数据可迁，不是没
    # 空做。见 tests/data_v2/test_news_sources.py、
    # docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
    TableDef(
        name="news_sources",
        schema={"source_id": "string", "name": "string", "fetch_date": "date"},
        primary_key=["source_id", "fetch_date"],
        partition_by="fetch_date",
        route_category="news",
        ttl_hours=720,
        storage_layer="meta",
        frequency="none",
        custom_storage=True,
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
    ),
]

OPERATIONS = [
    OperationDef(
        method="get_news_data",
        route_category="news",
        skip_cache=False,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
]
