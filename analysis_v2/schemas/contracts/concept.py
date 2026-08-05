"""ConceptMixin 的 TableDef/OperationDef 契约（由 mixin_schema_unification 迁移生成）。"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from analysis_v2.schemas.base import OperationDef, RetrySpec, SyncSpec, TableDef

if TYPE_CHECKING:
    import pandas as pd

_TODAY_NAIVE = datetime.now().strftime("%Y-%m-%d")


def _fill_name_history_old_name(df: pd.DataFrame) -> pd.DataFrame:
    """补算缺失的 old_name（不覆盖已有值）。

    Tushare pro.namechange() 每行只给"变更后生效的名称"（new_name）+
    生效日期，old_name 要靠同一 symbol 按 effective_date 排序后取上一行的
    new_name（错位一位）。AKShare 新浪回退路径
    （sources/_akshare_concept.py::_fetch_name_history）已经在 Source 里
    直接配对好 old_name/new_name（数据形态本身就是连续名称序列，没有
    "从原始列改名"这一步可做，不是跨行派生），这里的 transform 只补
    Tushare 路径留空的行，不会覆盖 AKShare 路径已经填好的值。data_v2 专用
    （TableDef.transform），延迟 import pandas 保持 schemas 包零依赖。
    """
    if df.empty or "old_name" not in df.columns or "new_name" not in df.columns:
        return df
    df = df.sort_values(["symbol", "effective_date"]).copy()
    missing = df["old_name"].isna()
    if missing.any():
        prev_name = df.groupby("symbol")["new_name"].shift(1)
        df.loc[missing, "old_name"] = prev_name[missing]
    return df


TABLES = [
    TableDef(
        name="concept_list",
        schema={
            "concept_code": "string",
            "concept_name": "string",
            "stock_count": "int64",
            "source": "string",
            "fetch_date": "date",
            "_source": "string",
        },
        primary_key=["concept_code", "fetch_date"],
        partition_by="fetch_date",
        sync=(
            SyncSpec(
                plan="concepts", stage=1, symbols=None, start=_TODAY_NAIVE, workers=1
            ),
        ),
        route_category="industry",
        ttl_hours=720,
        storage_layer="meta",
        frequency="none",
        custom_storage=True,
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
    ),
    TableDef(
        name="concept_member",
        schema={
            "concept_code": "string",
            "symbol": "string",
            "include_date": "date",
            "fetch_date": "date",
        },
        primary_key=["concept_code", "symbol", "fetch_date"],
        partition_by="fetch_date",
        sync=(
            SyncSpec(
                plan="static", stage=1, symbols=None, start="2020-01-01", workers=1
            ),
        ),
        route_category="industry",
        ttl_hours=720,
        storage_layer="meta",
        frequency="none",
        custom_storage=True,
        provider_method="get_concept_constituents",
    ),
    TableDef(
        name="name_history",
        schema={
            "symbol": "string",
            "effective_date": "date",
            "old_name": "string",
            "new_name": "string",
            "change_reason": "string",
            "_source": "string",
        },
        primary_key=["symbol", "effective_date"],
        partition_by="effective_date",
        route_category="auxiliary",
        ttl_hours=720,
        storage_layer="meta",
        frequency="none",
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
        transform=_fill_name_history_old_name,
    ),
    TableDef(
        name="st_history",
        schema={
            "symbol": "string",
            "date": "date",
            "st_type": "string",
            "is_st": "bool",
            "_source": "string",
        },
        primary_key=["symbol", "date"],
        route_category="auxiliary",
        result_type="list",
        ttl_hours=720,
        storage_layer="meta",
        frequency="none",
        custom_storage=True,
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
        provider_method="get_st_stocks",
    ),
]

OPERATIONS = [
    OperationDef(
        method="get_stock_industry",
        route_category="auxiliary",
        result_type="dict",
        skip_cache=False,
    ),
]
