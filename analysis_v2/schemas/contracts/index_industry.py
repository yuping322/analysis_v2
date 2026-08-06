"""IndexIndustryMixin 的 TableDef/OperationDef 契约（由 mixin_schema_unification 迁移生成）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from analysis_v2.schemas.base import OperationDef, RetrySpec, SyncSpec, TableDef

if TYPE_CHECKING:
    import pandas as pd


def _fill_industry_fetch_date(df: pd.DataFrame) -> pd.DataFrame:
    """补 fetch_date（分区键）。旧 data_download/fetcher.py::_fetch_industry 在
    handler 层用 ``datetime.now().date()`` 注入，不是来自 API 响应本身——
    data_v2 里这类"取数时刻"字段挪到 transform，Source 只做远程调用不掺入
    本地时间。延迟 import pandas：schemas 包本身零依赖。"""
    import pandas as pd  # noqa: PLC0415

    if "fetch_date" in df.columns and df["fetch_date"].notna().all():
        return df
    df = df.copy()
    df["fetch_date"] = pd.Timestamp.now().normalize()
    return df


TABLES = [
    TableDef(
        name="index_components",
        schema={
            "index_code": "string",
            "date": "date",
            "symbol": "string",
            "_source": "string",
        },
        primary_key=["index_code", "date", "symbol"],
        sync=(
            SyncSpec(
                plan="daily", stage=5, symbols="indices", start="2020-01-01", workers=2
            ),
        ),
        route_category="auxiliary",
        result_type="list",
        ttl_hours=720,
        storage_layer="snapshot",
        frequency="none",
        custom_storage=True,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    TableDef(
        name="index_daily",
        schema={
            "index_code": "string",
            "date": "date",
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "volume": "float64",
            "amount": "float64",
            "_source": "string",
        },
        primary_key=["index_code", "date"],
        sync=(
            SyncSpec(
                plan="daily", stage=5, symbols="indices", start="2020-01-01", workers=2
            ),
        ),
        route_category="daily_ohlcv",
        custom_storage=True,
        session_cache_enabled=True,
        timeout=15.0,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    TableDef(
        name="index_minute",
        schema={
            "index_code": "string",
            "date": "date",
            "time": "string",
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "volume": "float64",
            "amount": "float64",
            "avg_price": "float64",
            "freq": "string",
        },
        primary_key=["index_code", "date", "time", "freq"],
        route_category="daily_ohlcv",
        custom_storage=True,
        retry=RetrySpec(max_retries=1, backoff=1.0, backoff_factor=2.0),
        # 同 market_data.py::stock_minute 的 access 注释：sync=() 只表示
        # "没有批量下载计划"，不是"不该有本地缓存"。
        access="live_cached",
    ),
    TableDef(
        name="index_monthly",
        schema={
            "index_code": "string",
            "date": "date",
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "volume": "float64",
            "amount": "float64",
            "_source": "string",
        },
        primary_key=["index_code", "date"],
        frequency="monthly",
        custom_storage=True,
        api_expose=False,
    ),
    TableDef(
        name="index_spot",
        schema={
            "index_code": "string",
            "date": "date",
            "name": "string",
            "close": "float64",
            "change": "float64",
            "change_pct": "float64",
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "pre_close": "float64",
            "volume": "float64",
            "amount": "float64",
            "_source": "string",
        },
        primary_key=["index_code", "date"],
        sync=(
            SyncSpec(
                plan="daily", stage=5, symbols="indices", start="2020-01-01", workers=2
            ),
        ),
        route_category="auxiliary",
        ttl_hours=1,
        storage_layer="snapshot",
        frequency="none",
        priority="P2",
        custom_storage=True,
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
    ),
    TableDef(
        name="index_weekly",
        schema={
            "index_code": "string",
            "date": "date",
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "volume": "float64",
            "amount": "float64",
            "_source": "string",
        },
        primary_key=["index_code", "date"],
        frequency="weekly",
        custom_storage=True,
        api_expose=False,
    ),
    TableDef(
        name="index_weight",
        schema={
            "index_code": "string",
            "date": "date",
            "symbol": "string",
            "weight": "float64",
            "_source": "string",
        },
        primary_key=["index_code", "date", "symbol"],
        sync=(
            SyncSpec(
                plan="daily", stage=5, symbols="indices", start="2020-01-01", workers=2
            ),
        ),
        route_category="auxiliary",
        ttl_hours=720,
        priority="P1",
        custom_storage=True,
    ),
    TableDef(
        name="industry",
        schema={
            "symbol": "string",
            "industry_l1": "string",
            "industry_l2": "string",
            "industry_l3": "string",
            "source": "string",
            "fetch_date": "date",
            "_source": "string",
        },
        primary_key=["symbol", "fetch_date"],
        partition_by="fetch_date",
        sync=(
            SyncSpec(
                plan="bulk", stage=1, symbols="all", start="2018-01-01", workers=2
            ),
        ),
        route_category="industry",
        ttl_hours=720,
        storage_layer="meta",
        frequency="none",
        custom_storage=True,
        flatten_enabled=True,
        flatten_fields=["industry", "industry_code"],
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
        provider_method="get_industry_classification",
        transform=_fill_industry_fetch_date,
    ),
    TableDef(
        name="industry_daily",
        schema={
            "industry_code": "string",
            "industry_name": "string",
            "date": "date",
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "volume": "float64",
            "amount": "float64",
            "change_pct": "float64",
            "_source": "string",
        },
        primary_key=["industry_code", "date"],
        sync=(
            SyncSpec(
                plan="event", stage=8, symbols="all", start="2024-01-01", workers=2
            ),
        ),
        route_category="industry",
        custom_storage=True,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
]

OPERATIONS = [
    OperationDef(
        method="get_industry_list",
        route_category="industry",
        result_type="list",
        skip_cache=False,
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
    ),
]
