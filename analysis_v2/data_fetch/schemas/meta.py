from __future__ import annotations

from .base import CacheTable, TABLES

STOCK_INFO = CacheTable(
    name="stock_info",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "name": "string",
        "list_date": "date",
        "fetch_date": "date",
    },
    primary_key=["symbol", "fetch_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_stock_info",
)

INDUSTRY = CacheTable(
    name="industry",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "industry_l1": "string",
        "industry_l2": "string",
        "industry_l3": "string",
        "source": "string",
        "fetch_date": "date",
    },
    primary_key=["symbol", "fetch_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_industry_classification",
)

TRADING_CALENDAR = CacheTable(
    name="trading_calendar",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "date": "date",
        "is_trading_day": "bool",
        "fetch_date": "date",
    },
    primary_key=["date", "fetch_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_trading_calendar",
)

DIVIDEND = CacheTable(
    name="dividend",
    partition_by="ex_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "ex_date": "date",
        "cash_dividend": "float64",
        "stock_dividend": "float64",
        "stock_split": "float64",
    },
    primary_key=["symbol", "ex_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_dividend",
    concurrent_fetch=True,
    fetch_workers=8,
    fetch_batch_size=500,
)

CONCEPT_LIST = CacheTable(
    name="concept_list",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "concept_code": "string",
        "concept_name": "string",
        "stock_count": "int64",
        "source": "string",
        "fetch_date": "date",
    },
    primary_key=["concept_code", "fetch_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_concept_list",
)

CONCEPT_MEMBER = CacheTable(
    name="concept_member",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "concept_code": "string",
        "symbol": "string",
        "include_date": "date",
        "fetch_date": "date",
    },
    primary_key=["concept_code", "symbol", "fetch_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_concept_constituents",
)

NAME_HISTORY = CacheTable(
    name="name_history",
    partition_by="effective_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "effective_date": "date",
        "old_name": "string",
        "new_name": "string",
        "change_reason": "string",
    },
    primary_key=["symbol", "effective_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_name_history",
)

ST_HISTORY = CacheTable(
    name="st_history",
    partition_by="date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "date": "date",
        "st_type": "string",
        "is_st": "bool",
    },
    primary_key=["symbol", "date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_st_stocks",
)

TABLES.register(STOCK_INFO)
TABLES.register(INDUSTRY)
TABLES.register(TRADING_CALENDAR)
TABLES.register(DIVIDEND)
TABLES.register(CONCEPT_LIST)
TABLES.register(CONCEPT_MEMBER)
TABLES.register(NAME_HISTORY)
TABLES.register(ST_HISTORY)
