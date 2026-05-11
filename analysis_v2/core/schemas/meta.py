from __future__ import annotations

from .base import TABLES, CacheTable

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
    custom_storage=True,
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
    custom_storage=True,
    flatten_enabled=True,
    flatten_max_lag=0,
    flatten_fields=["industry", "industry_code"],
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
    custom_storage=True,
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
    custom_storage=True,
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
    custom_storage=True,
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
    custom_storage=True,
)

TABLES.register(STOCK_INFO)
TABLES.register(INDUSTRY)
TABLES.register(TRADING_CALENDAR)
TABLES.register(DIVIDEND)
TABLES.register(CONCEPT_LIST)
TABLES.register(CONCEPT_MEMBER)
TABLES.register(NAME_HISTORY)
TABLES.register(ST_HISTORY)

ETF_LIST = CacheTable(
    name="etf_list",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "etf_code": "string",
        "name": "string",
        "fund_type": "string",
        "management": "string",
        "custodian": "string",
        "listing_date": "date",
        "fetch_date": "date",
    },
    primary_key=["etf_code", "fetch_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_etf_list",
    custom_storage=True,
)

ETF_HIST = CacheTable(
    name="etf_hist",
    partition_by="date",
    ttl_hours=0,
    schema={
        "etf_code": "string",
        "date": "date",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "volume": "float64",
        "amount": "float64",
    },
    primary_key=["etf_code", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_etf_hist",
    custom_storage=True,
)

FUND_NAV = CacheTable(
    name="fund_nav",
    partition_by="date",
    ttl_hours=0,
    schema={
        "fund_code": "string",
        "date": "date",
        "nav": "float64",
        "acc_nav": "float64",
        "daily_return": "float64",
    },
    primary_key=["fund_code", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_fund_nav",
    custom_storage=True,
)

CONVERT_BOND_LIST = CacheTable(
    name="convert_bond_list",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "bond_code": "string",
        "bond_name": "string",
        "stock_code": "string",
        "stock_name": "string",
        "listing_date": "date",
        "fetch_date": "date",
    },
    primary_key=["bond_code", "fetch_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_convert_bond_list",
    custom_storage=True,
)

CONVERT_BOND_HIST = CacheTable(
    name="convert_bond_hist",
    partition_by="date",
    ttl_hours=0,
    schema={
        "bond_code": "string",
        "date": "date",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "volume": "float64",
        "amount": "float64",
        "conversion_price": "float64",
        "conversion_value": "float64",
        "premium_rate": "float64",
    },
    primary_key=["bond_code", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_convert_bond_hist",
    custom_storage=True,
)

FUND_PORTFOLIO = CacheTable(
    name="fund_portfolio",  # DEPRECATED: no data source — all adapters return empty DataFrame
    partition_by="report_date",
    ttl_hours=2160,
    schema={
        "fund_code": "string",
        "report_date": "date",
        "symbol": "string",
        "stock_name": "string",
        "holding_shares": "float64",
        "holding_ratio": "float64",
        "market_value": "float64",
    },
    primary_key=["fund_code", "report_date", "symbol"],
    priority="P2",
    storage_layer="meta",
    frequency="quarterly",
    provider_method="get_fund_portfolio",
)

LOF_LIST = CacheTable(
    name="lof_list",  # DEPRECATED: no data source — all adapters return empty DataFrame
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "lof_code": "string",
        "name": "string",
        "fund_type": "string",
        "management": "string",
        "listing_date": "date",
        "fetch_date": "date",
    },
    primary_key=["lof_code", "fetch_date"],
    aggregation_enabled=False,
    storage_layer="meta",
    frequency="none",
    provider_method="get_lof_list",
    custom_storage=True,
)

NEWS_SOURCES = CacheTable(
    name="news_sources",  # DEPRECATED: no data source — no actual data fetching implemented
    partition_by="fetch_date",
    ttl_hours=24,
    schema={
        "source_id": "string",
        "name": "string",
        "column_name": "string",
        "type": "string",
        "interval": "string",
        "home_url": "string",
        "title": "string",
        "desc": "string",
        "fetch_date": "date",
    },
    primary_key=["source_id", "fetch_date"],
    aggregation_enabled=False,
    priority="P2",
    storage_layer="meta",
    frequency="none",
    provider_method="get_news_sources",
    custom_storage=True,
)

NEWS_DATA = CacheTable(
    name="news_data",  # DEPRECATED: no data source — no actual data fetching implemented
    partition_by="pub_date",
    ttl_hours=24,
    schema={
        "source_id": "string",
        "news_id": "string",
        "title": "string",
        "url": "string",
        "mobile_url": "string",
        "pub_date": "date",
        "extra": "string",
    },
    primary_key=["source_id", "news_id"],
    priority="P2",
    storage_layer="meta",
    frequency="none",
    provider_method="get_news_data",
    custom_storage=True,
)

TABLES.register(ETF_LIST)
TABLES.register(ETF_HIST)
TABLES.register(FUND_NAV)
TABLES.register(CONVERT_BOND_LIST)
TABLES.register(CONVERT_BOND_HIST)
TABLES.register(FUND_PORTFOLIO)
TABLES.register(LOF_LIST)
TABLES.register(NEWS_SOURCES)
TABLES.register(NEWS_DATA)
