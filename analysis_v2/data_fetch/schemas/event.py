from __future__ import annotations

from .base import CacheTable, TABLES

EQUITY_PLEDGE = CacheTable(
    name="equity_pledge",
    partition_by="announce_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "announce_date": "date",
        "pledgor": "string",
        "pledgee": "string",
        "pledge_shares": "float64",
        "pledge_ratio": "float64",
        "total_pledge_ratio": "float64",
    },
    primary_key=["symbol", "announce_date", "pledgor"],
    storage_layer="event",
    frequency="daily",
    provider_method="get_equity_pledge",
    concurrent_fetch=True,
    fetch_workers=8,
    fetch_batch_size=500,
)

RESTRICTED_RELEASE = CacheTable(
    name="restricted_release",
    partition_by="release_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "release_date": "date",
        "release_shares": "float64",
        "release_ratio": "float64",
        "release_market_value": "float64",
    },
    primary_key=["symbol", "release_date"],
    storage_layer="event",
    frequency="daily",
    provider_method="get_restricted_release",
)

REPURCHASE = CacheTable(
    name="repurchase",
    partition_by="announce_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "announce_date": "date",
        "repurchase_shares": "float64",
        "repurchase_amount": "float64",
        "price_low": "float64",
        "price_high": "float64",
        "status": "string",
    },
    primary_key=["symbol", "announce_date"],
    storage_layer="event",
    frequency="daily",
    provider_method="get_repurchase_data",
)

PERFORMANCE_FORECAST = CacheTable(
    name="performance_forecast",
    partition_by="announce_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "announce_date": "date",
        "period": "string",
        "forecast_type": "string",
        "net_profit_lower": "float64",
        "net_profit_upper": "float64",
        "change_ratio_lower": "float64",
        "change_ratio_upper": "float64",
    },
    primary_key=["symbol", "announce_date", "period"],
    storage_layer="event",
    frequency="daily",
    provider_method="get_performance_forecast",
)

PERFORMANCE_EXPRESS = CacheTable(
    name="performance_express",
    partition_by="announce_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "announce_date": "date",
        "period": "string",
        "operating_revenue": "float64",
        "net_profit": "float64",
        "eps": "float64",
        "roe": "float64",
    },
    primary_key=["symbol", "announce_date", "period"],
    storage_layer="event",
    frequency="daily",
    provider_method="get_performance_express",
)

INSTITUTIONAL_RESEARCH = CacheTable(
    name="institutional_research",
    partition_by="survey_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "survey_date": "date",
        "institution": "string",
        "num_participants": "int64",
        "summary": "string",
    },
    primary_key=["symbol", "survey_date", "institution"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_institutional_research",
)

SHAREHOLDER_CHANGES = CacheTable(
    name="shareholder_changes",
    partition_by="announce_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "announce_date": "date",
        "shareholder": "string",
        "change_shares": "float64",
        "change_ratio": "float64",
        "change_reason": "string",
        "after_shares": "float64",
    },
    primary_key=["symbol", "announce_date", "shareholder"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_shareholder_changes",
)

TABLES.register(EQUITY_PLEDGE)
TABLES.register(RESTRICTED_RELEASE)
TABLES.register(REPURCHASE)
TABLES.register(PERFORMANCE_FORECAST)
TABLES.register(PERFORMANCE_EXPRESS)
TABLES.register(INSTITUTIONAL_RESEARCH)
TABLES.register(SHAREHOLDER_CHANGES)

DIVIDEND_PLAN = CacheTable(
    name="dividend_plan",
    partition_by="announce_date",
    ttl_hours=24,
    schema={
        "announce_date": "date",
        "symbol": "string",
        "name": "string",
        "dividend_plan": "string",
        "cash_dividend": "float64",
        "stock_dividend": "float64",
        "ex_date": "date",
        "record_date": "date",
    },
    primary_key=["symbol", "announce_date"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_dividend_plan",
)
TABLES.register(DIVIDEND_PLAN)
