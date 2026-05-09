from __future__ import annotations

from .base import TABLES, CacheTable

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

REVENUE_COMPOSITION = CacheTable(
    name="revenue_composition",
    partition_by="report_date",
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "segment_type": "string",
        "segment_name": "string",
        "revenue": "float64",
        "revenue_ratio": "float64",
        "cost": "float64",
        "profit": "float64",
        "profit_ratio": "float64",
    },
    primary_key=["symbol", "report_date", "segment_type", "segment_name"],
    priority="P2",
    storage_layer="event",
    frequency="quarterly",
    provider_method="get_revenue_composition",
)

AUDIT_OPINION = CacheTable(
    name="audit_opinion",
    partition_by="report_date",
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "auditor": "string",
        "opinion_type": "string",
    },
    primary_key=["symbol", "report_date"],
    priority="P2",
    storage_layer="event",
    frequency="quarterly",
    provider_method="get_audit_opinion",
)

DISCLOSURE_DATE = CacheTable(
    name="disclosure_date",
    partition_by="report_date",
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "disclosure_date": "date",
        "actual_date": "date",
        "report_type": "string",
    },
    primary_key=["symbol", "report_date", "report_type"],
    priority="P2",
    storage_layer="event",
    frequency="quarterly",
    provider_method="get_disclosure_date",
)

MANAGEMENT_HOLDINGS = CacheTable(
    name="management_holdings",
    partition_by="change_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "change_date": "date",
        "shareholder_name": "string",
        "position": "string",
        "change_shares": "float64",
        "change_ratio": "float64",
        "change_reason": "string",
    },
    primary_key=["symbol", "change_date", "shareholder_name"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_management_holdings",
)

SHARE_STRUCTURE = CacheTable(
    name="share_structure",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "fetch_date": "date",
        "share_type": "string",
        "share_count": "float64",
        "share_ratio": "float64",
    },
    primary_key=["symbol", "fetch_date", "share_type"],
    priority="P2",
    storage_layer="event",
    frequency="none",
    provider_method="get_share_structure",
)

TABLES.register(REVENUE_COMPOSITION)
TABLES.register(AUDIT_OPINION)
TABLES.register(DISCLOSURE_DATE)
TABLES.register(MANAGEMENT_HOLDINGS)
TABLES.register(SHARE_STRUCTURE)

REVENUE_COMPOSITION = CacheTable(
    name="revenue_composition",
    partition_by="report_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "report_date": "date",
        "segment_type": "string",
        "segment_name": "string",
        "revenue": "float64",
        "revenue_ratio": "float64",
        "cost": "float64",
        "profit": "float64",
        "profit_ratio": "float64",
    },
    primary_key=["symbol", "report_date", "segment_type", "segment_name"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_revenue_composition",
)
TABLES.register(REVENUE_COMPOSITION)

AUDIT_OPINION = CacheTable(
    name="audit_opinion",
    partition_by="report_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "report_date": "date",
        "auditor": "string",
        "opinion_type": "string",
    },
    primary_key=["symbol", "report_date"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_audit_opinion",
)
TABLES.register(AUDIT_OPINION)

DISCLOSURE_DATE = CacheTable(
    name="disclosure_date",
    partition_by="report_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "report_date": "date",
        "disclosure_date": "date",
        "actual_date": "date",
        "report_type": "string",
    },
    primary_key=["symbol", "report_date"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_disclosure_date",
)
TABLES.register(DISCLOSURE_DATE)

MANAGEMENT_HOLDINGS = CacheTable(
    name="management_holdings",
    partition_by="change_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "change_date": "date",
        "shareholder_name": "string",
        "position": "string",
        "change_shares": "float64",
        "change_ratio": "float64",
        "change_reason": "string",
    },
    primary_key=["symbol", "change_date", "shareholder_name"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_management_holdings",
)
TABLES.register(MANAGEMENT_HOLDINGS)

SHARE_STRUCTURE = CacheTable(
    name="share_structure",
    partition_by="fetch_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "fetch_date": "date",
        "share_type": "string",
        "share_count": "float64",
        "share_ratio": "float64",
    },
    primary_key=["symbol", "fetch_date", "share_type"],
    priority="P2",
    storage_layer="event",
    frequency="none",
    provider_method="get_share_structure",
)
TABLES.register(SHARE_STRUCTURE)
