from .base import CacheTable, TABLES

FINANCE_INDICATORS = CacheTable(
    name="finance_indicators",
    partition_by=None,
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "roe": "float64",
        "roa": "float64",
        "gross_profit_margin": "float64",
        "net_profit_margin": "float64",
        "debt_to_asset": "float64",
        "current_ratio": "float64",
        "quick_ratio": "float64",
        "eps": "float64",
        "bps": "float64",
        "revenue": "float64",
        "net_profit": "float64",
    },
    primary_key=["symbol", "report_date"],
    compaction_threshold=5,
    storage_layer="quarterly",
    frequency="quarterly",
    provider_method="get_finance_indicators",
)

FINANCIAL_INCOME = CacheTable(
    name="financial_income",
    partition_by=None,
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "report_type": "string",
        "revenue": "float64",
        "operating_profit": "float64",
        "net_profit": "float64",
        "total_profit": "float64",
        "income_tax": "float64",
    },
    primary_key=["symbol", "report_date", "report_type"],
    compaction_threshold=5,
    storage_layer="quarterly",
    frequency="quarterly",
    provider_method="get_financial",
)

FINANCIAL_BALANCE = CacheTable(
    name="financial_balance",
    partition_by=None,
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "report_type": "string",
        "total_assets": "float64",
        "total_liabilities": "float64",
        "equity": "float64",
        "current_assets": "float64",
        "current_liabilities": "float64",
    },
    primary_key=["symbol", "report_date", "report_type"],
    compaction_threshold=5,
    storage_layer="quarterly",
    frequency="quarterly",
    provider_method="get_financial",
)

FINANCIAL_CASHFLOW = CacheTable(
    name="financial_cashflow",
    partition_by=None,
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "report_type": "string",
        "operating_cf": "float64",
        "investing_cf": "float64",
        "financing_cf": "float64",
    },
    primary_key=["symbol", "report_date", "report_type"],
    compaction_threshold=5,
    storage_layer="quarterly",
    frequency="quarterly",
    provider_method="get_financial",
)

SHAREHOLDER = CacheTable(
    name="shareholder",
    partition_by=None,
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "num_shareholders": "float64",
        "num_shareholders_change": "float64",
        "num_shareholders_change_pct": "float64",
    },
    primary_key=["symbol", "report_date"],
    priority="P2",
    storage_layer="quarterly",
    frequency="quarterly",
    provider_method="get_shareholder_data",
)

ANALYST_FORECAST = CacheTable(
    name="analyst_forecast",
    partition_by=None,
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "eps_mean": "float64",
        "num_analysts": "int64",
    },
    primary_key=["symbol", "report_date"],
    priority="P2",
    storage_layer="quarterly",
    frequency="quarterly",
    provider_method="get_analyst_forecast",
)

GOODWILL = CacheTable(
    name="goodwill",
    partition_by="report_date",
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "goodwill": "float64",
        "goodwill_impairment": "float64",
        "net_profit": "float64",
    },
    primary_key=["symbol", "report_date"],
    storage_layer="quarterly",
    frequency="quarterly",
    provider_method="get_goodwill_data",
)

TOP_SHAREHOLDERS = CacheTable(
    name="top_shareholders",
    partition_by="report_date",
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "rank": "int64",
        "shareholder_name": "string",
        "holding_shares": "float64",
        "holding_ratio": "float64",
        "change": "float64",
        "shareholder_type": "string",
    },
    primary_key=["symbol", "report_date", "rank"],
    priority="P2",
    storage_layer="quarterly",
    frequency="quarterly",
    provider_method="get_top_shareholders",
)

INSTITUTION_HOLDINGS = CacheTable(
    name="institution_holdings",
    partition_by="report_date",
    ttl_hours=2160,
    schema={
        "symbol": "string",
        "report_date": "date",
        "institution_code": "string",
        "institution_name": "string",
        "holding_shares": "float64",
        "holding_ratio": "float64",
        "change": "float64",
    },
    primary_key=["symbol", "report_date", "institution_code"],
    priority="P2",
    storage_layer="quarterly",
    frequency="quarterly",
    provider_method="get_institution_holdings",
)

TABLES.register(FINANCE_INDICATORS)
TABLES.register(FINANCIAL_INCOME)
TABLES.register(FINANCIAL_BALANCE)
TABLES.register(FINANCIAL_CASHFLOW)
TABLES.register(SHAREHOLDER)
TABLES.register(ANALYST_FORECAST)
TABLES.register(GOODWILL)
TABLES.register(TOP_SHAREHOLDERS)
TABLES.register(INSTITUTION_HOLDINGS)
