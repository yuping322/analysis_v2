"""Supplementary AKShare data schemas — 新增数据接口对应的表结构定义"""

from __future__ import annotations

from .base import CacheTable, TABLES

# ==================== 情绪与热度 ====================

STOCK_HOT_RANK = CacheTable(
    name="stock_hot_rank",
    partition_by="date",
    ttl_hours=4,
    schema={
        "date": "date",
        "symbol": "string",
        "name": "string",
        "hot_rank": "int64",
        "hot_score": "float64",
        "change_pct": "float64",
    },
    primary_key=["date", "symbol"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_stock_hot_rank",
)


STOCK_COMMENT = CacheTable(
    name="stock_comment",
    partition_by="date",
    ttl_hours=6,
    schema={
        "date": "date",
        "symbol": "string",
        "name": "string",
        "rating": "string",
        "score": "float64",
        "market_type": "string",
        "overall_rating": "string",
    },
    primary_key=["date", "symbol"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_stock_comment",
)

# ==================== ESG 评级 ====================

ESG_RATING = CacheTable(
    name="esg_rating",
    partition_by="fetch_date",
    ttl_hours=24,
    schema={
        "fetch_date": "date",
        "symbol": "string",
        "name": "string",
        "esg_score": "float64",
        "esg_rating": "string",
        "env_score": "float64",
        "social_score": "float64",
        "gov_score": "float64",
        "source": "string",
    },
    primary_key=["symbol", "source", "fetch_date"],
    priority="P2",
    storage_layer="meta",
    frequency="none",
    provider_method="get_esg_rating",
)

# ==================== 技术统计 ====================

NEW_HIGH_LOW_STAT = CacheTable(
    name="new_high_low_stat",
    partition_by="date",
    ttl_hours=6,
    schema={
        "date": "date",
        "new_high_count": "int64",
        "new_low_count": "int64",
        "break_high_count": "int64",
        "break_low_count": "int64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_new_high_low_stat",
)


BELOW_NET_ASSET_STAT = CacheTable(
    name="below_net_asset_stat",
    partition_by="date",
    ttl_hours=6,
    schema={
        "date": "date",
        "symbol": "string",
        "name": "string",
        "close": "float64",
        "pb_ratio": "float64",
        "change_pct": "float64",
    },
    primary_key=["date", "symbol"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_below_net_asset_stat",
)

# ==================== 公司事件扩展 ====================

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

# ==================== 跨市场行情 ====================

US_STOCK_DAILY = CacheTable(
    name="us_stock_daily",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "volume": "float64",
        "adjust": "string",
    },
    primary_key=["symbol", "date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_us_stock_daily",
)


HK_STOCK_DAILY = CacheTable(
    name="hk_stock_daily",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "volume": "float64",
        "adjust": "string",
    },
    primary_key=["symbol", "date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_hk_stock_daily",
)

# ==================== 再融资 ====================

IPO_DECLARE = CacheTable(
    name="ipo_declare",
    partition_by="fetch_date",
    ttl_hours=24,
    schema={
        "fetch_date": "date",
        "company_name": "string",
        "industry": "string",
        "declare_date": "date",
        "status": "string",
        "board": "string",
    },
    primary_key=["company_name", "fetch_date"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_ipo_declare",
)

TABLES.register(STOCK_HOT_RANK)
TABLES.register(STOCK_COMMENT)
TABLES.register(ESG_RATING)
TABLES.register(NEW_HIGH_LOW_STAT)
TABLES.register(BELOW_NET_ASSET_STAT)
TABLES.register(DIVIDEND_PLAN)
TABLES.register(US_STOCK_DAILY)
TABLES.register(HK_STOCK_DAILY)
TABLES.register(IPO_DECLARE)
