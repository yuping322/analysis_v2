from __future__ import annotations

from .base import TABLES, CacheTable

STOCK_NEWS = CacheTable(
    name="stock_news",
    partition_by="pub_date",
    ttl_hours=72,
    schema={
        "symbol": "string",
        "pub_date": "date",
        "title": "string",
        "content": "string",
        "url": "string",
        "source": "string",
        "source_id": "string",
    },
    primary_key=["symbol", "pub_date", "source_id"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_stock_news",
)

NEWS_FLASH = CacheTable(
    name="news_flash",
    partition_by="pub_date",
    ttl_hours=72,
    schema={
        "pub_date": "date",
        "pub_time": "string",
        "title": "string",
        "content": "string",
        "source": "string",
        "source_id": "string",
    },
    primary_key=["pub_date", "source_id"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_news_flash",
    storage_entity_col=None,
)

ANALYST_REPORT = CacheTable(
    name="analyst_report",
    partition_by="pub_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "pub_date": "date",
        "title": "string",
        "author": "string",
        "broker": "string",
        "rating": "string",
        "target_price": "float64",
        "url": "string",
        "_source": "string",
    }
,
    primary_key=["symbol", "pub_date", "broker"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_analyst_report",
    concurrent_fetch=True,
    fetch_workers=4,
    fetch_batch_size=100,
)

INSIDER_TRADE = CacheTable(
    name="insider_trade",
    partition_by="trade_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "trade_date": "date",
        "trader_name": "string",
        "relation": "string",
        "change_shares": "float64",
        "change_price": "float64",
        "hold_shares_after": "float64",
        "change_type": "string",
        "_source": "string",
    }
,
    primary_key=["symbol", "trade_date", "trader_name"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_insider_trade",
    concurrent_fetch=True,
    fetch_workers=4,
    fetch_batch_size=500,
)

MAJOR_CONTRACT = CacheTable(
    name="major_contract",
    partition_by="announce_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "announce_date": "date",
        "contract_type": "string",
        "contract_name": "string",
        "contract_amount": "float64",
        "revenue_ratio": "float64",
        "counterpart": "string",
        "_source": "string",
    }
,
    primary_key=["symbol", "announce_date", "contract_name"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_major_contract",
    concurrent_fetch=True,
    fetch_workers=4,
    fetch_batch_size=100,
)

INTERACTIVE_QA = CacheTable(
    name="interactive_qa",
    partition_by="q_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "q_date": "date",
        "question": "string",
        "answer": "string",
        "source": "string",
    },
    primary_key=["symbol", "q_date", "question"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_interactive_qa",
)

STOCK_ANNOUNCEMENT = CacheTable(
    name="stock_announcement",
    partition_by="announce_date",
    ttl_hours=720,
    schema={
        "symbol": "string",
        "announce_date": "date",
        "title": "string",
        "category": "string",
        "url": "string",
        "_source": "string",
    }
,
    primary_key=["symbol", "announce_date", "title"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_stock_announcement",
)

ECO_CALENDAR = CacheTable(
    name="eco_calendar",
    partition_by="date",
    ttl_hours=2160,
    schema={
        "date": "date",
        "country": "string",
        "event": "string",
        "value": "float64",
        "pre_value": "float64",
        "fore_value": "float64",
        "importance": "string",
    },
    primary_key=["date", "country", "event"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_eco_calendar",
    storage_entity_col=None,
)

POLICY_NEWS = CacheTable(
    name="policy_news",
    partition_by="pub_date",
    ttl_hours=2160,
    schema={
        "pub_date": "date",
        "org": "string",
        "title": "string",
        "ptype": "string",
        "url": "string",
    },
    primary_key=["pub_date", "title"],
    priority="P2",
    storage_layer="event",
    frequency="daily",
    provider_method="get_policy_news",
    storage_entity_col=None,
)

NEWS_SENTIMENT_DAILY = CacheTable(
    name="news_sentiment_daily",
    partition_by="date",
    ttl_hours=72,
    schema={
        "symbol": "string",
        "date": "date",
        "sentiment_mean": "float64",
        "sentiment_std": "float64",
        "news_volume": "int64",
        "positive_ratio": "float64",
        "sentiment_zscore": "float64",
        "source_count": "int64",
        "_source": "string",
    }
,
    primary_key=["symbol", "date"],
    priority="P1",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_news_sentiment_daily",
)

INDUSTRY_NEWS_SENTIMENT = CacheTable(
    name="industry_news_sentiment",
    partition_by="date",
    ttl_hours=72,
    schema={
        "industry": "string",
        "date": "date",
        "stock_count": "int64",
        "coverage_ratio": "float64",
        "sentiment_mean": "float64",
        "sentiment_std": "float64",
        "news_volume_total": "int64",
        "positive_ratio": "float64",
        "sentiment_zscore_mean": "float64",
        "top_stocks": "string",
        "bottom_stocks": "string",
        "_source": "string",
    }
,
    primary_key=["industry", "date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method=None,
)

CONCEPT_SENTIMENT = CacheTable(
    name="concept_sentiment",
    partition_by="date",
    ttl_hours=72,
    schema={
        "concept": "string",
        "date": "date",
        "mention_count": "int64",
        "heat_ratio": "float64",
        "related_stocks": "string",
        "stock_count": "int64",
        "sentiment_mean": "float64",
        "_source": "string",
    }
,
    primary_key=["concept", "date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method=None,
)

STOCK_HOT_RANK = CacheTable(
    name="stock_hot_rank",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "hot_rank": "int64",
        "symbol": "string",
        "stock_name": "string",
        "price": "float64",
        "change": "float64",
        "change_pct": "float64",
    },
    primary_key=["symbol", "date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_stock_hot_rank",
    concurrent_fetch=False,
)

NEWS_RAW = CacheTable(
    name="news_raw",
    partition_by="date",
    ttl_hours=1,
    schema={
        "date": "date",
        "content_hash": "string",
        "cluster_id": "string",
        "source_id": "string",
        "source": "string",
        "title": "string",
        "content": "string",
        "url": "string",
        "pub_ts": "timestamp",
        "first_seen_at": "timestamp",
    },
    primary_key=["content_hash"],
    priority="P1",
    storage_layer="daily",
    frequency="daily",
    provider_method=None,
    storage_entity_col=None,
)

TABLES.register(STOCK_NEWS)
TABLES.register(NEWS_FLASH)
TABLES.register(ANALYST_REPORT)
TABLES.register(INSIDER_TRADE)
TABLES.register(MAJOR_CONTRACT)
TABLES.register(INTERACTIVE_QA)
TABLES.register(STOCK_ANNOUNCEMENT)
TABLES.register(ECO_CALENDAR)
TABLES.register(POLICY_NEWS)
TABLES.register(NEWS_SENTIMENT_DAILY)
TABLES.register(INDUSTRY_NEWS_SENTIMENT)
TABLES.register(CONCEPT_SENTIMENT)
TABLES.register(STOCK_HOT_RANK)
TABLES.register(NEWS_RAW)
