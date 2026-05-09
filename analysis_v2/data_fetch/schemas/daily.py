from __future__ import annotations

from .base import CacheTable, TABLES

STOCK_DAILY = CacheTable(
    name="stock_daily",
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
        "amount": "float64",
        "turnover_rate": "float64",
        "adjust": "string",
    },
    primary_key=["symbol", "date", "adjust"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_stock_daily",
)

STOCK_VALUATION = CacheTable(
    name="stock_valuation",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "pe_ratio": "float64",
        "pb_ratio": "float64",
        "ps_ratio": "float64",
        "pcf_ratio": "float64",
        "peg_ratio": "float64",
        "market_cap": "float64",
        "circulating_market_cap": "float64",
        "total_shares": "float64",
        "circulating_shares": "float64",
    },
    primary_key=["symbol", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_valuation",
)

INDEX_DAILY = CacheTable(
    name="index_daily",
    partition_by="date",
    ttl_hours=0,
    schema={
        "index_code": "string",
        "date": "date",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "volume": "float64",
        "amount": "float64",
    },
    primary_key=["index_code", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_index_daily",
)

MONEY_FLOW = CacheTable(
    name="money_flow",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "net_inflow": "float64",
        "super_large_net_inflow": "float64",
        "large_net_inflow": "float64",
        "medium_net_inflow": "float64",
        "small_net_inflow": "float64",
    },
    primary_key=["symbol", "date"],
    priority="P1",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_money_flow",
    concurrent_fetch=True,
    fetch_workers=8,
    fetch_batch_size=500,
)

NORTH_MONEY = CacheTable(
    name="north_money",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "net_inflow": "float64",
        "north_net_inflow": "float64",
        "south_net_inflow": "float64",
    },
    primary_key=["date"],
    priority="P1",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_north_money",
)

NORTH_HOLDINGS = CacheTable(
    name="north_holdings",
    partition_by="date",
    ttl_hours=24,
    schema={
        "symbol": "string",
        "date": "date",
        "hold_shares": "float64",
        "hold_ratio": "float64",
        "hold_amount": "float64",
        "change_ratio": "float64",
    },
    primary_key=["symbol", "date"],
    priority="P1",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_north_money_holdings",
    concurrent_fetch=True,
    fetch_workers=8,
    fetch_batch_size=500,
)

BOND_YIELD = CacheTable(
    name="bond_yield",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "yield_1y": "float64",
        "yield_5y": "float64",
        "yield_10y": "float64",
        "yield_30y": "float64",
    },
    primary_key=["date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_bond_yield",
)

MACRO_INDICATOR = CacheTable(
    name="macro_indicator",
    partition_by="date",
    ttl_hours=2160,
    schema={
        "date": "date",
        "indicator": "string",
        "value": "float64",
    },
    primary_key=["date", "indicator"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_macro_indicator",
)

MARGIN_TRADING = CacheTable(
    name="margin_trading",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "margin_balance": "float64",
        "margin_buy": "float64",
        "margin_repay": "float64",
        "short_balance": "float64",
        "short_sell": "float64",
    },
    primary_key=["symbol", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_margin_trading",
    concurrent_fetch=True,
    fetch_workers=8,
    fetch_batch_size=500,
)

LIMIT_DATA = CacheTable(
    name="limit_data",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "symbol": "string",
        "limit_type": "string",
        "limit_times": "int64",
        "first_time": "string",
        "last_time": "string",
        "open_times": "int64",
        "turnover_rate": "float64",
        "float_mkt_cap": "float64",
    },
    primary_key=["date", "symbol", "limit_type"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_limit_list",
)

BLOCK_TRADE = CacheTable(
    name="block_trade",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "symbol": "string",
        "price": "float64",
        "volume": "float64",
        "amount": "float64",
        "premium_rate": "float64",
        "buyer_broker": "string",
        "seller_broker": "string",
    },
    primary_key=["date", "symbol", "buyer_broker", "seller_broker", "price"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_block_deal",
)

DRAGON_TIGER = CacheTable(
    name="dragon_tiger",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "symbol": "string",
        "reason": "string",
        "buy_amount": "float64",
        "sell_amount": "float64",
        "net_amount": "float64",
        "rank": "int64",
    },
    primary_key=["date", "symbol", "rank"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_dragon_tiger_list",
)

DRAGON_TIGER_DETAIL = CacheTable(
    name="dragon_tiger_detail",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "symbol": "string",
        "broker": "string",
        "buy_amount": "float64",
        "sell_amount": "float64",
        "net_amount": "float64",
        "type": "string",
    },
    primary_key=["date", "symbol", "broker", "type"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_dragon_tiger_summary",
)

AH_PREMIUM = CacheTable(
    name="ah_premium",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "a_price": "float64",
        "h_price": "float64",
        "exchange_rate": "float64",
        "premium_rate": "float64",
    },
    primary_key=["symbol", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_ah_premium",
    concurrent_fetch=True,
    fetch_workers=8,
    fetch_batch_size=500,
)

INDUSTRY_DAILY = CacheTable(
    name="industry_daily",
    partition_by="date",
    ttl_hours=0,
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
    },
    primary_key=["industry_code", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_industry_daily",
)

INDEX_VALUATION = CacheTable(
    name="index_valuation",
    partition_by="date",
    ttl_hours=0,
    schema={
        "index_code": "string",
        "date": "date",
        "pe": "float64",
        "pb": "float64",
        "dividend_yield": "float64",
    },
    primary_key=["index_code", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_index_valuation",
)

MARKET_SPOT = CacheTable(
    name="market_spot",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "close": "float64",
        "change_pct": "float64",
        "volume": "float64",
        "amount": "float64",
        "market_cap": "float64",
        "circulating_market_cap": "float64",
        "pe_ratio": "float64",
        "pb_ratio": "float64",
        "turnover_rate": "float64",
    },
    primary_key=["symbol", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_market_spot",
)

TABLES.register(STOCK_DAILY)
TABLES.register(STOCK_VALUATION)
TABLES.register(INDEX_DAILY)
TABLES.register(MARKET_SPOT)
TABLES.register(MONEY_FLOW)
TABLES.register(NORTH_MONEY)
TABLES.register(NORTH_HOLDINGS)
TABLES.register(BOND_YIELD)
TABLES.register(MACRO_INDICATOR)
TABLES.register(MARGIN_TRADING)
TABLES.register(LIMIT_DATA)
TABLES.register(BLOCK_TRADE)
TABLES.register(DRAGON_TIGER)
TABLES.register(DRAGON_TIGER_DETAIL)
TABLES.register(AH_PREMIUM)
TABLES.register(INDUSTRY_DAILY)
TABLES.register(INDEX_VALUATION)

# ==================== 新增补充表 ====================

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
TABLES.register(STOCK_HOT_RANK)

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
TABLES.register(STOCK_COMMENT)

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
TABLES.register(ESG_RATING)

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
TABLES.register(NEW_HIGH_LOW_STAT)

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
TABLES.register(BELOW_NET_ASSET_STAT)
