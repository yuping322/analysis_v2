from __future__ import annotations

from .base import TABLES, CacheTable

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
        "pre_close": "float64",
        "change": "float64",
        "change_pct": "float64",
        "amplitude": "float64",
        "volume": "float64",
        "amount": "float64",
        "turnover_rate": "float64",
        "adjust": "string",
        "_source": "string",
    },
    primary_key=["symbol", "date", "adjust"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_stock_daily",
    custom_storage=True,
    session_cache_enabled=True,
    flatten_enabled=True,
    flatten_max_lag=60,
    flatten_fields=[
        "close",
        "pre_close",
        "change",
        "change_pct",
        "open",
        "high",
        "low",
        "volume",
        "amount",
    ],
    merge_enabled=True,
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
        "dv_ratio": "float64",
        "dv_ttm": "float64",
        "turnover_ratio": "float64",
        "_source": "string",
    },
    primary_key=["symbol", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_valuation",
    custom_storage=True,
    session_cache_enabled=True,
    flatten_enabled=True,
    flatten_max_lag=30,
    flatten_fields=[
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "market_cap",
        "circulating_market_cap",
        "dv_ratio",
        "dv_ttm",
        "turnover_ratio",
    ],
    merge_enabled=True,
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
        "_source": "string",
    },
    primary_key=["index_code", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_index_daily",
    custom_storage=True,
    session_cache_enabled=True,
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
        "net_inflow_pct": "float64",
        "super_large_net_inflow_pct": "float64",
        "large_net_inflow_pct": "float64",
        "medium_net_inflow_pct": "float64",
        "small_net_inflow_pct": "float64",
        "_source": "string",
    },
    primary_key=["symbol", "date"],
    priority="P1",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_money_flow",
    concurrent_fetch=True,
    fetch_workers=8,
    fetch_batch_size=500,
    session_cache_enabled=True,
    flatten_enabled=True,
    flatten_max_lag=20,
    flatten_fields=["net_inflow", "super_large_net_inflow", "large_net_inflow"],
)

NORTH_MONEY = CacheTable(
    name="north_money",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "net_inflow": "float64",
        "sh_north_net_inflow": "float64",
        "sz_north_net_inflow": "float64",
        "north_net_inflow": "float64",
        "south_net_inflow": "float64",
        "_source": "string",
    },
    primary_key=["date"],
    priority="P1",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_north_money",
    storage_entity_col=None,
    custom_storage=True,
    merge_enabled=True,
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
    session_cache_enabled=False,  # 数据已过期(2023-11)，预加载2024+分区极慢，禁用
    flatten_enabled=False,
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
    storage_entity_col=None,
    custom_storage=True,
    merge_enabled=True,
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
    custom_storage=True,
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
        "_source": "string",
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
        "name": "string",  # 证券简称
        "price": "float64",  # 成交价
        "close": "float64",  # 收盘价
        "change_pct": "float64",  # 涨跌幅
        "volume": "float64",  # 成交总量
        "amount": "float64",  # 成交总额
        "amount_to_float_ratio": "float64",  # 成交总额/流通市值
        "trade_count": "int64",  # 成交笔数
        "premium_rate": "float64",  # 折溢率
        "buyer_broker": "string",  # 买方营业部
        "seller_broker": "string",  # 卖方营业部
        "rank": "int64",  # 序号
    },
    primary_key=["date", "symbol", "rank"],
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
        "_source": "string",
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
    custom_storage=True,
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
    storage_entity_col="index_code",
    custom_storage=True,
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
    custom_storage=True,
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
    name="stock_hot_rank",  # DEPRECATED: no data source — all adapters return empty DataFrame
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
    name="stock_comment",  # DEPRECATED: no data source — all adapters return empty DataFrame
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
    name="esg_rating",  # DEPRECATED: no data source — all adapters return empty DataFrame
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
    name="new_high_low_stat",  # DEPRECATED: no data source — all adapters return empty DataFrame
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
    storage_entity_col=None,
)
TABLES.register(NEW_HIGH_LOW_STAT)

BELOW_NET_ASSET_STAT = CacheTable(
    name="below_net_asset_stat",  # DEPRECATED: no data source — all adapters return empty DataFrame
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

STOCK_MINUTE = CacheTable(
    name="stock_minute",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "time": "string",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "volume": "float64",
        "amount": "float64",
        "freq": "string",
    },
    primary_key=["symbol", "date", "time", "freq"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_stock_minute",
    custom_storage=True,
)

CALL_AUCTION = CacheTable(
    name="call_auction",  # DEPRECATED: no data source — all adapters return empty (集合竞价无源支持)
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "time": "string",
        "price": "float64",
        "volume": "float64",
        "amount": "float64",
        "bid_volume": "float64",
        "ask_volume": "float64",
    },
    primary_key=["symbol", "date", "time"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_call_auction",
    custom_storage=True,
)

ADJ_FACTOR = CacheTable(
    name="adj_factor",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "adj_factor": "float64",
    },
    primary_key=["symbol", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_adj_factor",
    concurrent_fetch=True,
    fetch_workers=8,
    fetch_batch_size=500,
)

INDEX_MINUTE = CacheTable(
    name="index_minute",
    partition_by="date",
    ttl_hours=0,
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
    storage_layer="daily",
    frequency="daily",
    provider_method="get_index_minute",
    custom_storage=True,
)

INDEX_WEIGHT = CacheTable(
    name="index_weight",
    partition_by="date",
    ttl_hours=720,
    schema={
        "index_code": "string",
        "date": "date",
        "symbol": "string",
        "weight": "float64",
    },
    primary_key=["index_code", "date", "symbol"],
    priority="P1",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_index_weight",
    custom_storage=True,
)

CPI_DATA = CacheTable(
    name="cpi_data",
    partition_by="date",
    ttl_hours=2160,
    schema={
        "date": "date",
        "cpi_yoy": "float64",
        "cpi_mom": "float64",
        "cpi_level": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_cpi_data",
    storage_entity_col=None,
    custom_storage=True,
)

PPI_DATA = CacheTable(
    name="ppi_data",
    partition_by="date",
    ttl_hours=2160,
    schema={
        "date": "date",
        "ppi_yoy": "float64",
        "ppi_mom": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_ppi_data",
    storage_entity_col=None,
    custom_storage=True,
)

PMI_INDEX = CacheTable(
    name="pmi_index",
    partition_by="date",
    ttl_hours=2160,
    schema={
        "date": "date",
        "pmi_manufacturing": "float64",
        "pmi_non_manufacturing": "float64",
        "pmi_composite": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_pmi_index",
    storage_entity_col=None,
    custom_storage=True,
)

GDP_DATA = CacheTable(
    name="gdp_data",
    partition_by="date",
    ttl_hours=2160,
    schema={
        "date": "date",
        "gdp": "float64",
        "gdp_yoy": "float64",
        "gdp_qoq": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_gdp",
    storage_entity_col=None,
    custom_storage=True,
)

FOREIGN_TRADE = CacheTable(
    name="foreign_trade",
    partition_by="date",
    ttl_hours=2160,
    schema={
        "date": "date",
        "export_amount": "float64",
        "export_yoy": "float64",
        "import_amount": "float64",
        "import_yoy": "float64",
        "trade_balance": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_foreign_trade",
    storage_entity_col=None,
    custom_storage=True,
)

M2_SUPPLY = CacheTable(
    name="m2_supply",
    partition_by="date",
    ttl_hours=2160,
    schema={
        "date": "date",
        "m2": "float64",
        "m2_yoy": "float64",
        "m1": "float64",
        "m1_yoy": "float64",
        "m0": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_m2_supply",
    storage_entity_col=None,
    custom_storage=True,
)

SOCIAL_FINANCING = CacheTable(
    name="social_financing",
    partition_by="date",
    ttl_hours=2160,
    schema={
        "date": "date",
        "total_amount": "float64",
        "total_yoy": "float64",
        "new_rmb_loans": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_social_financing",
    storage_entity_col=None,
    custom_storage=True,
)

SHIBOR_RATE = CacheTable(
    name="shibor_rate",
    partition_by="date",
    ttl_hours=24,
    schema={
        "date": "date",
        "shibor_overnight": "float64",
        "shibor_1w": "float64",
        "shibor_2w": "float64",
        "shibor_1m": "float64",
        "shibor_3m": "float64",
        "shibor_6m": "float64",
        "shibor_9m": "float64",
        "shibor_1y": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_shibor_rate",
    storage_entity_col=None,
    custom_storage=True,
)

GOLD_PRICE = CacheTable(
    name="gold_price",
    partition_by="date",
    ttl_hours=24,
    schema={
        "date": "date",
        "gold_price_usd": "float64",
        "gold_price_cny": "float64",
        "gold_change_pct": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_gold_price",
    storage_entity_col=None,
    custom_storage=True,
)

CRUDE_OIL = CacheTable(
    name="crude_oil",
    partition_by="date",
    ttl_hours=24,
    schema={
        "date": "date",
        "crude_oil_price": "float64",
        "crude_oil_change_pct": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_crude_oil",
    storage_entity_col=None,
    custom_storage=True,
)

CURRENCY_EXCHANGE_RATE = CacheTable(
    name="currency_exchange_rate",
    partition_by="date",
    ttl_hours=24,
    schema={
        "date": "date",
        "usd_cny": "float64",
        "eur_cny": "float64",
        "gbp_cny": "float64",
        "jpy_cny": "float64",
        "hkd_cny": "float64",
    },
    primary_key=["date"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_currency_exchange_rate",
    storage_entity_col=None,
    custom_storage=True,
)

MACRO_SERIES = CacheTable(
    name="macro_series",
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
    provider_method="get_macro_series",
    storage_entity_col=None,
    custom_storage=True,
)

LIMIT_UP_POOL = CacheTable(
    name="limit_up_pool",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "symbol": "string",
        "name": "string",
        "limit_times": "int64",
        "first_limit_time": "string",
        "last_limit_time": "string",
        "open_times": "int64",
        "limit_reason": "string",
        "turnover_rate": "float64",
        "float_mkt_cap": "float64",
        "pool_type": "string",
        "_source": "string",
    },
    primary_key=["date", "symbol", "pool_type"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_limit_up_pool",
)

LIMIT_DOWN_POOL = CacheTable(
    name="limit_down_pool",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "symbol": "string",
        "name": "string",
        "limit_time": "string",
        "limit_reason": "string",
        "turnover_rate": "float64",
    },
    primary_key=["date", "symbol"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_limit_down_pool",
)

LIMIT_STATS = CacheTable(
    name="limit_stats",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "limit_up_count": "int64",
        "limit_down_count": "int64",
        "break_upboard_count": "int64",
        "break_downboard_count": "int64",
    },
    primary_key=["date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_limit_stats",
    storage_entity_col=None,
)

BLOCK_DEAL_SUMMARY = CacheTable(
    name="block_deal_summary",
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "index_close": "float64",  # 上证指数
        "index_change_pct": "float64",  # 上证指数涨跌幅
        "total_amount": "float64",  # 大宗交易成交总额
        "premium_amount": "float64",  # 溢价成交总额
        "premium_ratio": "float64",  # 溢价成交总额占比
        "discount_amount": "float64",  # 折价成交总额
        "discount_ratio": "float64",  # 折价成交总额占比
    },
    primary_key=["date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_block_deal_summary",
    storage_entity_col=None,
)

MARKET_ANOMALIES = CacheTable(
    name="market_anomalies",  # DEPRECATED: no data source — all adapters return empty DataFrame
    partition_by="date",
    ttl_hours=0,
    schema={
        "date": "date",
        "symbol": "string",
        "name": "string",
        "time": "string",
        "change_pct": "float64",
        "reason": "string",
        "description": "string",
    },
    primary_key=["date", "symbol", "time"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_market_anomalies",
)

TECHNICAL_RANKING = CacheTable(
    name="technical_ranking",  # DEPRECATED: no data source — all adapters return empty DataFrame
    partition_by="date",
    ttl_hours=4,
    schema={
        "date": "date",
        "symbol": "string",
        "name": "string",
        "close": "float64",
        "change_pct": "float64",
        "ranking_type": "string",
    },
    primary_key=["date", "symbol", "ranking_type"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_technical_ranking",
)

PEER_COMPARISON = CacheTable(
    name="peer_comparison",  # DEPRECATED: no data source — all adapters return empty DataFrame
    partition_by="date",
    ttl_hours=24,
    schema={
        "date": "date",
        "symbol": "string",
        "comparison_type": "string",
        "peer_symbol": "string",
        "peer_name": "string",
        "indicator_value": "float64",
        "peer_indicator_value": "float64",
        "industry_avg": "float64",
    },
    primary_key=["date", "symbol", "comparison_type", "peer_symbol"],
    priority="P2",
    storage_layer="daily",
    frequency="daily",
    provider_method="get_peer_comparison",
)

TABLES.register(STOCK_MINUTE)
TABLES.register(CALL_AUCTION)
TABLES.register(ADJ_FACTOR)
TABLES.register(INDEX_MINUTE)
TABLES.register(INDEX_WEIGHT)
TABLES.register(CPI_DATA)
TABLES.register(PPI_DATA)
TABLES.register(PMI_INDEX)
TABLES.register(GDP_DATA)
TABLES.register(FOREIGN_TRADE)
TABLES.register(M2_SUPPLY)
TABLES.register(SOCIAL_FINANCING)
TABLES.register(SHIBOR_RATE)
TABLES.register(GOLD_PRICE)
TABLES.register(CRUDE_OIL)
TABLES.register(CURRENCY_EXCHANGE_RATE)
TABLES.register(MACRO_SERIES)
TABLES.register(LIMIT_UP_POOL)
TABLES.register(LIMIT_DOWN_POOL)
TABLES.register(LIMIT_STATS)
TABLES.register(BLOCK_DEAL_SUMMARY)
TABLES.register(MARKET_ANOMALIES)
TABLES.register(TECHNICAL_RANKING)
TABLES.register(PEER_COMPARISON)

# ==================== 新增补充表 ====================

STOCK_SUSPEND = CacheTable(
    name="stock_suspend",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "suspend_type": "string",
        "reason": "string",
        "resume_date": "date",
    },
    primary_key=["symbol", "date"],
    storage_layer="event",
    frequency="daily",
    provider_method="get_stock_suspend",
)

STK_LIMIT_PRICE = CacheTable(
    name="stk_limit_price",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "limit_up_price": "float64",
        "limit_down_price": "float64",
    },
    primary_key=["symbol", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_limit_price",
)

DAILY_BASIC = CacheTable(
    name="daily_basic",
    partition_by="date",
    ttl_hours=0,
    schema={
        "symbol": "string",
        "date": "date",
        "pe_ttm": "float64",
        "pe_lyr": "float64",
        "pb": "float64",
        "ps_ttm": "float64",
        "pcf_ttm": "float64",
        "dv_ratio": "float64",
        "dv_ttm": "float64",
        "total_mv": "float64",
        "circ_mv": "float64",
        "turnover_rate": "float64",
        "turnover_rate_f": "float64",
        "volume_ratio": "float64",
        "total_share": "float64",
        "float_share": "float64",
        "free_share": "float64",
    },
    primary_key=["symbol", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_daily_basic",
    custom_storage=True,
    merge_enabled=True,
)

INDEX_DAILY_BASIC = CacheTable(
    name="index_daily_basic",
    partition_by="date",
    ttl_hours=0,
    schema={
        "index_code": "string",
        "date": "date",
        "pe": "float64",
        "pb": "float64",
        "total_mv": "float64",
        "float_mv": "float64",
        "turnover_rate": "float64",
        "volume_ratio": "float64",
    },
    primary_key=["index_code", "date"],
    storage_layer="daily",
    frequency="daily",
    provider_method="get_index_daily_basic",
    storage_entity_col="index_code",
    custom_storage=True,
)

TABLES.register(STOCK_SUSPEND)
TABLES.register(STK_LIMIT_PRICE)
TABLES.register(DAILY_BASIC)
TABLES.register(INDEX_DAILY_BASIC)
