"""TradingEventMixin 的 TableDef/OperationDef 契约（由 mixin_schema_unification 迁移生成）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from analysis_v2.schemas.base import OperationDef, RetrySpec, SyncSpec, TableDef

if TYPE_CHECKING:
    import pandas as pd


def _assign_rank_within_date(df: pd.DataFrame) -> pd.DataFrame:
    """按 date 分组补 rank（同一 symbol 当天可能有多条上榜记录，主键靠 rank
    去重）——旧 adapter（tushare_adapter.py::get_dragon_tiger_list、
    akshare_adapter.py::get_block_deal）都从未产出这一列，是 data_v2 新加的
    分区键完整性要求，不是旧代码里的派生计算逻辑，因此用真实 API 返回的行序
    直接编号，不重新排序（真实数据已按上榜显著性排列，见
    docs/plans/data_v2_migration_plan_20260803.md P4 执行记录）。

    延迟 import：schemas 包本身零依赖，只有真正调用时才需要 pandas（同
    market_data.py::_fill_missing_daily_derived_fields 的写法）。
    """
    if "rank" in df.columns and df["rank"].notna().all():
        return df
    df = df.copy()
    df["rank"] = df.groupby("date").cumcount() + 1
    return df


TABLES = [
    TableDef(
        name="block_deal_summary",
        schema={
            "date": "date",
            "index_close": "float64",
            "index_change_pct": "float64",
            "total_amount": "float64",
            "premium_amount": "float64",
            "premium_ratio": "float64",
            "discount_amount": "float64",
            "discount_ratio": "float64",
            "_source": "string",
        },
        primary_key=["date"],
        sync=(
            SyncSpec(
                plan="event", stage=4, symbols="all", start="2026-01-01", workers=1
            ),
        ),
        route_category="trading_events",
        storage_entity_col=None,
    ),
    TableDef(
        name="block_trade",
        schema={
            "date": "date",
            "symbol": "string",
            "name": "string",
            "price": "float64",
            "close": "float64",
            "change_pct": "float64",
            "volume": "float64",
            "amount": "float64",
            "amount_to_float_ratio": "float64",
            "trade_count": "int64",
            "premium_rate": "float64",
            "buyer_broker": "string",
            "seller_broker": "string",
            "rank": "int64",
            "_source": "string",
        },
        primary_key=["date", "symbol", "rank"],
        sync=(
            SyncSpec(
                plan="event", stage=4, symbols="all", start="2026-01-01", workers=1
            ),
        ),
        route_category="trading_events",
        provider_method="get_block_deal",
        transform=_assign_rank_within_date,
    ),
    TableDef(
        name="dragon_tiger",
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
        sync=(
            SyncSpec(
                plan="event", stage=6, symbols="all", start="2026-01-01", workers=2
            ),
        ),
        route_category="trading_events",
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
        provider_method="get_dragon_tiger_list",
        transform=_assign_rank_within_date,
    ),
    TableDef(
        name="dragon_tiger_detail",
        schema={
            "date": "date",
            "symbol": "string",
            "broker": "string",
            "buy_amount": "float64",
            "sell_amount": "float64",
            "net_amount": "float64",
            "type": "string",
            "_source": "string",
        },
        primary_key=["date", "symbol", "broker", "type"],
        sync=(
            SyncSpec(
                plan="event", stage=6, symbols="all", start="2026-01-01", workers=2
            ),
        ),
        route_category="trading_events",
        timeout=600.0,
        provider_method="get_dragon_tiger_summary",
    ),
    TableDef(
        name="limit_data",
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
        route_category="trading_events",
        timeout=120.0,
        retry=RetrySpec(max_retries=1, backoff=1.0, backoff_factor=2.0),
        provider_method="get_limit_list",
        aliases=("get_limit_up_pool", "get_limit_down_pool"),
    ),
    TableDef(
        name="limit_down_pool",
        schema={
            "date": "date",
            "symbol": "string",
            "name": "string",
            "limit_time": "string",
            "limit_reason": "string",
            "turnover_rate": "float64",
            "_source": "string",
        },
        primary_key=["date", "symbol"],
        sync=(
            SyncSpec(
                plan="event", stage=1, symbols="all", start="2026-01-01", workers=1
            ),
        ),
        route_category="trading_events",
        custom_storage=True,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    TableDef(
        name="limit_stats",
        schema={
            "date": "date",
            "limit_up_count": "int64",
            "limit_down_count": "int64",
            "break_upboard_count": "int64",
            "break_downboard_count": "int64",
            "_source": "string",
        },
        primary_key=["date"],
        route_category="trading_events",
        storage_entity_col=None,
    ),
    TableDef(
        name="limit_up_pool",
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
        sync=(
            SyncSpec(
                plan="event", stage=1, symbols="all", start="2026-01-01", workers=1
            ),
        ),
        route_category="trading_events",
        custom_storage=True,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
]

OPERATIONS = [
    OperationDef(
        method="get_block_trade",
        route_category="trading_events",
        skip_cache=False,
        api_expose=False,
    ),
    OperationDef(
        method="get_limit_up_pool_detailed",
        api_expose=False,
    ),
    OperationDef(
        method="get_market_anomalies",
        route_category="trading_events",
        skip_cache=False,
    ),
]
