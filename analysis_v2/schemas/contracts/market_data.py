"""MarketDataMixin 的 TableDef/OperationDef 契约（由 mixin_schema_unification 迁移生成）。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from analysis_v2.schemas.base import OperationDef, RetrySpec, SyncSpec, TableDef

if TYPE_CHECKING:
    import pandas as pd

_TODAY_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _fill_missing_daily_derived_fields(df: pd.DataFrame) -> pd.DataFrame:
    """补算缺失的 pre_close/change/change_pct/amplitude（不覆盖已有值）。

    data_v2 专用（`TableDef.transform`，旧 AutoRegistry/CacheTable 路径不读取）。
    延迟 import：`core.store.normalize` 依赖 pandas，本文件属于零依赖的
    schemas 包（见 schemas/base.py 头部注释），只有真正调用这个函数时才
    需要 pandas——不同数据源对 stock_daily 提供的字段完整度不同（Tushare
    的 pro.daily() 直接给 pre_close/change/change_pct；AKShare 新浪端点
    不给），统一在这里补，Source 本身不做派生列计算。见
    docs/design/data_v2_and_data_download_v2_20260803.md §4、§7.1，
    docs/plans/data_v2_migration_plan_20260803.md P3 执行记录。
    """
    from analysis_v2.core.store.normalize import compute_missing_derived_fields  # noqa: PLC0415

    return compute_missing_derived_fields(df)

TABLES = [
    # call_auction 两个源都没有可用实现，但原因不一样：tushare 侧真实调用
    # `pro.stk_auction()` 返回"抱歉，您没有接口(stk_auction)访问权限"（P2
    # 阶段用真实凭证验证过，见 data_v2/sources/tushare.py 头部注释）——是
    # 当前 token 的套餐/权限等级不含这个端点，换一个权限更高的 token 才能
    # 解决，不会随时间/配额窗口恢复；akshare 侧
    # akshare_adapter.py::get_call_auction 是打印警告后返回空表的桩函数
    # （"AKShare 不支持集合竞价数据"），没有真实实现。
    TableDef(
        name="call_auction",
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
        sync=(
            SyncSpec(
                plan="event", stage=3, symbols="all", start="2026-04-01", workers=1
            ),
        ),
        route_category="trading_events",
        custom_storage=True,
        timeout=20.0,
    ),
    TableDef(
        name="market_spot",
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
            "_source": "string",
        },
        primary_key=["symbol", "date"],
        sync=(
            SyncSpec(plan="event", stage=7, symbols="all", start=_TODAY_UTC, workers=1),
        ),
        route_category="auxiliary",
        custom_storage=True,
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
    ),
    # stk_limit_price（provider_method="get_limit_price"）：两个 adapter
    # 文件（tushare_adapter.py / akshare_adapter.py）grep 不到任何
    # get_limit_price 方法，`docs/reference/table_inventory.csv` 的
    # sources_implementing 也是空——不是漏做，是真的没有对应实现。
    TableDef(
        name="stk_limit_price",
        schema={
            "symbol": "string",
            "date": "date",
            "limit_up_price": "float64",
            "limit_down_price": "float64",
            "_source": "string",
        },
        primary_key=["symbol", "date"],
        sync=(
            SyncSpec(
                plan="event", stage=2, symbols="all", start="2025-01-01", workers=2
            ),
        ),
        provider_method="get_limit_price",
        api_expose=False,
    ),
    TableDef(
        name="stock_daily",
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
        sync=(
            SyncSpec(
                plan="daily", stage=1, symbols="all", start="2020-01-01", workers=4
            ),
        ),
        route_category="daily_ohlcv",
        custom_storage=True,
        session_cache_enabled=True,
        merge_enabled=True,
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
        flatten_key="daily",
        timeout=10.0,
        retry=RetrySpec(max_retries=0, backoff=0.5, backoff_factor=1.0),
        transform=_fill_missing_daily_derived_fields,
    ),
    TableDef(
        name="stock_minute",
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
            "_source": "string",
        },
        primary_key=["symbol", "date", "time", "freq"],
        route_category="daily_ohlcv",
        custom_storage=True,
        # sync=()（没有批量下载计划）是因为分钟线数据量太大不能全市场预下载，
        # 不是"这张表不需要本地存储"——access="live_cached" 才是这层意图的
        # 显式表达：查过的 (symbol, date) 落盘，重复查询不用再打上游。
        # 见 docs/plans/data_v2_migration_plan_20260803.md P5 "日内数据" 讨论。
        access="live_cached",
    ),
    TableDef(
        name="stock_monthly",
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
            "_source": "string",
        },
        primary_key=["symbol", "date", "adjust"],
        frequency="monthly",
        custom_storage=True,
        flatten_enabled=True,
        flatten_max_lag=60,
        flatten_fields=["close", "open", "high", "low", "volume", "amount"],
        flatten_key="monthly",
        api_expose=False,
    ),
    # stock_suspend（provider_method="get_stock_suspend"）：同 stk_limit_price
    # ——两个 adapter 文件都没有对应方法，table_inventory.csv 的
    # sources_implementing 也是空，没有真实数据源可迁。
    TableDef(
        name="stock_suspend",
        schema={
            "symbol": "string",
            "date": "date",
            "suspend_type": "string",
            "reason": "string",
            "resume_date": "date",
        },
        primary_key=["symbol", "date"],
        storage_layer="event",
        api_expose=False,
    ),
    TableDef(
        name="stock_weekly",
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
            "_source": "string",
        },
        primary_key=["symbol", "date", "adjust"],
        frequency="weekly",
        custom_storage=True,
        flatten_enabled=True,
        flatten_max_lag=120,
        flatten_fields=["close", "open", "high", "low", "volume", "amount"],
        flatten_key="weekly",
        api_expose=False,
    ),
]

OPERATIONS: list[OperationDef] = []
