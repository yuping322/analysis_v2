"""NewsEventMixin 的 TableDef/OperationDef 契约（由 mixin_schema_unification 迁移生成）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from analysis_v2.schemas.base import OperationDef, RetrySpec, SyncSpec, TableDef

_2D_AGO_UTC = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d")

TABLES = [
    # concept_sentiment/industry_news_sentiment/news_sentiment_daily/news_raw
    # （四张表，本文件里不连续，见各自declaration前的简短提示）都没有
    # data_v2 Source：读了 storage.py 里对应的 StorageDataSource 方法真实
    # 实现，全部是 `self._manager.read("<同名表>", ...)`——直接读表本身，
    # 数据由独立于 data_download/data_download_v2 的流水线写入
    # （情感打分三张见 scripts/news_sentiment/daily_collect.py；news_raw 见
    # data/news/raw_collector.py），不是 tushare/akshare adapter 的方法。
    # 这不是"读上游表做 transform"（有明确上游表可指定 source=），是数据来自
    # 整套独立流水线——现有 TableDef.source 的两种模式（remote /
    # "<table>+transform"）都表达不了，需要架构层决定是否扩展设计。见
    # docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
    TableDef(
        name="concept_sentiment",
        schema={
            "concept": "string",
            "date": "date",
            "mention_count": "int64",
            "heat_ratio": "float64",
            "related_stocks": "string",
            "stock_count": "int64",
            "sentiment_mean": "float64",
            "_source": "string",
        },
        primary_key=["concept", "date"],
        sync=(
            SyncSpec(plan="news", stage=1, symbols=None, start=_2D_AGO_UTC, workers=1),
        ),
        route_category="news_event",
        ttl_hours=72,
        priority="P2",
        skip_cache=True,
        provider_method=None,
        api_expose=False,
        # 2026-09-02 修：schema 里没有 symbol 列（实体是 concept），默认值
        # "symbol" 会让通用 _default_reader 生成 where["symbol"]=...，
        # 悄悄按一个不存在的列过滤。此前被 NewsEventDataMixin.
        # get_concept_sentiment 挡住所以无害，见
        # docs/design/table_contract_dispatch_consolidation_20260902.md B3。
        storage_entity_col=None,
    ),
    # 无 Source：数据来自独立流水线，原因见本文件 concept_sentiment 处的注释。
    TableDef(
        name="industry_news_sentiment",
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
        },
        primary_key=["industry", "date"],
        sync=(
            SyncSpec(plan="news", stage=1, symbols=None, start=_2D_AGO_UTC, workers=1),
        ),
        route_category="news_event",
        ttl_hours=72,
        priority="P2",
        skip_cache=True,
        provider_method=None,
        api_expose=False,
        # 2026-09-02 修：schema 里没有 symbol 列（实体是 industry），理由同
        # concept_sentiment 处的注释，见
        # docs/design/table_contract_dispatch_consolidation_20260902.md B3。
        storage_entity_col=None,
    ),
    # 无 Source：数据来自独立流水线（data/news/raw_collector.py），原因见
    # 本文件 concept_sentiment 处的注释。
    TableDef(
        name="news_raw",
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
        storage_entity_col=None,
        ttl_hours=1,
        priority="P1",
        provider_method=None,
        api_expose=False,
    ),
    TableDef(
        name="analyst_report",
        schema={
            "symbol": "string",
            "pub_date": "date",
            "title": "string",
            "broker": "string",
            "rating": "string",
            "url": "string",
            "_source": "string",
        },
        primary_key=["symbol", "pub_date", "broker"],
        partition_by="pub_date",
        route_category="news_event",
        ttl_hours=720,
        storage_layer="event",
        priority="P2",
        concurrent_fetch=True,
        fetch_workers=4,
        fetch_batch_size=100,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    TableDef(
        name="eco_calendar",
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
        sync=(
            SyncSpec(
                plan="event", stage=9, symbols=None, start="2024-01-01", workers=1
            ),
        ),
        route_category="news_event",
        ttl_hours=2160,
        priority="P2",
        storage_entity_col=None,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    TableDef(
        name="insider_trade",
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
        },
        primary_key=["symbol", "trade_date", "trader_name"],
        partition_by="trade_date",
        route_category="news_event",
        ttl_hours=720,
        storage_layer="event",
        priority="P2",
        concurrent_fetch=True,
        fetch_workers=4,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    TableDef(
        name="major_contract",
        schema={
            "symbol": "string",
            "announce_date": "date",
            "contract_type": "string",
            "contract_name": "string",
            "contract_amount": "float64",
            "revenue_ratio": "float64",
            "counterpart": "string",
            "_source": "string",
        },
        primary_key=["symbol", "announce_date", "contract_name"],
        partition_by="announce_date",
        route_category="news_event",
        ttl_hours=720,
        storage_layer="event",
        priority="P2",
        concurrent_fetch=True,
        fetch_workers=4,
        fetch_batch_size=100,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    TableDef(
        name="news_flash",
        schema={
            "pub_date": "date",
            "pub_time": "string",
            "title": "string",
            "content": "string",
            "source": "string",
            "source_id": "string",
        },
        primary_key=["pub_date", "source_id"],
        partition_by="pub_date",
        route_category="news_event",
        ttl_hours=72,
        priority="P2",
        storage_entity_col=None,
        timeout=30.0,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    # 无 Source：数据来自独立流水线，原因见本文件 concept_sentiment 处的
    # 注释。provider_method="get_news_sentiment_daily" 在两个 adapter 里都
    # "存在"，但方法体只是 `StorageDataSource().get_news_sentiment_daily(...)`
    # ——转发到本地缓存读取，不是远程调用，不能算真实实现。
    TableDef(
        name="news_sentiment_daily",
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
        },
        primary_key=["symbol", "date"],
        route_category="news_event",
        ttl_hours=72,
        priority="P1",
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
    ),
    TableDef(
        name="stock_announcement",
        schema={
            "symbol": "string",
            "announce_date": "date",
            "title": "string",
            "category": "string",
            "url": "string",
            "_source": "string",
        },
        primary_key=["symbol", "announce_date", "title"],
        partition_by="announce_date",
        route_category="news_event",
        ttl_hours=720,
        storage_layer="event",
        priority="P2",
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    TableDef(
        name="stock_hot_rank",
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
        route_category="news_event",
        priority="P2",
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
    ),
    TableDef(
        name="stock_news",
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
        partition_by="pub_date",
        route_category="news_event",
        ttl_hours=72,
        priority="P2",
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
]

OPERATIONS = [
    # interactive_qa / policy_news 的 CacheTable 已于 2026-07-29 取消注册
    # （main 分支 docs/plans/data_layer_workplan_20260729.md Phase 2.4：数据
    # 稀疏 + 需 NLP 管线才有分析价值）；方法本身仍路由/暴露，只是不再落盘，
    # 因此在这里降级为 OperationDef 而不是 TableDef。
    OperationDef(
        method="get_interactive_qa",
        route_category="news_event",
        skip_cache=False,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    OperationDef(
        method="get_policy_news",
        route_category="news_event",
        skip_cache=False,
        retry=RetrySpec(max_retries=2, backoff=1.0, backoff_factor=2.0),
    ),
    OperationDef(
        method="get_realtime_hot",
        route_category="news_event",
        skip_cache=True,
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
    ),
    OperationDef(
        method="get_realtime_news",
        route_category="news_event",
        skip_cache=True,
        retry=RetrySpec(max_retries=1, backoff=0.5, backoff_factor=1.5),
    ),
]
