"""因子计算数据读取封装

Contract: This module provides READ-ONLY access to cached market data.
计算核心 (pipeline.py) 只读 Parquet 文件，不触发数据下载。
数据下载的编排由 CLI 层 (cli.py) 负责，计算前自动完成。
"""

from __future__ import annotations

from pathlib import Path

from ..core.config import CACHE_DIR
from ..data.abstract_data_source import DataSourceContext
from ..data_v2 import View, build_production_view

DEFAULT_DATA_DIR = str(CACHE_DIR / "market_data")


def init_data_source(data_dir: str = DEFAULT_DATA_DIR) -> View:
    """Initialize read-only data source for factor computation.

    Creates a `View`（`data_v2`）that reads ONLY from cached Parquet files
    on disk. This function MUST NOT trigger any data download or import
    any data_download module. P5 读取切换（2026-08-06）：原来是
    `StorageDataSource`，现在切到 `View`——两者语义一致（只读本地缓存，
    无联网兜底），见 docs/plans/data_v2_migration_plan_20260803.md P5。
    """
    market = Path(data_dir)
    if not market.exists():
        raise FileNotFoundError(
            f"Market data directory not found: {data_dir}\n"
            f"请先运行 data_download 下载数据。"
        )
    ds = build_production_view(base_dir=data_dir)
    DataSourceContext.set_data_source(ds)
    return ds


def has_data(data_dir: str = DEFAULT_DATA_DIR) -> bool:
    market = Path(data_dir)
    return market.exists() and any(market.iterdir())
