"""因子计算数据读取封装

Contract: This module provides READ-ONLY access to cached market data.
计算核心 (pipeline.py) 只读 Parquet 文件，不触发数据下载。
数据下载的编排由 CLI 层 (cli.py) 负责，计算前自动完成。
"""

from __future__ import annotations

from pathlib import Path

from ..core.config import CACHE_DIR
from analysis_v2.schemas import TABLES
from ..data.abstract_data_source import DataSourceContext
from ..data.storage import StorageDataSource

DEFAULT_DATA_DIR = str(CACHE_DIR / "market_data")


def init_data_source(data_dir: str = DEFAULT_DATA_DIR) -> StorageDataSource:
    """Initialize read-only data source for factor computation.

    Creates a StorageDataSource that reads ONLY from cached Parquet files
    on disk. This function MUST NOT trigger any data download or import
    any data_download module.
    """
    market = Path(data_dir)
    if not market.exists():
        raise FileNotFoundError(
            f"Market data directory not found: {data_dir}\n"
            f"请先运行 data_download 下载数据。"
        )
    ds = StorageDataSource(data_dir, table_registry=TABLES)
    DataSourceContext.set_data_source(ds)
    return ds


def has_data(data_dir: str = DEFAULT_DATA_DIR) -> bool:
    market = Path(data_dir)
    return market.exists() and any(market.iterdir())
