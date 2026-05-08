"""因子计算数据读取封装"""
from __future__ import annotations

from pathlib import Path
from ..data.abstract_data_source import DataSourceContext
from ..data.storage import StorageDataSource
from ..data_fetch.schemas import TABLES
from ..core.config import CACHE_DIR


DEFAULT_DATA_DIR = str(CACHE_DIR / "market_data")


def init_data_source(data_dir: str = DEFAULT_DATA_DIR) -> StorageDataSource:
    market = Path(data_dir)
    if not market.exists():
        raise FileNotFoundError(
            f"Market data directory not found: {data_dir}\n"
            f"请先运行 data_fetch 下载数据。"
        )
    ds = StorageDataSource(data_dir, table_registry=TABLES)
    DataSourceContext.set_data_source(ds)
    return ds


def has_data(data_dir: str = DEFAULT_DATA_DIR) -> bool:
    market = Path(data_dir)
    return market.exists() and any(market.iterdir())
