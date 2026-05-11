"""向后兼容包装层 — 重新导出 data_download 模块

数据下载功能已迁移至 data_download/。
此模块保留用于向后兼容，新代码请直接使用 data_download。
"""

from __future__ import annotations

from ..data_download.fetcher import DataFetcher
from ..data_download.normalizers import DataNormalizer
from .schemas import TABLES, get_table_schema, list_tables

__all__ = [
    "TABLES",
    "DataFetcher",
    "DataNormalizer",
    "get_table_schema",
    "list_tables",
]
