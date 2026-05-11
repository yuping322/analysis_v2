"""数据下载模块 — 从数据源下载原始数据并存储到 Parquet 缓存

Usage:
    python -m analysis_v2.data_download.cli --date 2026-04-28
    python -m analysis_v2.data_download.cli --backfill --years 5
"""

from __future__ import annotations

from .fetcher import DataFetcher
from .normalizers import DataNormalizer

__all__ = [
    "DataFetcher",
    "DataNormalizer",
]
