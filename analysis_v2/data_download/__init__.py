"""数据下载模块 — 从数据源下载原始数据并存储到 Parquet 缓存

Usage:
    from analysis_v2.data_download import sync, list_plans, preview_plan

    result = sync("daily")                  # 同步每日数据
    result = sync("all", dry_run=True)      # 预览完整同步计划

CLI 入口统一在 ``analysis-v2 data sync/fetch/backfill`` 下
（见 analysis_v2/cli_commands/data.py），本包不再自带 cli.py。
"""

from __future__ import annotations

from .downloader import DataDownloader, sync
from .fetcher import DataFetcher, default_staged_plan
from .normalizers import DataNormalizer
from .plans import PLANS, get_plan, list_plans, preview_plan

__all__ = [
    "PLANS",
    "DataDownloader",
    "DataFetcher",
    "DataNormalizer",
    "default_staged_plan",
    "get_plan",
    "list_plans",
    "preview_plan",
    "sync",
]
