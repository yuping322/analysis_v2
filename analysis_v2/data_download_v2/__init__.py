"""data_download_v2：下载引擎。加表/加源不改这个包——见
docs/design/data_v2_and_data_download_v2_20260803.md §6.2 的不变量。
"""

from __future__ import annotations

from .context import FetchContext
from .engine import download_and_write, fetch_table
from .plan import PlanConflictError, build_sync_plan_stages
from .production import download_and_write_managed
from .source import DownloadSource
from .writer import write_table

__all__ = [
    "DownloadSource",
    "FetchContext",
    "PlanConflictError",
    "build_sync_plan_stages",
    "download_and_write",
    "download_and_write_managed",
    "fetch_table",
    "write_table",
]
