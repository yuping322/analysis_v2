"""数据下载模块 — 下载引擎（P6-B3 并入，原 `data_download_v2`）+ 派生数据
写入辅助（consensus_snapshot/data_writer/normalizers）。

2026-08-12：`compute_derived_columns.py`（DuckDB 批量计算 stock_valuation/
stock_daily 衍生列，是业务计算而非下载）迁到
`analysis_v2/factor_batch/derived_columns.py`，不再属于 Layer 0。

P6-B1（2026-08-07）：`downloader.py`（`DataDownloader`/`sync`）、
`fetcher.py`（`DataFetcher`）、`plans.py`（`PLANS`/`get_plan`/`list_plans`/
`preview_plan`）、`cli.py` 已删除——CLI 下载入口统一到
``analysis-v2 data sync``（见 `analysis_v2/cli_commands/data.py`）。

P6-B3（2026-08-07）：`data_download_v2`（`context`/`engine`/`incremental`/
`plan`/`production`/`retry`/`source`/`writer`）并入本包，`_v2` 后缀退役
——迁移期间用后缀区分新旧两条链路，旧链路（上面四个文件）已删，不再需要
这个信号。加表/加源不改这几个文件——见
docs/design/data_v2_and_data_download_v2_20260803.md §6.2 的不变量。见
docs/plans/data_v2_migration_plan_20260803.md P6-B3 执行记录。
"""

from __future__ import annotations

from .context import FetchContext
from .engine import download_and_write, fetch_table
from .normalizers import DataNormalizer
from .plan import PlanConflictError, build_sync_plan_stages
from .production import download_and_write_managed
from .source import DownloadSource
from ..core.store.writer import write_table

__all__ = [
    "DataNormalizer",
    "DownloadSource",
    "FetchContext",
    "PlanConflictError",
    "build_sync_plan_stages",
    "download_and_write",
    "download_and_write_managed",
    "fetch_table",
    "write_table",
]
