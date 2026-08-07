"""数据下载模块 — 派生数据计算/写入辅助（compute_derived_columns/
compute_index_valuation/consensus_snapshot/data_writer/normalizers）。

P6-B1（2026-08-07）：`downloader.py`（`DataDownloader`/`sync`）、
`fetcher.py`（`DataFetcher`）、`plans.py`（`PLANS`/`get_plan`/`list_plans`/
`preview_plan`）、`cli.py` 已删除——CLI 下载入口统一到
``analysis-v2 data sync``（见 `analysis_v2/cli_commands/data.py`），走
`data_v2`/`data_download_v2` 新链路，不再有第二套下载编排实现。见
docs/plans/data_v2_migration_plan_20260803.md P6-B1 执行记录。
"""

from __future__ import annotations

from .normalizers import DataNormalizer

__all__ = [
    "DataNormalizer",
]
