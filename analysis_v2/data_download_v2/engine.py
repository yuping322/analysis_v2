"""下载引擎：调度 TableDef.source 决定的输入来源，写入统一走 writer.py。

不变量（见 docs/plans/data_v2_migration_plan_20260803.md P1.2 的
test_engine_contains_no_table_names）：本文件不得出现任何具体表名或源名。
新增表只改 `schemas/contracts/<domain>.py`（加 TableDef）+ 可选
`data_v2/domains/<domain>.py`（例外覆盖），本文件零改动。

刻意精简：增量跳过、并发、限频、重试、切源仍是 fetcher.py 的能力，留给
P4 迁移真实 domain 时按需搬运并用真实表验证（见执行计划 P1.2）。这里先
证明"TableDef.source → 输入 → transform → 写"这条链的形状能跑通。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .writer import write_table

if TYPE_CHECKING:
    import pandas as pd

    from ..core.store.manager import StoreManager
    from ..schemas.base import TableDef
    from .context import FetchContext
    from .source import DownloadSource


def fetch_table(
    td: TableDef,
    source: DownloadSource | None,
    manager: StoreManager,
    ctx: FetchContext,
) -> pd.DataFrame:
    """按 `td.source` 决定输入：remote → 走 DownloadSource；否则读已落盘的
    上游表（本地计算/转换的输入）。"""
    if td.source == "remote":
        if source is None:
            raise ValueError(f"table {td.name!r} 的 source='remote' 但未提供 DownloadSource")
        return source.fetch(td.name, ctx.start, ctx.end, ctx.symbols)
    return manager.read(td.source)


def download_and_write(
    td: TableDef,
    source: DownloadSource | None,
    manager: StoreManager,
    ctx: FetchContext,
) -> int:
    raw = fetch_table(td, source, manager, ctx)
    return write_table(manager, td, raw)
