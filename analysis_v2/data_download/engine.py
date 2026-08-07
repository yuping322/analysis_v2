"""下载引擎：调度 TableDef.source 决定的输入来源，写入统一走 writer.py。

不变量（见 docs/plans/data_v2_migration_plan_20260803.md P1.2 的
test_engine_contains_no_table_names）：本文件不得出现任何具体表名或源名。
新增表只改 `schemas/contracts/<domain>.py`（加 TableDef）+ 可选
`data_v2/domains/<domain>.py`（例外覆盖），本文件零改动。

刻意精简：`download_and_write` 只是最小编排（fetch → write），不含增量
跳过/并发/重试——这些是生产环境必需的能力，但会让这个最小契约变复杂，
所以放在同目录下的 `production.py`（同样受这个文件头顶的不变量约束）里
作为一层可选的编排包装，不改这里的签名/行为。见
docs/plans/data_v2_migration_plan_20260803.md P4 "补齐生产能力" 执行记录。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .writer import write_table

if TYPE_CHECKING:
    from collections.abc import Sequence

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
    domains: Sequence[type] = (),
) -> int:
    """默认编排：fetch_table → write_table。

    `domains` 里如果有类定义了 `fetch_<table名>` 静态方法，优先用它——这是
    domains/<domain>.py 表达"默认编排不够用"的入口（例如某张行情表需要按
    多个维度多次调用 source 并分别落盘，不是单次 fetch+write）。按方法名反射
    查找，本文件因此不需要认识任何具体表名，符合
    test_engine_contains_no_table_names 的不变量。
    """
    for domain_cls in domains:
        override = domain_cls.__dict__.get(f"fetch_{td.name}")
        if override is not None:
            return int(override.__func__(source, manager, ctx))
    raw = fetch_table(td, source, manager, ctx)
    return write_table(manager, td, raw)
