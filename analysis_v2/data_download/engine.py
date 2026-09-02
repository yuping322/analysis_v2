"""下载引擎：调度 TableDef.source 决定的输入来源，写入统一走 writer.py。

不变量（见 docs/plans/data_v2_migration_plan_20260803.md P1.2 的
test_engine_contains_no_table_names）：本文件不得出现任何具体表名或源名。
新增表只改 `schemas/contracts/<domain>.py`（加 TableDef）+ 可选
`data/domains/<domain>.py`（例外覆盖），本文件零改动。

刻意精简：`download_and_write` 只是最小编排（fetch → write），不含增量
跳过/并发/重试——这些是生产环境必需的能力，但会让这个最小契约变复杂，
所以放在同目录下的 `production.py`（同样受这个文件头顶的不变量约束）里
作为一层可选的编排包装，不改这里的签名/行为。见
docs/plans/data_v2_migration_plan_20260803.md P4 "补齐生产能力" 执行记录。
"""

from __future__ import annotations

import inspect
from functools import cache
from typing import TYPE_CHECKING, Any

from ..core.store.writer import write_table


@cache
def _fetch_accepts_manager(fetch_fn: Any) -> bool:
    try:
        return "manager" in inspect.signature(fetch_fn).parameters
    except (TypeError, ValueError):
        return False


def _source_accepts_manager(source: Any) -> bool:
    """这个 Source 的 `fetch()` 认不认 `manager` 参数（可选协议扩展）。"""
    return _fetch_accepts_manager(type(source).fetch)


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
            raise ValueError(
                f"table {td.name!r} 的 source='remote' 但未提供 DownloadSource"
            )
        # manager 透传给 Source：少数表需要先读已落盘的上游表才知道该请求
        # 什么（哪些表属于这类由 Source 侧的 fetcher 自己决定，本文件不认识
        # 任何表名），见 DownloadSource.fetch 的 manager 说明。
        #
        # `manager` 是 2026-08-12 才加进协议的可选参数，此前实现的 Source
        # （包括测试里的假 Source）签名里没有它。无条件传会把它们全部打成
        # TypeError，所以按签名决定传不传——老实现照旧工作，只是拿不到
        # manager（与加这个参数之前的行为完全一致）。
        if _source_accepts_manager(source):
            return source.fetch(
                td.name, ctx.start, ctx.end, ctx.symbols, manager=manager
            )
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

    多个 domain 类都定义了同一个 `fetch_<table名>` 时直接抛错，不取第一个——
    与读侧 `data/mixin.py::_flatten_overrides` 用同一套"覆盖必须唯一"规则
    （见 docs/design/table_contract_dispatch_consolidation_20260902.md）。
    """
    method_name = f"fetch_{td.name}"
    matches = [
        (domain_cls.__name__, domain_cls.__dict__[method_name])
        for domain_cls in domains
        if method_name in domain_cls.__dict__
    ]
    if len(matches) > 1:
        owners = ", ".join(name for name, _ in matches)
        msg = (
            f"{method_name!r} 在 {owners} 里都有定义——覆盖必须唯一，"
            f"旧实现是静默取第一个，重名是无声的行为丢失。"
        )
        raise ValueError(msg)
    if matches:
        return int(matches[0][1].__func__(source, manager, ctx))
    raw = fetch_table(td, source, manager, ctx)
    return write_table(manager, td, raw)
