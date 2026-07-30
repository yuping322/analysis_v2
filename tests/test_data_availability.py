"""P0/P1 表必须有可达的 fetcher handler —— Phase 0.4
（docs/plans/data_layer_workplan_20260729.md）。

用 DataFetcher._get_handler()（真实分发函数：优先 _table_handlers 显式注册，
其次 _auto_handler 按 provider_method 自动生成）而不是直接读 _table_handlers
字典，避免把"走 auto_handler 覆盖"误判成"没有 handler"的假阳性。

P2（37 张）不强制：按项目惯例是探索性/低优先级表，允许注册了但暂缓接入 sync。
"""

from __future__ import annotations

import tempfile

import pytest

from analysis_v2.core.schemas import TABLES
from analysis_v2.data_download.fetcher import DataFetcher


@pytest.fixture(scope="module")
def fetcher():
    with tempfile.TemporaryDirectory() as d:
        yield DataFetcher(base_dir=d)


def test_p0_p1_tables_have_a_reachable_handler(fetcher):
    offenders = []
    for name, t in sorted(TABLES.list_all().items()):
        if t.priority not in ("P0", "P1"):
            continue
        if not t.provider_method:
            # 无 provider_method 的表（如按需实时拉、custom_storage 写入）
            # 不走 fetcher 统一 dispatch，不在本测试范围内。
            continue
        handler = fetcher._get_handler(name)
        if handler is None:
            offenders.append(f"{name} (priority={t.priority}, provider_method={t.provider_method})")
    assert not offenders, (
        "以下 P0/P1 表注册了 provider_method 但 fetcher 找不到 handler"
        "（既未显式 @register_handler，也不满足 _auto_handler 的自动生成条件）：\n  "
        + "\n  ".join(offenders)
    )


def test_registered_tables_are_not_orphaned_from_schema_registry():
    """_table_handlers 里的每个表名都应该是已注册的 CacheTable（防止改名漏改）。"""
    from analysis_v2.data_download.fetcher import _table_handlers

    ts = TABLES.list_all()
    orphans = sorted(h for h in _table_handlers if h not in ts)
    assert not orphans, (
        f"这些 fetcher handler 对应的表名在 TABLES 里找不到注册："
        f"{orphans}（表被重命名/删除时 handler 没有同步改）"
    )
