"""tests/data/providers 共享 fixture。

用合成 `TableRegistry` + `tmp_path` 上的 `StoreManager` 搭出四张 Provider
依赖的表（`stock_info` / `index_weight` / `industry` / `daily_basic`），
只声明 Provider 实际用到的列，字段名/分区键与真实
`analysis_v2/schemas/contracts/*.py` 保持一致（`fetch_date`/`date` 分区、
symbol 主键等）。跟 `tests/core/test_store_manager_merge_policy.py` 的
写法一致——不拉全量真实 schema 注册表，保持测试隔离、快速、可控。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from analysis_v2.core.store.manager import StoreManager
from analysis_v2.schemas.base import CacheTable, TableRegistry

if TYPE_CHECKING:
    import pandas as pd


@pytest.fixture
def registry() -> TableRegistry:
    reg = TableRegistry()
    reg.register(
        CacheTable(
            name="stock_info",
            partition_by="fetch_date",
            ttl_hours=720,
            storage_layer="meta",
            schema={
                "symbol": "string",
                "name": "string",
                "list_date": "date",
                "delist_date": "date",
                "special_name": "string",
                "fetch_date": "date",
            },
            primary_key=["symbol", "fetch_date"],
        )
    )
    reg.register(
        CacheTable(
            name="index_weight",
            partition_by="date",
            ttl_hours=720,
            storage_layer="daily",
            schema={
                "index_code": "string",
                "date": "date",
                "symbol": "string",
                "weight": "float64",
            },
            primary_key=["index_code", "date", "symbol"],
        )
    )
    reg.register(
        CacheTable(
            name="industry",
            partition_by="fetch_date",
            ttl_hours=720,
            storage_layer="meta",
            schema={
                "symbol": "string",
                "industry_l1": "string",
                "industry_l2": "string",
                "industry_l3": "string",
                "fetch_date": "date",
            },
            primary_key=["symbol", "fetch_date"],
        )
    )
    reg.register(
        CacheTable(
            name="daily_basic",
            partition_by="date",
            ttl_hours=24,
            storage_layer="daily",
            schema={
                "symbol": "string",
                "date": "date",
                "total_mv": "float64",
            },
            primary_key=["symbol", "date"],
        )
    )
    return reg


@pytest.fixture
def manager(tmp_path, registry) -> StoreManager:
    return StoreManager(tmp_path, table_registry=registry)


def _write_snapshots(
    manager: StoreManager, table: str, df: pd.DataFrame, partition_col: str
) -> None:
    """按 `partition_col` 分组逐个 partition_value 写入。

    用 `upsert_write`（不是 `write`）：多次调用可能落到同一个
    partition_value（如同一天既写 csi300 又写 csi_all，两者共享
    `index_weight` 表的 `date=` 分区目录）。`write()` 是整分区覆盖，
    后一次调用会把前一次已写入的数据连同它的 parquet 文件一起清空重写；
    `upsert_write` 按主键 coalesce 合并，同一分区多次追加互不冲突，
    这也更贴近真实同步管道里"同一天分多批写同一张表"的行为。
    """
    for value, part in df.groupby(partition_col):
        manager.upsert_write(table, part.copy(), partition_value=str(value))


@pytest.fixture
def write_snapshots():
    """作为 fixture 暴露 `_write_snapshots`——避免跨测试文件 `from
    tests.data.providers.conftest import ...`（`tests/data/` 没有
    `__init__.py`，不是稳定可 import 的包路径），用 pytest 常规的 fixture
    注入代替。"""
    return _write_snapshots
