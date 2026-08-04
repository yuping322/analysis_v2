"""data_v2 唯一基础设施文件：DomainMixin 基类 + TableDef 驱动的只读 view 装配。

一张表的 schema、主键、分区列只在 `schemas/contracts/<domain>.py` 的
`TableDef` 里描述一次；本文件不重新定义表结构，也不维护表名列表。
`domains/<domain>.py` 只放默认装配覆盖不了的例外（自定义 `get_<table>`）。

见 docs/design/data_v2_and_data_download_v2_20260803.md §3。

依赖边界：本文件只依赖 `..core.store` 和 `..schemas.base`，不 import
`analysis_v2.data`（那是本包要取代的旧栈，import 它会带回其 pandas +
全部 adapter 的 eager-import 问题——正是 P0.1/P0.3 绕开的坑）。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.store.manager import StoreManager
from ..schemas.base import (
    CacheTable,
    TableDef,
    TableRegistry,
    resolve_provider_method,
    table_def_to_cache_table,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    import pandas as pd


class DomainMixin:
    """一个领域的例外集合：按需覆盖 `get_<table>`。

    不含任何 schema、不注册表名——`View` 按 `TableDef.name` 找方法，
    mixin 类体里有同名方法就用它，没有就用默认实现。新增一张能用默认
    实现的表，这个类完全不用改。
    """


def _default_reader(td: TableDef) -> Callable[..., pd.DataFrame]:
    """由 TableDef 生成的默认只读实现，对应 storage.py::_make_storage_reader
    的同构逻辑（唯一每表变量是 partition_by/storage_entity_col，均已在
    TableDef 里）。symbol 变体归一化（如 000001.SZ ↔ sz000001）留给后续
    真实 domain 迁移时按需补上，这里不预先实现未经真实表验证的规则。

    去重用 td.primary_key 本身，不是猜 (entity_col, date_col) 两列——
    stock_daily 的主键是 [symbol, date, adjust]，只按 symbol+date 去重会把
    三种复权坍缩成一行（P2 用真实数据验证 fetch_stock_daily 时抓到的真实
    bug，见 docs/plans/data_v2_migration_plan_20260803.md P2 执行记录）。
    """

    date_col = td.partition_by
    entity_col = td.storage_entity_col

    def reader(
        self: View,
        symbol: str | Sequence[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        where: dict[str, Any] = {}
        if entity_col and symbol is not None:
            where[entity_col] = symbol
        if date_col:
            if end_date:
                where[date_col] = (None, end_date)
            if start_date:
                where[date_col] = (start_date, end_date) if end_date else (start_date, None)
        df = self.manager.read(td.name, where=where)
        if date_col and not df.empty and date_col in df.columns:
            dedup_cols = [c for c in td.primary_key if c in df.columns]
            df = df.sort_values(date_col).drop_duplicates(
                subset=dedup_cols or [date_col], keep="last"
            )
        return df

    return reader


class View:
    """TableDef 驱动的只读装配：不联网、不写文件。

    `manager` 公开是有意的：下载引擎（data_download_v2）和本 view 需要共享
    同一个 StoreManager（同一 base_dir、同一份分区锁），调用方各自 build 一次
    manager 后分别喂给下载和读取——`View` 本身不会调用 manager 的写方法。
    """

    def __init__(
        self,
        table_defs: Iterable[TableDef],
        manager: StoreManager,
        mixins: Sequence[type[DomainMixin]] = (),
    ) -> None:
        self._table_defs: dict[str, TableDef] = {td.name: td for td in table_defs}
        self.manager = manager
        self._mixins = tuple(mixins)

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("get_"):
            raise AttributeError(name)
        table_name = name[len("get_") :]
        td = self._table_defs.get(table_name)
        if td is None:
            raise AttributeError(name)
        for mixin_cls in self._mixins:
            override = mixin_cls.__dict__.get(name)
            if override is not None:
                return override.__get__(self)
        return _default_reader(td).__get__(self)

    def __dir__(self) -> list[str]:
        return [*super().__dir__(), *(f"get_{name}" for name in self._table_defs)]


def _cache_tables_registry(table_defs: Iterable[TableDef]) -> TableRegistry:
    registry = TableRegistry()
    for td in table_defs:
        cache_table: CacheTable = table_def_to_cache_table(td, resolve_provider_method(td))
        registry.register(cache_table)
    return registry


def build_view(
    table_defs: Iterable[TableDef],
    base_dir: str | Path,
    mixins: Sequence[type[DomainMixin]] = (),
) -> View:
    """把一组 TableDef 装配成只读 view。`base_dir` 由调用方显式传入
    （不读取 core/config.py 的生产路径常量），双跑/测试期各自指向隔离目录。
    """
    table_defs = list(table_defs)
    registry = _cache_tables_registry(table_defs)
    manager = StoreManager(Path(base_dir), table_registry=registry)
    return View(table_defs, manager, mixins)
