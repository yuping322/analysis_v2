"""RegistryMeta/SourceSpec/SourceBinding —— Mixin 的表/方法注册基础设施。

设计文档：docs/design/mixin_schema_unification_plan_20260730.md

依赖方向：schemas/base.py（零依赖）← 本文件 ← abstract_data_source.py（Mixin 用
RegistryMeta 作为 metaclass）← 各 adapter（用 SourceSpec 声明自身能力）。
本文件不 import abstract_data_source，避免循环依赖；SourceSpec.adapter_type
只在 TYPE_CHECKING 下引用具体类型。

P6-B1（2026-08-07）：原文件的另一半——`AutoRegistry.build()`/
`RegistrySnapshot`/全部 `_build_*`/`_validate_*` 派生逻辑、`register_source`/
`register_legacy_operations`——已删除。那部分是"从 TableDef/OperationDef/
SourceSpec 派生 router.py 的路由表/plans.py 的下载计划/data/__init__.py 的
API 方法集合"，只被 `router.py`/`data_download/plans.py` 消费，两者已随
`data_download/fetcher.py` 一起删除（CLI 默认引擎切到 data_v2/
data_download_v2，见 docs/plans/data_v2_migration_plan_20260803.md P6-B1
执行记录）。保留的这一半——`RegistryMeta`（15 个 Mixin 的 metaclass，捕获
`__tables__`/`__operations__`）、`SourceSpec`/`SourceBinding`（10 个未迁移
adapter 模块级 `SOURCE_SPEC` 声明用的类型）、`AutoRegistry.register_mixin`
——是"表/方法登记"这一层基础设施，`abstract_data_source.py` 的全部 15 个
Mixin 和保留的 10 个旧栈 adapter 仍然依赖它，不是待删除的部分。
"""

from __future__ import annotations

import threading
from abc import ABCMeta
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from ..schemas.base import OperationDef, RetrySpec, TableDef

if TYPE_CHECKING:
    from .abstract_data_source import AbstractDataSource


class RegistryError(Exception):
    """AutoRegistry 校验失败：缺失引用、重复注册等。"""


@dataclass(frozen=True)
class SourceBinding:
    """一个数据源对某个 contract（表名或 operation 方法名）的支持声明。"""

    contract: str
    method: str = ""  # 空则从 contract 推导
    priority: int = 100  # 数值越小越优先
    role: Literal["primary", "backup"] = "primary"
    field_map: dict[str, str] | None = None
    timeout: float | None = None
    retry: RetrySpec | None = None


@dataclass(frozen=True)
class SourceSpec:
    name: str
    adapter_type: type[AbstractDataSource]
    bindings: tuple[SourceBinding, ...]
    disabled_env: str | None = None


class AutoRegistry:
    """全局单例：收集 Mixin 的 TableDef/OperationDef。"""

    _instance: ClassVar[AutoRegistry | None] = None
    _instance_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self) -> None:
        self._tables: dict[str, TableDef] = {}
        self._table_owner: dict[str, str] = {}
        self._operations: dict[str, OperationDef] = {}
        self._operation_owner: dict[str, str] = {}

    @classmethod
    def get(cls) -> AutoRegistry:
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_for_test(cls) -> AutoRegistry:
        """仅供测试使用：重置单例，避免测试间相互污染。"""
        with cls._instance_lock:
            cls._instance = cls()
        return cls._instance

    def register_mixin(
        self,
        mixin_cls: type,
        tables: Sequence[TableDef],
        operations: Sequence[OperationDef],
    ) -> None:
        for td in tables:
            if td.name in self._tables:
                owner = self._table_owner[td.name]
                msg = f"表 {td.name!r} 已由 {owner} 注册，{mixin_cls.__name__} 不能重复注册"
                raise RegistryError(msg)
            self._tables[td.name] = td
            self._table_owner[td.name] = mixin_cls.__name__
        for op in operations:
            if op.method in self._operations:
                owner = self._operation_owner[op.method]
                msg = (
                    f"operation {op.method!r} 已由 {owner} 注册，"
                    f"{mixin_cls.__name__} 不能重复注册"
                )
                raise RegistryError(msg)
            self._operations[op.method] = op
            self._operation_owner[op.method] = mixin_cls.__name__


class RegistryMeta(ABCMeta):
    """Mixin 的元类：捕获类体里的 __tables__/__operations__ 并注册到 AutoRegistry。"""

    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, Any]):
        super().__init__(name, bases, namespace)
        tables = namespace.get("__tables__")
        operations = namespace.get("__operations__")
        if tables is not None or operations is not None:
            AutoRegistry.get().register_mixin(cls, tables or (), operations or ())
