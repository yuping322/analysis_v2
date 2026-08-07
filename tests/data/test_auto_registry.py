"""AutoRegistry 单元测试：Mixin 注册与冲突检测。

P6-B1（2026-08-07）：`AutoRegistry.build()`/`register_source()`/
`register_legacy_operations()`/`RegistryError` 派生校验等（原为 router.py
路由表推导服务）已随 router.py/storage.py/data_download/plans.py 一起删除，
`_registry.py` 只保留 Mixin 注册基础设施（`RegistryMeta`/`register_mixin`）。
本文件对应移除同批测试，只保留仍然覆盖真实行为的部分。

对应 docs/design/mixin_schema_unification_plan_20260730.md Phase 1（历史背景）。
"""

from __future__ import annotations

from abc import ABC

import pytest

from analysis_v2.data._registry import AutoRegistry, RegistryError, RegistryMeta
from analysis_v2.schemas.base import TableDef


@pytest.fixture(autouse=True)
def _isolated_registry():
    """重置为空 registry 跑测试，结束后把原来的单例（可能已装了真实 Mixin
    数据）换回去——真实 Mixin 只在 abstract_data_source 模块导入时通过
    RegistryMeta 注册一次，reset 之后没有办法重新触发，必须显式恢复，否则
    会污染同一进程里其它依赖真实 registry 状态的测试。
    """
    original = AutoRegistry._instance
    AutoRegistry.reset_for_test()
    yield
    with AutoRegistry._instance_lock:
        AutoRegistry._instance = original


def _make_table(**overrides) -> TableDef:
    defaults = {
        "name": "demo_table",
        "schema": {"symbol": "string", "date": "date", "value": "float64"},
        "primary_key": ["symbol", "date"],
        "route_category": "demo",
    }
    defaults.update(overrides)
    return TableDef(**defaults)


def test_duplicate_table_registration_raises():
    class MixinA(ABC, metaclass=RegistryMeta):
        __tables__ = [_make_table()]

    with pytest.raises(RegistryError, match="已由 MixinA 注册"):

        class MixinB(ABC, metaclass=RegistryMeta):
            __tables__ = [_make_table()]
