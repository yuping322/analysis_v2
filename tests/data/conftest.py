"""tests/data 共享 fixture。

P6-B1（2026-08-07）：原来的 `_ensure_router_imported` session fixture
（确保 `router.py` 的 `AutoRegistry.register_legacy_operations()` 全进程
只触发一次，避免"重复注册"报错）随 `router.py`/`_registry.py::
register_legacy_operations` 一起删除——两者都已不存在，这个协调机制没有
存在的必要了。见 docs/plans/data_v2_migration_plan_20260803.md P6-B1
执行记录。
"""

from __future__ import annotations
