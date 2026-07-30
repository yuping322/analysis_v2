"""tests/data 共享 fixture：确保 legacy operations 在整个测试会话里只注册一次。

Phase 4 之后 router.py 自己在模块导入时就会调用
AutoRegistry.register_legacy_operations()（见 router.py::
_ensure_legacy_operations_registered），这里不再维护一份重复的列表——只需要
保证 router.py 被导入过一次即可。用会话级 fixture 保证的原因是：
Mixin 的 __tables__ 由 RegistryMeta 在 abstract_data_source 模块导入时自动
注册，这个动作全进程只会发生一次，legacy operations 的注册时机需要和它
对齐，不能每个测试模块各自触发一遍（第二次会因为"重复注册"报错）。
"""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session", autouse=True)
def _ensure_router_imported():
    import analysis_v2.data.router

