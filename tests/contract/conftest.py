"""`tests/contract/` 的隔离层：把 `FactorRegistry.clear()` 的影响关在单条用例里。

背景（2026-08-17 定位）
----------------------
本目录下 `test_factor_registry_api_contract.py` / `test_factor_api_contract.py`
一共调用了 17 次 `FactorRegistry.clear()`（为了构造"注册表里什么都没有"的
契约场景），但一次 `snapshot()`/`restore()` 都没有。

而 `FactorRegistry.snapshot()` 自己的 docstring 就写明了这件事：

    clear() 之后 _fully_loaded 仍是 True，惰性加载器不会重新触发（已导入的
    因子模块也不会因为再次 import_module() 而重新执行装饰器），所以 clear()
    是**不可逆**的——调用过 clear() 的测试会让本进程余生的 FactorRegistry
    永久残缺。

实测：

    _ensure_loaded()      -> 2698 个因子
    clear()               -> 0
    再 _ensure_loaded()   -> 0        ← 救不回来
    get("accrual")        -> ValueError: Unknown factor: accrual

后果是跨文件的：xdist 按用例分发（`--dist load`），**哪个 worker 抽到本目录的
用例，那个 worker 后面所有依赖 FactorRegistry 的测试就一起垮**。表现完全对得上
之前全量跑里那批"单跑全过、全量跑红、红的是哪几条每次还不一样"的用例：

    test_registration::test_all_expected_factors_registered   （因子查不到）
    test_registration::test_all_expected_factors_have_description （占位/空）
    test_strategy_migration_module::…  AssertionError: assert 'accrual' in {}
    test_cond_ic_fixes::TestFactorRegistryAliasSafety::…      （别名全没了）

这也是为什么子集二分复现不出来：换一批文件，xdist 的 worker 分配就整个变了，
"谁排在污染源后面"每次都不同。

修法
----
用仓库已经提供好的 `snapshot()` / `restore()`（它们正是为这个场景写的，
绕开 `_fully_loaded` 不可逆的问题）。放在 conftest 的 autouse fixture 里，
本目录每条用例前后各做一次，用例内部想 clear() 多少次都行。
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_factor_registry():
    """每条用例前后快照/还原 FactorRegistry。"""
    from analysis_v2.factors.base import FactorRegistry

    # 先确保加载完成再拍快照，否则还原的是一个"半加载"状态，
    # 而 clear() 会把 _fully_loaded 留在 True，下游同样拿不到因子。
    FactorRegistry._ensure_loaded()
    snap = FactorRegistry.snapshot()
    try:
        yield
    finally:
        FactorRegistry.restore(snap)
