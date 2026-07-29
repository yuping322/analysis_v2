"""因子懒加载队列的健壮性回归测试。

`analysis_v2.factors._lazy_load_factor` 是 `FactorRegistry.get()` 查不到因子时
的 miss 回调，它把 `_pending_loads` 队列排空、逐个 import 因子子模块。

历史缺陷（2026-07-28 修复）：该函数先 `pop(0)` 再 import。若 import 抛出异常
（磁盘/内存抖动、依赖临时不可用等瞬时故障），模块名已经离开队列，而
`_import_factor_module` 里的 `_loaded_modules.add(name)` 又在 import 之后、
因异常而未执行——于是该模块被永久丢弃：

  * 它定义的全部因子在本进程余生里都只报 `ValueError: Unknown factor: xxx`
  * 即使故障原因早已消失，也不会再重试
  * 报错信息指向调用方（"因子不存在"），完全掩盖了真实原因（"模块导入失败过一次"）

对长驻进程（CLI 批处理、notebook、服务）尤其危险：一次瞬时抖动会静默废掉
成百上千个因子。实测中这正是全量测试里 qlib_alpha 一族数百个用例集体报
"Unknown factor: alpha101_001"、而单独运行却全部通过的原因。

本文件直接对 `_lazy_load_factor` 做隔离测试（不经由 FactorRegistry.get()，
避免因子已在注册表中导致回调根本不被触发），把"失败后可自愈"钉成回归。
"""

from __future__ import annotations

import importlib

import pytest

import analysis_v2.factors as factors_pkg

# 探针条目：指向 .base（包内真实模块，且早已 import，重复导入是无副作用的
# sys.modules 命中），因此"成功路径"不会真的产生额外注册副作用。
_PROBE = "_probe_lazy_load"
_PROBE_PATH = ".base"


@pytest.fixture
def probe_queue(monkeypatch):
    """把懒加载队列替换为只含一个探针条目的隔离环境。

    monkeypatch 会在用例结束后自动还原 `_pending_loads` /
    `_LAZY_FACTOR_MODULES`，因此不会污染同进程内的其他测试。
    """
    monkeypatch.setitem(factors_pkg._LAZY_FACTOR_MODULES, _PROBE, _PROBE_PATH)
    monkeypatch.setattr(factors_pkg, "_pending_loads", [_PROBE])
    factors_pkg._loaded_modules.discard(_PROBE)
    yield
    factors_pkg._loaded_modules.discard(_PROBE)


_TRANSIENT_ERROR = "simulated transient import failure"


def _failing_import(path, package=None):
    raise RuntimeError(_TRANSIENT_ERROR)


class TestLazyLoadResilience:
    def test_failed_module_stays_in_pending_queue(self, probe_queue, monkeypatch):
        """导入失败后模块必须留在 `_pending_loads` 里，否则不可能被重试。"""
        monkeypatch.setattr(importlib, "import_module", _failing_import)

        with pytest.raises(RuntimeError, match="simulated transient"):
            factors_pkg._lazy_load_factor("whatever")

        assert _PROBE in factors_pkg._pending_loads, (
            "导入失败的模块被移出了待加载队列——它将永远不会被重试，"
            "其定义的所有因子会在本进程余生里报 Unknown factor"
        )
        assert _PROBE not in factors_pkg._loaded_modules, (
            "导入失败的模块不应被标记为已加载"
        )

    def test_transient_failure_then_recovery(self, probe_queue, monkeypatch):
        """瞬时失败后，故障消失时下一次调用必须能自愈。

        修复前：第二次调用直接返回 False（队列已空），模块永远不会被加载。
        """
        real_import = importlib.import_module
        monkeypatch.setattr(importlib, "import_module", _failing_import)
        with pytest.raises(RuntimeError):
            factors_pkg._lazy_load_factor("whatever")

        # 故障消失（只恢复 import_module，保留 probe_queue 的队列隔离；
        # monkeypatch.undo() 会把队列 patch 也一并撤销，不能用）
        monkeypatch.setattr(importlib, "import_module", real_import)

        loaded_any = factors_pkg._lazy_load_factor("whatever")
        assert loaded_any is True, "故障恢复后应真正加载了模块"
        assert _PROBE in factors_pkg._loaded_modules
        assert _PROBE not in factors_pkg._pending_loads

    def test_happy_path_drains_queue(self, probe_queue):
        """无故障时行为不变：队列排空、模块记为已加载。"""
        assert factors_pkg._lazy_load_factor("whatever") is True
        assert _PROBE in factors_pkg._loaded_modules
        assert _PROBE not in factors_pkg._pending_loads


class TestRegistryIntegrity:
    def test_registry_fully_populated(self):
        """真实注册表在正常路径下应完整加载（回归基线 2673）。

        若懒加载中途丢模块，这个数字会静默变小——这正是缺陷的可观测症状。
        """
        from analysis_v2.factors.base import FactorRegistry

        total = len(FactorRegistry.list_factors(status=None))
        assert total > 2000, (
            f"注册表规模异常偏小 ({total})，可能有因子模块在懒加载中被丢弃"
        )
        assert FactorRegistry.get("alpha101_001") is not None
