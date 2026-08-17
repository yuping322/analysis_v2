"""P0 bug fix verification tests — 2026-07-02 session.

Bugs fixed in this round:
  1. SignalRegistry not imported in sentiment.py:19 → NameError at line 861
  2. DuckDB temp_directory missing → stale tmp files crash pipeline
  3. Import chain: commercial_bridge.py → signal_factors.py → signals → sentiment.py

Each test family covers direct verification, edge cases, and the exact
failure trace from the production log.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest

# 下面几条用例拿 `CCI5` 当探针（它是 `factors/technical_talib.py` 在 TA-Lib 可用时
# **动态注册**的名字）。TA-Lib 是可选 extra（pyproject: talib），CI 装的是
# `pip install -e .[dev]`、默认 `uv sync` 也不装，探针因子就不存在，断言必然失败
# ——那是环境缺可选依赖，不是懒加载链或 import 顺序坏了。本文件另外 19 条不依赖
# TA-Lib 的用例照常运行。
requires_talib = pytest.mark.skipif(
    importlib.util.find_spec("talib") is None,
    reason="用例以 CCI5 为探针，该因子由 TA-Lib 动态注册（extra: talib）",
)

# ── 测试数据 ═════════════════════════════════════════════════════════

# CCI5 是 signal_factors.py 定义并注册到 FactorRegistry 的唯一因子。
# 其他 SignalMACrossFactor / SignalCrossFactor / ADXTrendSignal
# / BollingerBreakoutSignal 是 signal 类，不在 FactorRegistry 中。
TRIGGER_FACTORS = ["CCI5"]

# 以下信号类定义在 analysis_v2/signals/signal_factors.py 中，
# 它们不注册到 FactorRegistry，只能通过直接导入访问。
SIGNAL_CLASS_NAMES = [
    "ADXTrendSignal", "BollingerBreakoutSignal",
    "MACrossSignal", "RSISignal",
]


# ═══════════════════════════════════════════════════════════════
# 1. SignalRegistry Import (sentiment.py:19)
# ═══════════════════════════════════════════════════════════════

class TestSignalRegistryImport:
    """验证 sentiment.py 导入不报 NameError。

    原始错误追踪:
      signal_factors.py:33 → from analysis_v2.signals import (
      → signals/__init__.py:167 → from .sentiment import (
      → sentiment.py:861 → @SignalRegistry.register  # NameError
    """

    def test_direct_sentiment_import(self):
        """直接导入 sentiment 模块 —— 最简验证"""
        from analysis_v2.signals import sentiment
        assert hasattr(sentiment, "PremiumTimingSignal")
        assert hasattr(sentiment, "FedModelSignal")
        assert hasattr(sentiment, "GISISignal")
        assert hasattr(sentiment, "GrahamIndexSignal")
        assert hasattr(sentiment, "CrowdingRatioSignal")
        assert hasattr(sentiment, "NewHighRatioSignal")
        premium = sentiment.PremiumTimingSignal
        assert premium.name == "premium_timing"

    def test_sentiment_import_via_package_init(self):
        """通过 signals/__init__.py 导入 —— 原始失败路径"""
        from analysis_v2.signals import (
            BelowNetRatioSignal,
            CrowdingRatioSignal,
            FedModelSignal,
            GISISignal,
            GrahamIndexSignal,
            NewHighRatioSignal,
        )
        assert FedModelSignal is not None
        assert GISISignal is not None
        assert GrahamIndexSignal is not None

    def test_sentiment_import_all_public_names(self):
        """检验 sentiment.py 导出所有信号的完整性"""
        from analysis_v2.signals.sentiment import (
            BelowNetRatioSignal,
            CrowdingRatioSignal,
            FedModelSignal,
            GISISignal,
            GrahamIndexSignal,
            NewHighRatioSignal,
            PremiumTimingSignal,
            compute_below_net_ratio,
            compute_crowding_ratio,
        )
        for obj in [
            BelowNetRatioSignal, CrowdingRatioSignal, FedModelSignal,
            GISISignal, GrahamIndexSignal, NewHighRatioSignal, PremiumTimingSignal,
        ]:
            name = getattr(obj, "name", None)
            assert name is not None, f"{obj} missing .name"
            assert isinstance(name, str), f"{obj}.name not str"
        assert callable(compute_below_net_ratio)
        assert callable(compute_crowding_ratio)

    def test_signal_registry_decorator_new_class(self):
        """在 module 外部模拟 @SignalRegistry.register 装饰器"""
        from analysis_v2.signals.base import SignalBase, SignalRegistry

        @SignalRegistry.register
        class MockTestSignal(SignalBase):
            name = "mock_test_signal"

        assert SignalRegistry.get("mock_test_signal") is MockTestSignal


# ═══════════════════════════════════════════════════════════════
# 2. FactorRegistry Lazy Loading Chain
# ═══════════════════════════════════════════════════════════════

class TestFactorRegistryLazyLoading:
    """验证 FactorRegistry 懒加载链完整走通。

    原始错误追踪:
      commercial_bridge.py:247 → FactorRegistry.get(name)
      → factors/__init__.py:174 → _lazy_load_factor
      → signal_factors.py:33 → from analysis_v2.signals import (
      → signs/__init__.py:167 → from .sentiment import (
      → sentiment.py:861 → @SignalRegistry.register  # 原 NameError
    """

    @requires_talib
    def test_factor_registry_get_cci5(self):
        """CCI5 懒加载 —— 原错误精确重现路径"""
        from analysis_v2.factors import FactorRegistry
        factor = FactorRegistry.get("CCI5")
        assert factor is not None
        assert factor.name == "CCI5"

    @requires_talib
    def test_factor_registry_lazy_load_chain(self):
        """验证 trigger factor CCI5 懒加载不报错"""
        from analysis_v2.factors import FactorRegistry
        for name in TRIGGER_FACTORS:
            f = FactorRegistry.get(name)
            assert f is not None, f"{name} returned None"
            assert hasattr(f, "name"), f"{name} has no name attr"


    def test_signal_class_import_via_signal_factors(self):
        """信号类可以通过直接导入 signal_factors 访问（不经过 FactorRegistry）"""
        from analysis_v2.signals.signal_factors import (
            ADXTrendSignal, BollingerBreakoutSignal,
            MACrossSignal, RSISignal,
        )
        assert ADXTrendSignal.name == "adx_trend"
        assert BollingerBreakoutSignal.name == "boll_breakout"
        assert MACrossSignal.name == "ma_cross"
        assert RSISignal.name == "rsi_signal"

    def test_commercial_bridge_import_full(self):
        """验证 commercial_bridge 导入不触发任意错误"""
        from analysis_v2.factors import commercial_bridge
        assert hasattr(commercial_bridge, "_r")

    def test_signal_factors_import(self):
        """验证 signal_factors.py 自身导入完整性"""
        from analysis_v2.signals.signal_factors import SignalStrengthFactor
        assert SignalStrengthFactor is not None


# ═══════════════════════════════════════════════════════════════
# 3. DuckDB Temp Directory Fix
# ═══════════════════════════════════════════════════════════════

class TestDuckDBTempDirectory:
    """验证 duckdb_parquet.py temp_directory 设置生效。

    修复: duckdb_parquet.py:44 增加 SET temp_directory='/tmp/duckdb_factor_batch'
    """

    def test_temp_directory_configured(self):
        """验证 SET temp_directory 已执行"""
        from analysis_v2.factor_batch.duckdb_parquet import get_shared_connection
        conn = get_shared_connection()
        result = conn.execute(
            "SELECT current_setting('temp_directory')"
        ).fetchone()
        assert result is not None
        temp_dir = str(result[0])
        assert "duckdb_factor_batch" in temp_dir, (
            f"期望 temp_directory 包含 'duckdb_factor_batch', 实际: {temp_dir}"
        )

    def test_shared_connection_reuse(self):
        """验证共享连接可复用（线程安全单例）"""
        from analysis_v2.factor_batch.duckdb_parquet import (
            get_shared_connection,
        )
        c1 = get_shared_connection()
        c2 = get_shared_connection()
        assert c1 is c2, "get_shared_connection() 应返回同一实例"

    def test_duckdb_query_roundtrip(self):
        """验证 DuckDB 通过共享连接查询不崩溃"""
        from analysis_v2.factor_batch.duckdb_parquet import get_shared_connection
        conn = get_shared_connection()
        result = conn.execute("SELECT 1 + 1 AS n").fetchdf()
        assert result["n"].iloc[0] == 2

    def test_get_shared_connection_multiple_calls(self):
        """多次调用 get_shared_connection 不报错"""
        from analysis_v2.factor_batch.duckdb_parquet import get_shared_connection
        for _ in range(10):
            conn = get_shared_connection()
            assert conn is not None


# ═══════════════════════════════════════════════════════════════
# 4. Import Chain Edge Cases
# ═══════════════════════════════════════════════════════════════

class TestImportChainEdgeCases:
    """各种边界导入顺序，验证无循环/异常。"""

    def test_import_chain_full_cycle(self):
        """全链路 import —— 从 factor_batch 到 signals"""
        from analysis_v2.factor_batch.duckdb_parquet import get_shared_connection
        from analysis_v2.factor_batch.pipeline import run
        from analysis_v2.factor_batch.types import BatchConfig
        from analysis_v2.factors import FactorRegistry
        from analysis_v2.signals import sentiment
        from analysis_v2.signals.base import SignalBase, SignalRegistry
        assert sentiment is not None
        assert run is not None
        assert BatchConfig is not None
        assert SignalBase is not None
        assert SignalRegistry is not None

    @requires_talib
    def test_import_signals_before_factors(self):
        """先导入 signals 再导入 factors —— 验证无冲突"""
        from analysis_v2.signals import sentiment, base
        assert hasattr(sentiment, "FedModelSignal")
        assert hasattr(base, "SignalRegistry")
        from analysis_v2.factors import FactorRegistry
        assert FactorRegistry is not None
        cci5 = FactorRegistry.get("CCI5")
        assert cci5 is not None

    def test_import_factors_before_signals(self):
        """先导入 factors 再导入 signals —— 反向验证"""
        from analysis_v2.factors import FactorRegistry, commercial_bridge
        assert FactorRegistry is not None
        assert commercial_bridge is not None
        from analysis_v2.signals import sentiment
        assert sentiment is not None

    @requires_talib
    def test_import_factors_get_before_signals(self):
        """先 FactorRegistry.get 再导入 signals"""
        from analysis_v2.factors import FactorRegistry
        cci5 = FactorRegistry.get("CCI5")
        assert cci5 is not None
        from analysis_v2.signals import sentiment
        assert hasattr(sentiment, "PremiumTimingSignal")


# ═══════════════════════════════════════════════════════════════
# 5. Subprocess Verify — No ImportError in Fresh Interpreter
# ═══════════════════════════════════════════════════════════════

class TestFreshInterpreterImport:
    """在子进程中用全新 Python 解析器验证导入链。"""

    def _run_subprocess_check(self, code: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..")
            ),
        )

    @pytest.mark.parametrize("factor_name", TRIGGER_FACTORS)
    @requires_talib
    def test_factor_registry_get_subprocess(self, factor_name):
        """子进程中验证 FactorRegistry.get(CCI5) 不报错（SignalMACrossFactor 等不在 FactorRegistry 中）"""
        code = f"""
import sys
sys.path.insert(0, '.')
from analysis_v2.factors import FactorRegistry
result = FactorRegistry.get({factor_name!r})
assert result is not None, '{factor_name} should exist'
print(f'OK: {factor_name}')
"""
        proc = self._run_subprocess_check(code)
        assert proc.returncode == 0, (
            f"FactorRegistry.get({factor_name!r}) 在子进程中失败\n"
            f"stderr: {proc.stderr}"
        )


    @pytest.mark.parametrize("signal_name,klass_attr", [
        ("ADXTrendSignal", "ADXTrendSignal"),
        ("BollingerBreakoutSignal", "BollingerBreakoutSignal"),
        ("MACrossSignal", "MACrossSignal"),
        ("RSISignal", "RSISignal"),
    ])
    def test_signal_class_import_subprocess(self, signal_name, klass_attr):
        """子进程中验证信号类可以直接导入（不经 FactorRegistry）"""
        code = f"""
import sys
sys.path.insert(0, '.')
from analysis_v2.signals.signal_factors import {klass_attr}
print(f'OK: {signal_name}')
"""
        proc = self._run_subprocess_check(code)
        assert proc.returncode == 0, (
            f"signal {signal_name} 在子进程中导入失败\n"
            f"stderr: {proc.stderr}"
        )
    def test_sentiment_import_subprocess(self):
        """子进程中验证 sentiment 导入不报错"""
        code = (
            "import sys; sys.path.insert(0, '.')\n"
            "from analysis_v2.signals.sentiment import PremiumTimingSignal, "
            "FedModelSignal, GISISignal\n"
            "print('OK')"
        )
        proc = self._run_subprocess_check(code)
        assert proc.returncode == 0, (
            f"sentiment 导入在子进程中失败\nstderr: {proc.stderr}"
        )

    @requires_talib
    def test_full_import_chain_subprocess(self):
        """子进程中验证完整导入链"""
        code = (
            "import sys; sys.path.insert(0, '.')\n"
            "from analysis_v2.factor_batch.duckdb_parquet import get_shared_connection\n"
            "from analysis_v2.factors import FactorRegistry\n"
            "cci5 = FactorRegistry.get('CCI5')\n"
            "conn = get_shared_connection()\n"
            'temp_dir = conn.execute("SELECT current_setting(\'temp_directory\')").fetchone()\n'
            "assert 'duckdb_factor_batch' in str(temp_dir[0])\n"
            "print('OK')\n"
        )
        proc = self._run_subprocess_check(code)
        assert proc.returncode == 0, (
            f"Full import chain 在子进程中失败\nstderr: {proc.stderr}"
        )

    def test_from_future_annotations_not_breaking(self):
        """验证 from __future__ import annotations 不破坏 SignalRegistry 装饰器"""
        code = (
            "from __future__ import annotations\n"
            "import sys; sys.path.insert(0, '.')\n"
            "from analysis_v2.signals.base import SignalBase, SignalRegistry\n"
            "\n"
            "@SignalRegistry.register\n"
            "class FutureTestSignal(SignalBase):\n"
            "    name = 'future_test_signal'\n"
            "\n"
            "assert SignalRegistry.get('future_test_signal') is FutureTestSignal\n"
            "print('OK: annotations not breaking SignalRegistry')\n"
        )
        proc = self._run_subprocess_check(code)
        assert proc.returncode == 0, (
            "from __future__ import annotations 导入在子进程中失败\n"
            f"stderr: {proc.stderr}"
        )
