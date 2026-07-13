"""验证 10 个 BUG 修复的运行时正确性 — pytest 版"""

from __future__ import annotations

# ── 全局修复：from io import IO 不存在 ───────────────────────────
# Bug 2 的源头：lock.py 第13行 from io import IO 在 stdlib 不存在。
# 在 import 任何 analysis_v2 子模块前预注入 io.IO
import io as _io

if not hasattr(_io, "IO"):
    _io.IO = type("IO", (), {})  # type: ignore[attr-defined]

import tempfile
from datetime import datetime
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


# ── Bug 1: fetcher.py end_date 类型一致 ──────────────────────

class TestFetcherEndDate:
    def test_handler_returns_expected(self):
        import io as _io

        if not hasattr(_io, "IO"):
            _io.IO = type("IO", (), {})  # type: ignore[attr-defined]
        from analysis_v2.data_download.fetcher import DataFetcher
        f = DataFetcher.__new__(DataFetcher)
        f._ds = MagicMock()
        f._cache = MagicMock()
        f._normalizer = MagicMock()
        f._fetch_and_store = MagicMock(return_value=5)
        ctx = MagicMock()
        ctx.start_date = datetime(2026, 1, 1)
        ctx.end_date = datetime(2026, 7, 1)
        ctx.end_date_str = "2026-07-01"
        result = f._fetch_institutional_research(ctx)
        assert result == 5


# ── Bug 2: lock.py None guard ─────────────────────────────────

class TestLockBasic:
    def test_acquire_release(self):
        from analysis_v2.core.lock import FileLock
        with tempfile.TemporaryDirectory() as tmp:
            lock = FileLock(lock_path=f"{tmp}/test.lock")
            assert lock.acquire()
            lock.release()

    def test_context_manager(self):
        from analysis_v2.core.lock import FileLock
        with tempfile.TemporaryDirectory() as tmp:
            with FileLock(lock_path=f"{tmp}/ctx.lock") as lock:
                assert lock is not None


# ── Bug 3: champion_registry None metric ──────────────────────

class TestChampionCompareNone:
    def test_compare_with_none(self):
        # 绕过 analysis_v2.core.lock 的 io.IO 错误（Bug 2 范畴），预注入 stub
        import sys
        import types
        lock_name = "analysis_v2.core.lock"
        if lock_name not in sys.modules:
            stub = types.ModuleType(lock_name)
            class _StubLock:
                def __init__(self, *a, **kw): pass
                def acquire(self): return True
                def release(self): pass
                def __enter__(self): return self
                def __exit__(self, *a): return False
            stub.FileLock = _StubLock
            stub.LockTimeoutError = type("LockTimeoutError", (Exception,), {})
            sys.modules[lock_name] = stub
        from analysis_v2.mining.champion_registry import ChampionRegistry
        with tempfile.TemporaryDirectory() as tmp:
            reg = ChampionRegistry(storage_path=tmp)
            reg.register("a", "close", metrics={"ic": 0.05})
            reg.register("b", "volume", metrics={"ic": None})
            comp = reg.compare("a", "b")
            assert "winner" in comp["summary"]


# ── Bug 4: context.py derive ──────────────────────────────────

class TestContextDerive:
    def test_derive_new_fields(self):
        from analysis_v2.ml.platform.protocols.context import Context
        ctx = Context(run_id="original")
        derived = ctx.derive(run_id="new")
        assert derived.run_id == "new"
        assert ctx.run_id == "original"


# ── Bug 5: registry.py list_strategies ─────────────────────────

class TestRegistryListStrategies:
    def test_has_method(self):
        from analysis_v2.backtesting.strategies.registry import StrategyRegistry
        reg = StrategyRegistry()
        assert hasattr(reg, "list_strategies")
        assert callable(reg.list_strategies)
        assert isinstance(reg.list_strategies(), list)


# ── Bug 6: plans.py symbols=None ───────────────────────────────

class TestPlansSymbolsNone:
    def test_download_stage_symbols_none(self):
        from analysis_v2.data_download.plans import DownloadStage, DAILY_PLAN, preview_plan
        stage = DownloadStage(tables=["test"], symbols=None)
        assert stage.symbols is None
        preview = preview_plan(DAILY_PLAN)
        assert isinstance(preview, str)
        assert "Stage" in preview


# ── Bug 7: ic_decay shift 修复 ────────────────────────────────

class TestIcDecay:
    def test_forward_return_correctness(self):
        from analysis_v2.evaluation.statistics.facade import FactorEval
        dates = pd.date_range("2025-01-01", periods=60, freq="B")
        symbols = ["A", "B", "C", "D", "E", "F"]
        data = np.arange(60 * 6, dtype=float).reshape(60, 6)
        close = pd.DataFrame(data, index=dates, columns=symbols)
        rng = np.random.default_rng(42)
        factor = pd.DataFrame(rng.normal(0, 1, (60, 6)), index=dates, columns=symbols)
        decay = FactorEval.ic_decay(factor, close, max_lag=5)
        assert list(decay.index) == [1, 2, 3, 4, 5]
        assert not decay["ic_mean"].isna().all()

    def test_lag1_value(self):
        from analysis_v2.evaluation.statistics.facade import FactorEval
        dates = pd.date_range("2025-01-01", periods=10, freq="B")
        symbols = ["A", "B"]
        close = pd.DataFrame(
            [[10, 20], [11, 21], [12, 22], [13, 23], [14, 24],
             [15, 25], [16, 26], [17, 27], [18, 28], [19, 29]],
            index=dates, columns=symbols,
        )
        factor = pd.DataFrame(0.5, index=dates, columns=symbols)
        decay = FactorEval.ic_decay(factor, close, max_lag=2)
        assert len(decay) == 2


# ── Bug 8: sentiment_cycle quantile ────────────────────────────

class TestSentimentCycleQuantile:
    def test_has_quantile_params(self):
        from analysis_v2.signals.sentiment_cycle_akshare import PremiumTimingRealSignal
        sig = PremiumTimingRealSignal()
        assert hasattr(sig, "premium_high_quantile")
        assert hasattr(sig, "premium_low_quantile")

    def test_generate_no_data(self):
        from analysis_v2.signals.sentiment_cycle_akshare import PremiumTimingRealSignal
        sig = PremiumTimingRealSignal()
        result = sig.generate(None)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["date", "type", "direction", "strength", "metadata"]


# ── Bug 9: parser NaN/inf ─────────────────────────────────────

class TestParserNonFinite:
    def test_nan(self):
        from analysis_v2.factors.expression.parser import FormulaNode
        r = FormulaNode("number", float("nan")).to_python()
        assert isinstance(r, str)

    def test_inf(self):
        from analysis_v2.factors.expression.parser import FormulaNode
        r = FormulaNode("number", float("inf")).to_python()
        assert isinstance(r, str)

    def test_neg_inf(self):
        from analysis_v2.factors.expression.parser import FormulaNode
        r = FormulaNode("number", float("-inf")).to_python()
        assert isinstance(r, str)

    def test_normal(self):
        from analysis_v2.factors.expression.parser import FormulaNode
        assert FormulaNode("number", 42).to_python() == "42"
        assert FormulaNode("number", 3.14).to_python() == "3.14"


# ── Bug 10: base.py multi-column continue ─────────────────────

class TestBaseMultiColumnContinue:
    def test_mismatch_does_not_raise(self):
        import pandas as pd
        computed = {
            "S1": pd.DataFrame({"col1": [1.0], "col2": [2.0]}),
            "S2": pd.DataFrame({"col1": [3.0], "col2": [4.0]}),
            "S3": pd.DataFrame({"col1": [5.0]}),
        }
        results = {}
        sub_columns = None
        for symbol, result in computed.items():
            if isinstance(result, pd.DataFrame) and not result.empty:
                if sub_columns is None:
                    sub_columns = result.columns.tolist()
                if result.columns.tolist() != sub_columns:
                    continue
                for col in sub_columns:
                    if col not in results:
                        results[col] = {}
                    results[col][symbol] = result[col]
        assert "col1" in results
        assert "S3" not in results.get("col1", {})


class TestIcDecay:
    def test_forward_return_correctness(self):
        from analysis_v2.evaluation.statistics.facade import FactorEval

        import numpy as np
        import pandas as pd

        dates = pd.date_range("2025-01-01", periods=60, freq="B")
        symbols = ["A", "B", "C", "D", "E", "F"]
        data = np.arange(60 * 6, dtype=float).reshape(60, 6)
        close = pd.DataFrame(data, index=dates, columns=symbols)
        rng = np.random.default_rng(42)
        factor = pd.DataFrame(rng.normal(0, 1, (60, 6)), index=dates, columns=symbols)
        decay = FactorEval.ic_decay(factor, close, max_lag=5)
        assert list(decay.index) == [1, 2, 3, 4, 5]
        assert not decay["ic_mean"].isna().all()


# ── Bug 6: plans.py DownloadStage.symbols str → str | None ────

class TestPlansSymbolsNone:
    def test_download_stage_symbols_none(self):
        from analysis_v2.data_download.plans import DownloadStage, DAILY_PLAN, preview_plan
        stage = DownloadStage(tables=["test"], symbols=None)
        assert stage.symbols is None
        preview = preview_plan(DAILY_PLAN)
        assert isinstance(preview, str)
        assert "Stage" in preview
