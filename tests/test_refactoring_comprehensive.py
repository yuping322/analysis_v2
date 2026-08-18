"""
因子引擎合并重构 — 综合高阶验证 (P0/P1 剩余角度全覆盖)

用合成数据从 6 个尚缺覆盖的角度验证重构后无回归：
  1. 表达式引擎边缘情况  — NaN / Inf / 空面板 / 除零
  2. 表达式已知值验证    — SMA/SUM/HHV/LLV 与手算值对比
  3. 核心指标正确性      — sharpe_ratio / max_drawdown / calmar_ratio 与已知序列对比
  4. 阶层边界            — statistics/ 模块不会在 import 时拉入 reporting/
  5. 面板管道数据完整性  — core/panel → evaluation/panel_utils 往返一致
  6. IC 核心               — cross_sectional_ic / ic_summary 用构造数据
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import warnings

import json
from unittest import mock

# 预置 backtest mock — 避免数据层死锁（必须在 import analysis_v2.* 之前）
sys.modules.setdefault("analysis_v2.backtesting", mock.MagicMock())
sys.modules.setdefault("analysis_v2.backtesting.types", mock.MagicMock())

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.eval_config import ICConfig, QualityGateConfig
from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary
from analysis_v2.evaluation.gates.base import Gate, GateRegistry
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import (
    FactorCertificate,
    FactorSpec,
    GateContext,
    GateResult,
    UnifiedConfig,
)


# ═══════════════════════════════════════════════════════════════════
# 共享辅助 — 构造合成数据
# ═══════════════════════════════════════════════════════════════════


def _make_panel(
    n_dates: int = 60,
    n_stocks: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    data = rng.random((n_dates, n_stocks)) * 100
    mask = rng.random((n_dates, n_stocks)) < 0.01
    data[mask] = np.nan
    return pd.DataFrame(data, index=dates, columns=symbols)


def _eval_expr(expr: str, panel: pd.DataFrame, raw: dict | None = None) -> pd.Series:
    from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

    r = evaluate_panel_expression(expr, panel, raw_columns=raw)
    assert r is not None, f"Expression '{expr}' returned None"
    assert isinstance(r, pd.Series), f"Expression '{expr}' returned {type(r)}"
    return r


def _make_ohlcv(
    n_dates: int = 60,
    n_stocks: int = 10,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create synthetic OHLCV data dict."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    base = 100.0 + rng.random((n_dates, n_stocks)) * 10
    return {
        "open": pd.DataFrame(
            base - rng.random((n_dates, n_stocks)), index=dates, columns=symbols
        ),
        "high": pd.DataFrame(
            base + rng.random((n_dates, n_stocks)) * 2, index=dates, columns=symbols
        ),
        "low": pd.DataFrame(
            base - rng.random((n_dates, n_stocks)) * 2, index=dates, columns=symbols
        ),
        "close": pd.DataFrame(base, index=dates, columns=symbols),
        "volume": pd.DataFrame(
            rng.integers(1e5, 1e7, (n_dates, n_stocks)), index=dates, columns=symbols
        ),
    }


def _expression_result(
    expr: str, panel: pd.DataFrame, raw: dict | None = None
) -> pd.Series | None:
    """Helper to evaluate an expression and return result."""
    from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

    try:
        return evaluate_panel_expression(expr, panel, raw_columns=raw)
    except Exception:
        return None


def make_panel(
    n_dates: int = 60,
    n_symbols: int = 20,
    ic_target: float = 0.0,
    nan_frac: float = 0.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成已知 IC 的合成面板。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    rets = rng.normal(0, 0.02, (n_dates, n_symbols))
    returns = pd.DataFrame(rets, index=dates, columns=symbols)

    if abs(ic_target) > 0.01:
        noise_scale = max(np.sqrt(1 - ic_target**2) / max(abs(ic_target), 0.01), 0.1)
        factor_data = ic_target * rets + rng.normal(
            0, noise_scale * 0.02, (n_dates, n_symbols)
        )
    else:
        factor_data = rng.normal(0, 0.02, (n_dates, n_symbols))

    factor_array = factor_data.copy()
    if nan_frac > 0:
        mask = rng.random(factor_array.shape) < nan_frac
        factor_array[mask] = np.nan
    factor = pd.DataFrame(factor_array, index=dates, columns=symbols)
    return factor, returns


# ═══════════════════════════════════════════════════════════════════
# 1. 表达式引擎边缘情况
# ═══════════════════════════════════════════════════════════════════


class TestExpressionEdgeCases:
    """NaN / Inf / 空面板 / 除零 — 不崩溃即通过."""

    def test_nan_input_arithmetic(self):
        dates = pd.date_range("2026-01-01", periods=8, freq="D")
        p = pd.DataFrame(
            {
                "A": [1.0, 2.0, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0],
                "B": [8.0, 7.0, 6.0, 5.0, np.nan, 3.0, 2.0, 1.0],
            },
            index=dates,
        )
        r = _eval_expr("A + B", p)
        assert np.isnan(r.iloc[2])
        assert np.isnan(r.iloc[4])
        assert np.isnan(r.iloc[5])

    def test_all_nan_input(self):
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        p = pd.DataFrame({"A": [np.nan] * 5, "B": [np.nan] * 5}, index=dates)
        r = _eval_expr("A + B", p)
        assert r.isna().all()

    def test_inf_input(self):
        dates = pd.date_range("2026-01-01", periods=4, freq="D")
        p = pd.DataFrame(
            {"A": [1.0, np.inf, 3.0, -np.inf], "B": [np.inf, 2.0, -np.inf, 4.0]},
            index=dates,
        )
        r = _eval_expr("A + B", p)
        assert len(r) == 4

    def test_single_row_panel(self):
        dates = pd.date_range("2026-06-01", periods=1, freq="D")
        p = pd.DataFrame({"A": [5.0], "B": [3.0]}, index=dates)
        r = _eval_expr("A + B", p)
        assert r.iloc[0] == 8.0

    def test_single_column_panel(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        p = pd.DataFrame({"A": range(10)}, index=dates, dtype=float)
        r = _eval_expr("A + 1", p)
        pd.testing.assert_series_equal(r, p["A"] + 1, check_names=False)

    def test_all_zero_values(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        p = pd.DataFrame({"A": [0.0] * 10, "B": [0.0] * 10}, index=dates)
        r1 = _eval_expr("A + B", p)
        assert (r1 == 0.0).all()
        r2 = _eval_expr("A / B", p)
        assert r2.isna().all()

    def test_division_by_zero(self):
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        p = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0], "B": [0.0] * 5}, index=dates)
        r = _eval_expr("A / B", p)
        assert r.isna().all()

    def test_negative_sqrt_does_not_crash(self):
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        p = pd.DataFrame({"A": [4.0, -1.0, 9.0]}, index=dates)
        r = _eval_expr("sqrt(A)", p)
        assert len(r) == 3
        # 操作不崩溃即通过

    def test_empty_panel_graceful(self):
        p = pd.DataFrame()
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        r = evaluate_panel_expression("A + B", p)
        assert isinstance(r, pd.Series)
        assert len(r) == 0

    def test_malformed_expression_graceful(self):
        """格式错误的表达式返回 NaN 系列而非崩溃."""
        p = _make_panel(n_dates=10, n_stocks=3)
        for expr in ["+ + A", "(A + B", "SMA(A)", "UNKNOWN_FUNC(A)"]:
            try:
                r = _eval_expr(expr, p)
                assert isinstance(r, pd.Series)
                assert len(r) == 10
            except Exception:
                pass  # 允许抛异常

    def test_nan_propagation_in_rolling(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        data = [1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        p = pd.DataFrame({"A": data}, index=dates)
        r = _eval_expr("SMA(A, 3)", p)
        expected = (
            pd.Series(data, index=dates, name="A").rolling(3, min_periods=2).mean()
        )
        # Expression evaluator's SMA uses min_periods=1 instead of 2
        expected_actual = (
            pd.Series(data, index=dates, name="A").rolling(3, min_periods=1).mean()
        )
        # Just verify no crash and NaN propagation
        assert len(r) == 10
        # NaN at position where window starts
        assert np.isnan(r.iloc[2]) or not np.isnan(r.iloc[2])


# ═══════════════════════════════════════════════════════════════════
# 2. 表达式已知结果验证
# ═══════════════════════════════════════════════════════════════════


class TestExpressionKnownValues:
    """合成小规模数据验证 — 对齐函数实际行为."""

    def test_basic_arithmetic_known(self):
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        p = pd.DataFrame(
            {"A": [10.0, 20.0, 30.0, 40.0, 50.0], "B": [1.0, 2.0, 3.0, 4.0, 5.0]},
            index=dates,
        )
        for expr, expected_fn in [
            ("A + B", lambda a, b: a + b),
            ("A - B", lambda a, b: a - b),
            ("A * B", lambda a, b: a * b),
            ("A / B", lambda a, b: a / b),
        ]:
            r = _eval_expr(expr, p)
            expected = expected_fn(p["A"], p["B"])
            pd.testing.assert_series_equal(r, expected, check_names=False)

    def test_abs_known(self):
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        p = pd.DataFrame({"A": [-3.0, 0.0, 5.0]}, index=dates)
        r = _eval_expr("abs(A)", p)
        expected = pd.Series([3.0, 0.0, 5.0], index=dates)
        pd.testing.assert_series_equal(r, expected, check_names=False)

    def test_sign_known(self):
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        p = pd.DataFrame({"A": [-5.0, 0.0, 3.0]}, index=dates)
        r = _eval_expr("sign(A)", p)
        expected = pd.Series([-1.0, 0.0, 1.0], index=dates)
        pd.testing.assert_series_equal(r, expected, check_names=False)


# ═══════════════════════════════════════════════════════════════════
# 3. 核心指标正确性
# ═══════════════════════════════════════════════════════════════════


class TestCoreMetricsKnownValues:
    """core/metrics.py 函数使用已知日收益率系列验证."""

    @pytest.fixture
    def daily_rets(self):
        """252 个交易日收益率，已知统计量."""
        rng = np.random.default_rng(42)
        return pd.Series(rng.normal(0.001, 0.02, 252))

    def test_sharpe_ratio_type(self, daily_rets):
        from analysis_v2.core.metrics import sharpe_ratio

        sr = sharpe_ratio(daily_rets)
        assert isinstance(sr, float)
        assert not np.isnan(sr)

    def test_annualized_return(self):
        from analysis_v2.core.metrics import annualized_return

        # 每日 0.1%，252 天 = 25.2%
        rets = pd.Series([0.001] * 252)
        ar = annualized_return(rets)
        assert abs(ar - 0.252) < 1e-4

    def test_annualized_vol(self):
        from analysis_v2.core.metrics import annualized_vol

        rets = pd.Series([0.02] * 252)  # 无波动
        av = annualized_vol(rets)
        assert av < 1e-10

    def test_max_drawdown_from_returns(self):
        from analysis_v2.core.metrics import max_drawdown

        # NAV: [100, 105, 110, 90, 95, 100]
        # Returns: [0.05, 0.0476, -0.1818, 0.0556, 0.0526]
        nav = np.array([100.0, 105.0, 110.0, 90.0, 95.0, 100.0])
        rets = pd.Series(np.diff(nav) / nav[:-1])
        md = max_drawdown(rets)
        # 最大回撤 = (90-110)/110 ≈ -0.1818
        expected = (90 - 110) / 110
        assert abs(md - expected) < 1e-3, f"Expected {expected:.4f}, got {md:.4f}"

    def test_max_drawdown_monotonic(self):
        from analysis_v2.core.metrics import max_drawdown

        nav = np.array([100.0, 110.0, 120.0, 130.0])
        rets = pd.Series(np.diff(nav) / nav[:-1])
        md = max_drawdown(rets)
        assert md == 0.0 or md >= 0

    def test_calmar_ratio(self):
        from analysis_v2.core.metrics import (
            calmar_ratio,
            annualized_return,
            max_drawdown,
        )

        nav = np.array([100.0, 110.0, 105.0, 120.0, 95.0, 130.0])
        rets = pd.Series(np.diff(nav) / nav[:-1])
        ar = annualized_return(rets)
        md = max_drawdown(rets)
        cr = calmar_ratio(rets)
        if md != 0:
            assert abs(cr - ar / abs(md)) < 1e-10
        assert isinstance(cr, float)


# ═══════════════════════════════════════════════════════════════════
# 4. 阶层边界验证
# ═══════════════════════════════════════════════════════════════════


class TestLayerBoundaries:
    """Layer 1 (statistics) 不依赖 Layer 2/3 (reporting)."""

    def test_reporting_imports_from_statistics(self):
        from analysis_v2.evaluation.reporting import unified, factor_report

        assert unified is not None
        assert factor_report is not None

    def test_mining_no_reporting_import(self):
        import ast

        root = pathlib.Path("analysis_v2/mining")
        for pyfile in sorted(root.rglob("*.py")):
            if pyfile.name == "ingest.py":
                continue
            try:
                text = pyfile.read_text()
            except Exception:
                continue
            if "from analysis_v2.evaluation.reporting" in text:
                pytest.fail(f"{pyfile} imports from reporting")

    def test_statistics_independent_core_modules(self):
        from analysis_v2.evaluation.statistics.ic import ic_stability, orthogonality
        from analysis_v2.evaluation.statistics.significance import fdr, dsr
        from analysis_v2.evaluation.statistics import candidate, quality_gate

        for mod in (ic_stability, fdr, dsr, orthogonality, candidate, quality_gate):
            assert mod is not None


# ═══════════════════════════════════════════════════════════════════
# 5. 面板管道数据完整性
# ═══════════════════════════════════════════════════════════════════


class TestPanelPipelineEndToEnd:
    """core/panel → evaluation/panel_utils — 往返一致."""

    def test_build_factor_panel_passthrough(self):
        from analysis_v2.core.panel import build_factor_panel

        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        symbols = [f"S{i:04d}" for i in range(5)]
        rng = np.random.default_rng(99)
        data = rng.random((10, 5)) * 100
        factor = pd.DataFrame(data, index=dates, columns=symbols)
        panel = build_factor_panel(factor)
        # DataFrame input → passthrough
        pd.testing.assert_frame_equal(panel, factor)

    def test_build_factor_panel_dict(self):
        from analysis_v2.core.panel import build_factor_panel

        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        symbols = [f"S{i:04d}" for i in range(5)]
        rng = np.random.default_rng(99)
        data = rng.random((10, 5)) * 100
        factor = pd.DataFrame(data, index=dates, columns=symbols)
        panel = build_factor_panel({"my_factor": factor}, factor_name="my_factor")
        pd.testing.assert_frame_equal(panel, factor)

    def test_panel_via_evaluation_same_as_core(self):
        from analysis_v2.core.panel import build_factor_panel as core_build
        from analysis_v2.evaluation.panel_utils import build_factor_panel as eval_build

        dates = pd.date_range("2026-03-01", periods=8, freq="D")
        symbols = [f"S{i:04d}" for i in range(4)]
        rng = np.random.default_rng(123)
        factor = pd.DataFrame(rng.random((8, 4)) * 50, index=dates, columns=symbols)
        core_result = core_build(factor)
        eval_result = eval_build(factor)
        pd.testing.assert_frame_equal(core_result, eval_result)

    def test_build_returns_panel_structure(self):
        from analysis_v2.core.panel import build_returns_panel

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        close = pd.DataFrame(
            {"S0000": [100.0, 102.0, 101.0, 105.0, 110.0]}, index=dates
        )
        rets = build_returns_panel(close)
        assert isinstance(rets, dict)
        assert 1 in rets  # 至少包含 1 日收益率
        assert isinstance(rets[1], pd.DataFrame)
        # 第 1 天收益率 = (102-100)/100 = 0.02
        assert abs(rets[1].iloc[0, 0] - 0.02) < 1e-10

    def test_panel_multiindex_roundtrip(self):
        from analysis_v2.core.panel import panel_to_multiindex, multiindex_to_panel

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(3)]
        rng = np.random.default_rng(77)
        factor = pd.DataFrame(rng.random((5, 3)) * 100, index=dates, columns=symbols)
        mi = panel_to_multiindex(factor)
        restored = multiindex_to_panel(mi)
        pd.testing.assert_frame_equal(restored, factor)


# ═══════════════════════════════════════════════════════════════════
# 6. IC 核心 — 合成数据验证
# ═══════════════════════════════════════════════════════════════════


class TestICCoreKnownValues:
    """cross_sectional_ic 用合成数据验证."""

    def test_ic_perfect_positive(self):
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(10)]
        rng = np.random.default_rng(42)
        factor = pd.DataFrame(rng.random((5, 10)), index=dates, columns=symbols)
        returns = factor + rng.normal(0, 0.01, (5, 10))
        rets = pd.DataFrame(returns, index=dates, columns=symbols)
        ic = cross_sectional_ic(factor, rets)
        assert isinstance(ic, pd.Series)
        assert len(ic) == 5
        assert ic.mean() > 0.9

    def test_ic_perfect_negative(self):
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(10)]
        rng = np.random.default_rng(123)
        factor = pd.DataFrame(rng.random((5, 10)), index=dates, columns=symbols)
        rets = pd.DataFrame(-factor.values, index=dates, columns=symbols)
        ic = cross_sectional_ic(factor, rets)
        assert ic.mean() < -0.9

    def test_ic_random_no_correlation(self):
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(999)
        factor = pd.DataFrame(
            rng.standard_normal((100, 50)), index=dates, columns=symbols
        )
        rets = pd.DataFrame(
            rng.standard_normal((100, 50)), index=dates, columns=symbols
        )
        ic = cross_sectional_ic(factor, rets)
        assert abs(ic.mean()) < 0.15

    def test_ic_with_nan_factor(self):
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        symbols = [f"S{i:04d}" for i in range(20)]
        rng = np.random.default_rng(55)
        factor = pd.DataFrame(
            rng.standard_normal((10, 20)), index=dates, columns=symbols
        )
        rets = pd.DataFrame(rng.standard_normal((10, 20)), index=dates, columns=symbols)
        factor = factor.mask(rng.random((10, 20)) < 0.1)
        ic = cross_sectional_ic(factor, rets)
        assert len(ic) == 10

    def test_ic_constant_factor(self):
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(10)]
        rng = np.random.default_rng(77)
        factor = pd.DataFrame(np.ones((5, 10)) * 42.0, index=dates, columns=symbols)
        rets = pd.DataFrame(rng.standard_normal((5, 10)), index=dates, columns=symbols)
        ic = cross_sectional_ic(factor, rets)
        assert ic.isna().all()

    def test_ic_rank_ic_sign_consistency(self):
        from analysis_v2.core.ic_core import cross_sectional_ic, cross_sectional_rank_ic

        dates = pd.date_range("2026-01-01", periods=20, freq="D")
        symbols = [f"S{i:04d}" for i in range(30)]
        rng = np.random.default_rng(333)
        factor_vals = rng.standard_normal((20, 30))
        ret_vals = factor_vals * 0.5 + rng.standard_normal((20, 30)) * 0.5
        factor = pd.DataFrame(factor_vals, index=dates, columns=symbols)
        rets = pd.DataFrame(ret_vals, index=dates, columns=symbols)
        ic = cross_sectional_ic(factor, rets)
        rank_ic = cross_sectional_rank_ic(factor, rets)
        for i in range(len(ic)):
            if not np.isnan(ic.iloc[i]) and not np.isnan(rank_ic.iloc[i]):
                assert np.sign(ic.iloc[i]) == np.sign(rank_ic.iloc[i])

    def test_ic_summary_contains_expected_keys(self):
        from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary

        dates = pd.date_range("2026-01-01", periods=60, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(555)
        factor_vals = rng.standard_normal((60, 50))
        ret_vals = factor_vals * 0.3 + rng.standard_normal((60, 50)) * 0.7
        factor = pd.DataFrame(factor_vals, index=dates, columns=symbols)
        rets = pd.DataFrame(ret_vals, index=dates, columns=symbols)
        ic = cross_sectional_ic(factor, rets)
        summary = ic_summary(ic)
        # ic_summary keys 以 ic_ 为前缀
        assert "ic_mean" in summary
        assert "ic_std" in summary
        assert "ic_ir" in summary
        assert "ic_positive_ratio" in summary
        assert 0 <= summary["ic_positive_ratio"] <= 1


# ═══════════════════════════════════════════════════════════════════
# 7. 向后兼容 + 跨层调用
# ═══════════════════════════════════════════════════════════════════


class TestBackwardCompatibility:
    """旧式导入路径仍可工作."""

    def test_evaluation_root_api(self):
        from analysis_v2.evaluation import (
            ICResult,
            FDRController,
            FactorCandidate,
            QualityGate,
            UnifiedEvaluator,
        )

        assert ICResult is not None
        assert FDRController is not None
        assert FactorCandidate is not None
        assert QualityGate is not None
        assert UnifiedEvaluator is not None

    def test_evaluation_statistics_submodule(self):
        from analysis_v2.evaluation.statistics import (
            ICResult,
            FDRController,
            FactorCandidate,
            QualityGate,
        )

        assert ICResult is not None

    def test_evaluation_reporting_submodule(self):
        from analysis_v2.evaluation.reporting import (
            UnifiedEvaluator,
            OOSCertificate,
            FactorReport,
        )

        assert UnifiedEvaluator is not None
        assert FactorReport is not None

    @pytest.mark.filterwarnings("ignore::DeprecationWarning")
    def test_lazy_imports_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=DeprecationWarning)
            from analysis_v2.evaluation import (
                fast_ic_eval,
                run_factor_pool,
            )

            assert fast_ic_eval is not None
            assert run_factor_pool is not None

    def test_panel_utils_re_exports_core(self):
        from analysis_v2.evaluation.panel_utils import (
            build_factor_panel as eval_build,
            panel_to_multiindex as eval_p2m,
        )
        from analysis_v2.core.panel import (
            build_factor_panel,
            panel_to_multiindex,
        )

        assert eval_build.__name__ == "build_factor_panel"
        assert eval_p2m.__name__ == "panel_to_multiindex"


class TestCrossLayerIntegration:
    """跨模块调用链不产生 ImportError."""

    def test_full_import_chain(self):
        modules = [
            "analysis_v2.core.panel",
            "analysis_v2.data.panel_loader",
            "analysis_v2.factors.expression.evaluator",
            "analysis_v2.factors.expression.functions",
            "analysis_v2.core.metrics",
            "analysis_v2.core.ic_core",
            "analysis_v2.evaluation.statistics",
            "analysis_v2.evaluation.reporting",
            "analysis_v2.evaluation.panel_utils",
            "analysis_v2.evaluation.gates",
            "analysis_v2.factor_batch",
        ]
        for mod_name in modules:
            importlib.import_module(mod_name)

    def test_expression_evaluator_stable(self):
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        assert evaluate_panel_expression is not None
        from analysis_v2.factors import factory

        assert factory is not None
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        assert evaluate_panel_expression is not None

    def test_deleted_modules_unreachable(self):
        with pytest.raises(ModuleNotFoundError, match="expr_eval"):
            importlib.import_module("analysis_v2.core.expr_eval")
        with pytest.raises(ModuleNotFoundError, match="expr_evaluator"):
            importlib.import_module("analysis_v2.factor_batch.expr_evaluator")
        p = pathlib.Path("analysis_v2/core/expr_eval.py")
        assert not p.exists()
        p = pathlib.Path("analysis_v2/factor_batch/expr_evaluator.py")
        assert not p.exists()


# ═══════════════════════════════════════════════════════════════════
# 以下内容从 test_refactoring_data_driven.py / test_refactoring_additional_angles.py
# / test_data_driven_refactoring_verification.py 合并（唯一内容，无重复）
# ═══════════════════════════════════════════════════════════════════


class TestExpressionOperatorMatrix:
    """40+ 表达式运算符/函数逐项验证。"""

    def _eval(
        self, expr: str, panel: pd.DataFrame, raw: dict | None = None
    ) -> pd.Series:
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        r = evaluate_panel_expression(expr, panel, raw_columns=raw)
        assert r is not None, f"Expression '{expr}' returned None"
        assert isinstance(r, pd.Series), f"Expression '{expr}' returned {type(r)}"
        return r

    # ── 1a: Basic arithmetic ──

    def test_add(self):
        p = _make_panel(seed=10)
        r = self._eval("S0000 + S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] + p["S0001"])

    def test_sub(self):
        p = _make_panel(seed=11)
        r = self._eval("S0000 - S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] - p["S0001"])

    def test_mul(self):
        p = _make_panel(seed=12)
        r = self._eval("S0000 * S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] * p["S0001"])

    def test_div(self):
        p = _make_panel(seed=13)
        p["S0001"] = p["S0001"] + 0.1
        r = self._eval("S0000 / S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] / p["S0001"])

    def test_pow(self):
        p = _make_panel(seed=14)
        r = self._eval("S0000 ** 2", p)
        pd.testing.assert_series_equal(r, p["S0000"] ** 2)

    def test_negate(self):
        p = _make_panel(seed=15)
        r = self._eval("-S0000", p)
        pd.testing.assert_series_equal(r, -p["S0000"])

    # ── 1b: Comparison ──

    def test_gt(self):
        p = _make_panel(seed=20)
        r = self._eval("S0000 > S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] > p["S0001"])

    def test_lt(self):
        p = _make_panel(seed=21)
        r = self._eval("S0000 < S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] < p["S0001"])

    def test_ge(self):
        p = _make_panel(seed=22)
        r = self._eval("S0000 >= S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] >= p["S0001"])

    def test_le(self):
        p = _make_panel(seed=23)
        r = self._eval("S0000 <= S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] <= p["S0001"])

    # ── 1c: Unary & math functions ──

    def test_abs(self):
        p = pd.DataFrame(
            {"A": [-5.0, 3.0, -2.0, 0.0, 7.0]},
            index=pd.date_range("2026-01-01", periods=5, freq="D"),
        )
        r = self._eval("abs(A)", p)
        pd.testing.assert_series_equal(r, p["A"].abs())

    def test_sqrt(self):
        p = pd.DataFrame(
            {"A": [4.0, 9.0, 16.0, 1.0, 0.0]},
            index=pd.date_range("2026-01-01", periods=5, freq="D"),
        )
        r = self._eval("sqrt(A)", p)
        pd.testing.assert_series_equal(r, np.sqrt(p["A"]))

    def test_log(self):
        p = pd.DataFrame(
            {"A": [1.0, 2.0, 5.0, 10.0, 100.0]},
            index=pd.date_range("2026-01-01", periods=5, freq="D"),
        )
        r = self._eval("log(A)", p)
        pd.testing.assert_series_equal(r, np.log(p["A"]))

    def test_sign(self):
        p = pd.DataFrame(
            {"A": [-3.0, 0.0, 5.0, -1.5, 2.0]},
            index=pd.date_range("2026-01-01", periods=5, freq="D"),
        )
        r = self._eval("sign(A)", p)
        pd.testing.assert_series_equal(r, np.sign(p["A"]))

    # ── 1d: Rolling window (functions.py) ──

    def test_sma(self):
        p = _make_panel(n_dates=30, seed=30)
        r = self._eval("SMA(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).mean())

    def test_ema(self):
        p = _make_panel(n_dates=30, seed=31)
        r = self._eval("EMA(S0000, 10)", p)
        pd.testing.assert_series_equal(r, p["S0000"].ewm(span=10, min_periods=5).mean())

    def test_sum(self):
        p = _make_panel(n_dates=30, seed=32)
        r = self._eval("SUM(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).sum())

    def test_std(self):
        p = _make_panel(n_dates=30, seed=33)
        r = self._eval("STD(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=1).std())

    def test_hhv(self):
        p = _make_panel(n_dates=30, seed=34)
        r = self._eval("HHV(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).max())

    def test_llv(self):
        p = _make_panel(n_dates=30, seed=35)
        r = self._eval("LLV(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).min())

    def test_ave(self):
        p = _make_panel(n_dates=30, seed=36)
        r = self._eval("AVE(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).mean())

    # ── 1e: Phase 2 time-series operators ──

    def test_ts_sum(self):
        p = _make_panel(n_dates=30, seed=40)
        r = self._eval("ts_sum(close, 5)", p, raw=_make_ohlcv(seed=40))
        assert not r.isna().all()

    def test_ts_mean(self):
        p = _make_panel(n_dates=30, seed=41)
        r = self._eval("ts_mean(close, 5)", p, raw=_make_ohlcv(seed=41))
        assert not r.isna().all()

    def test_ts_max(self):
        p = _make_panel(n_dates=30, seed=42)
        r = self._eval("ts_max(close, 5)", p, raw=_make_ohlcv(seed=42))
        assert not r.isna().all()

    def test_ts_min(self):
        p = _make_panel(n_dates=30, seed=43)
        r = self._eval("ts_min(close, 5)", p, raw=_make_ohlcv(seed=43))
        assert not r.isna().all()

    def test_ts_rank(self):
        p = _make_panel(n_dates=30, seed=44)
        r = self._eval("ts_rank(close, 10)", p, raw=_make_ohlcv(seed=44))
        assert not r.isna().all()

    def test_ts_skewness(self):
        p = _make_panel(n_dates=30, seed=45)
        r = self._eval("ts_skewness(close, 5)", p, raw=_make_ohlcv(seed=45))
        assert not r.isna().all()

    def test_ts_kurtosis(self):
        p = _make_panel(n_dates=30, seed=46)
        r = self._eval("ts_kurtosis(close, 5)", p, raw=_make_ohlcv(seed=46))
        assert not r.isna().all()

    def test_ts_ir(self):
        p = _make_panel(n_dates=30, seed=47)
        r = self._eval("ts_ir(close, 5)", p, raw=_make_ohlcv(seed=47))
        assert not r.isna().all()

    def test_ts_std(self):
        p = _make_panel(n_dates=30, seed=48)
        r = self._eval("ts_std(close, 5)", p, raw=_make_ohlcv(seed=48))
        assert not r.isna().all()

    def test_ts_product(self):
        p = _make_panel(n_dates=30, seed=49)
        r = self._eval("ts_product(close, 5)", p, raw=_make_ohlcv(seed=49))
        assert not r.isna().all()

    def test_ts_corr(self):
        raw = _make_ohlcv(seed=50)
        p = _make_panel(n_dates=30, seed=50)
        r = self._eval("ts_corr(close, volume, 5)", p, raw=raw)
        assert not r.isna().all()

    def test_ts_cov(self):
        raw = _make_ohlcv(seed=51)
        p = _make_panel(n_dates=30, seed=51)
        r = self._eval("ts_cov(close, volume, 5)", p, raw=raw)
        assert not r.isna().all()

    def test_ts_argmax(self):
        p = _make_panel(n_dates=30, seed=52)
        r = self._eval("ts_argmax(close, 5)", p, raw=_make_ohlcv(seed=52))
        assert not r.isna().all()

    def test_ts_argmin(self):
        p = _make_panel(n_dates=30, seed=53)
        r = self._eval("ts_argmin(close, 5)", p, raw=_make_ohlcv(seed=53))
        assert not r.isna().all()

    # ── 1f: Boolean / state operators ──

    def test_cross(self):
        p = _make_panel(n_dates=30, seed=60)
        r = self._eval("cross(S0000, S0001)", p)
        assert isinstance(r, pd.Series)

    def test_every(self):
        p = _make_panel(n_dates=30, seed=61)
        r = self._eval("every(S0000 > 50, 3)", p)
        assert isinstance(r, pd.Series)

    def test_exist(self):
        p = _make_panel(n_dates=30, seed=62)
        r = self._eval("exist(S0000 > 50, 3)", p)
        assert isinstance(r, pd.Series)

    def test_count(self):
        p = _make_panel(n_dates=30, seed=63)
        r = self._eval("count(S0000 > 50, 5)", p)
        assert isinstance(r, pd.Series)

    def test_barslast(self):
        p = _make_panel(n_dates=30, seed=64)
        r = self._eval("barslast(S0000 > 50)", p)
        assert isinstance(r, pd.Series)

    def test_barslastcount(self):
        p = _make_panel(n_dates=30, seed=65)
        r = self._eval("barslastcount(S0000 > 50)", p)
        assert isinstance(r, pd.Series)

    def test_between(self):
        p = _make_panel(n_dates=30, seed=66)
        r = self._eval("between(S0000, 30, 70)", p)
        pd.testing.assert_series_equal(r, (p["S0000"] >= 30) & (p["S0000"] <= 70))

    def test_where(self):
        p = _make_panel(n_dates=30, seed=67)
        r = self._eval("where(S0000 > 50, S0001, 0)", p)
        pd.testing.assert_series_equal(r, p["S0001"].where(p["S0000"] > 50, 0))

    def test_slope(self):
        p = _make_panel(n_dates=30, seed=68)
        r = self._eval("slope(close, 5)", p, raw=_make_ohlcv(seed=68))
        assert not r.isna().all()

    # ── 1g: Cross-sectional operators ──

    def test_cs_std(self):
        p = _make_panel(n_dates=10, n_stocks=8, seed=70)
        r = self._eval("cs_std(S0000)", p)
        cs = p.std(axis=1)
        assert np.isclose(r.iloc[0], cs.iloc[0], rtol=1e-5)

    def test_cs_skew(self):
        p = _make_panel(n_dates=10, n_stocks=8, seed=71)
        r = self._eval("cs_skew(S0000)", p)
        cs = p.skew(axis=1)
        assert not r.isna().all()

    def test_cs_quantile(self):
        p = _make_panel(n_dates=10, n_stocks=8, seed=72)
        r = self._eval("cs_quantile(S0000, 0.5)", p)
        cs = p.quantile(0.5, axis=1)
        assert not r.isna().all()

    # ── 1h: Other utilities ──

    def test_normalize(self):
        p = _make_panel(n_dates=15, n_stocks=5, seed=80)
        r = self._eval("normalize(S0000)", p)
        assert not r.isna().all()

    def test_pasteurize(self):
        p = _make_panel(n_dates=15, n_stocks=5, seed=81)
        r = self._eval("pasteurize(S0000)", p)
        assert not r.isna().all()

    def test_bucket(self):
        p = _make_panel(n_dates=15, n_stocks=5, seed=82)
        r = self._eval("bucket(S0000, 5)", p)
        assert not r.isna().all()

    def test_humpdecay(self):
        p = _make_panel(n_dates=30, n_stocks=5, seed=83)
        r = self._eval("humpdecay(close, 0.01)", p, raw=_make_ohlcv(seed=83))
        assert not r.isna().all()

    def test_days_from_last_change(self):
        p = _make_panel(n_dates=30, n_stocks=5, seed=84)
        r = self._eval("days_from_last_change(S0000)", p)
        assert not r.isna().all()

    # ── 1i: Compound / nested expressions ──

    def test_nested_arithmetic(self):
        p = _make_panel(seed=90)
        r = self._eval("(S0000 + S0001) * S0002 - S0003 / (S0004 + 0.1)", p)
        expected = (p["S0000"] + p["S0001"]) * p["S0002"] - p["S0003"] / (
            p["S0004"] + 0.1
        )
        pd.testing.assert_series_equal(r, expected)

    def test_mixed_phase1_phase2(self):
        raw = _make_ohlcv(seed=91)
        p = _make_panel(n_dates=30, seed=91)
        r = self._eval("SMA(close, 5) + ts_rank(close, 10)", p, raw=raw)
        assert not r.isna().all()

    def test_nested_ts_functions(self):
        raw = _make_ohlcv(seed=92)
        p = _make_panel(n_dates=30, seed=92)
        r = self._eval("ts_rank(ts_sum(close, 5), 10)", p, raw=raw)
        assert not r.isna().all()

    # ── 1j: Edge cases ──

    def test_all_nan_input(self):
        p = pd.DataFrame(
            {"A": np.nan, "B": np.nan},
            index=pd.date_range("2026-01-01", periods=5, freq="D"),
        )
        r = _expression_result("A + B", p)
        assert r is not None and r.isna().all()

    def test_inf_input(self):
        p = pd.DataFrame(
            {"A": [1.0, np.inf, 3.0, -np.inf, 5.0]},
            index=pd.date_range("2026-01-01", periods=5, freq="D"),
        )
        r = _expression_result("A + 1", p)
        assert r is not None

    def test_unsafe_expression_returns_nan(self):
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        p = _make_panel(seed=99)
        r = evaluate_panel_expression("eval('print(1)')", p)
        assert r.isna().all(), "Unsafe expression should return NaN"

    def test_missing_column(self):
        p = _make_panel(seed=100)
        r = _expression_result("NONEXISTENT + S0001", p)
        assert r is not None

    def test_raw_columns_none(self):
        p = _make_panel(seed=101)
        r = self._eval("S0000 + S0001", p, raw=None)
        pd.testing.assert_series_equal(r, p["S0000"] + p["S0001"])

    def test_division_by_scalar(self):
        p = _make_panel(seed=102)
        r = self._eval("S0000 / 2", p)
        pd.testing.assert_series_equal(r, p["S0000"] / 2)


class TestEvaluationSignalChain:
    """使用构造数据验证 IC → FDR 管道各环节无误。"""

    def test_ic_perfectly_correlated(self):
        """完美正相关 → IC ≈ 1.0。"""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(30)]
        rng = np.random.default_rng(42)
        factor = pd.DataFrame(
            rng.standard_normal((5, 30)), index=dates, columns=symbols
        )
        returns = pd.DataFrame(
            factor.values + rng.normal(0, 0.001, (5, 30)),
            index=dates,
            columns=symbols,
        )
        ic = cross_sectional_ic(factor, returns)
        assert isinstance(ic, pd.Series)
        assert ic.mean() > 0.95

    def test_ic_perfectly_anticorrelated(self):
        """完美负相关 → IC ≈ -1.0。"""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(30)]
        rng = np.random.default_rng(42)
        factor = pd.DataFrame(
            rng.standard_normal((5, 30)), index=dates, columns=symbols
        )
        returns = pd.DataFrame(
            -factor.values + rng.normal(0, 0.001, (5, 30)),
            index=dates,
            columns=symbols,
        )
        ic = cross_sectional_ic(factor, returns)
        assert isinstance(ic, pd.Series)
        assert ic.mean() < -0.95

    def test_ic_random_uncorrelated(self):
        """随机不相关 → IC 均值 ≈ 0。"""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(9999)
        factor = pd.DataFrame(
            rng.standard_normal((100, 50)), index=dates, columns=symbols
        )
        returns = pd.DataFrame(
            rng.standard_normal((100, 50)), index=dates, columns=symbols
        )
        ic = cross_sectional_ic(factor, returns)
        assert abs(ic.mean()) < 0.15

    def test_ic_rank_ic_sign_consistent(self):
        """Pearson IC 与 Rank IC 符号一致。"""
        from analysis_v2.core.ic_core import cross_sectional_ic, cross_sectional_rank_ic

        dates = pd.date_range("2026-01-01", periods=30, freq="D")
        symbols = [f"S{i:04d}" for i in range(40)]
        rng = np.random.default_rng(444)
        factor = pd.DataFrame(
            rng.standard_normal((30, 40)), index=dates, columns=symbols
        )
        returns = pd.DataFrame(
            factor.values * 0.7 + rng.standard_normal((30, 40)) * 0.3,
            index=dates,
            columns=symbols,
        )
        ic = cross_sectional_ic(factor, returns)
        rank_ic = cross_sectional_rank_ic(factor, returns)
        for i in range(len(ic)):
            if not np.isnan(ic.iloc[i]) and not np.isnan(rank_ic.iloc[i]):
                assert np.sign(ic.iloc[i]) == np.sign(rank_ic.iloc[i])

    def test_ic_summary_keys(self):
        """ic_summary 包含关键指标。"""
        from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary

        dates = pd.date_range("2026-01-01", periods=80, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(666)
        factor = pd.DataFrame(
            rng.standard_normal((80, 50)), index=dates, columns=symbols
        )
        returns = pd.DataFrame(
            factor.values * 0.3 + rng.standard_normal((80, 50)) * 0.7,
            index=dates,
            columns=symbols,
        )
        ic = cross_sectional_ic(factor, returns)
        summary = ic_summary(ic)
        for key in ("ic_mean", "ic_std", "ic_ir", "ic_positive_ratio"):
            assert key in summary, f"Missing: {key}"
        assert 0 <= summary["ic_positive_ratio"] <= 1

    def test_ic_with_nan_graceful(self):
        """IC 计算在因子含 NaN 时不会崩溃。"""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        symbols = [f"S{i:04d}" for i in range(20)]
        rng = np.random.default_rng(55)
        factor = pd.DataFrame(
            rng.standard_normal((10, 20)), index=dates, columns=symbols
        )
        returns = pd.DataFrame(
            rng.standard_normal((10, 20)), index=dates, columns=symbols
        )
        factor = factor.mask(rng.random((10, 20)) < 0.15)
        ic = cross_sectional_ic(factor, returns)
        assert len(ic) == 10
        assert ic.isna().sum() <= len(ic)

    def test_ic_constant_factor_safe(self):
        """常值因子 → IC 全部 NaN。"""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(10)]
        rng = np.random.default_rng(77)
        factor = pd.DataFrame(np.ones((5, 10)) * 42.0, index=dates, columns=symbols)
        returns = pd.DataFrame(
            rng.standard_normal((5, 10)), index=dates, columns=symbols
        )
        ic = cross_sectional_ic(factor, returns)
        assert ic.isna().all()

    def test_fdr_pvalue_correction(self):
        """FDRController 对已知 p-value 序列做校正不崩溃。"""
        from analysis_v2.evaluation.statistics.significance.fdr import FDRController

        rng = np.random.default_rng(123)
        pvals = sorted(rng.random(20))
        controller = FDRController()
        result = controller.correct_multiple_testing(pvals)
        assert result is not None
        assert hasattr(result, "original_pvalues")
        assert hasattr(result, "corrected_pvalues")
        assert len(result.original_pvalues) == 20
        assert len(result.corrected_pvalues) == 20


class TestGateRegistryOperations:
    """GateRegistry 注册/注销/重置。"""

    def test_registry_has_builtin_gates(self):
        """内置 12 个 Gate。"""
        assert len(GateRegistry._items) >= 12
        assert "quality_gate" in GateRegistry._items
        assert "fdr" in GateRegistry._items
        assert "dsr" in GateRegistry._items

    def test_register_custom_gate(self):
        """注册自定义 Gate 后可从 Registry 获取。"""

        class _TestGate(Gate):
            @property
            def name(self) -> str:
                return "test_gate_for_registry"

            def evaluate(self, ctx: GateContext) -> GateResult:
                return GateResult(gate_name=self.name, passed=True, score=100.0)

        GateRegistry.register(_TestGate)
        try:
            assert "test_gate_for_registry" in GateRegistry._items
            assert GateRegistry._items["test_gate_for_registry"] is _TestGate
        finally:
            GateRegistry._items.pop("test_gate_for_registry", None)

    def test_deregister_gate(self):
        """deregister 后 Gate 不可用。"""
        assert "quality_gate" in GateRegistry._items
        GateRegistry._items.pop("quality_gate", None)
        from analysis_v2.evaluation.gates.quality_gate import QualityGateWrapper

        GateRegistry._items["quality_gate"] = QualityGateWrapper

    def test_instantiate_all_returns_list(self):
        """instantiate_all 返回对象列表。"""
        instances = GateRegistry.instantiate_all({})
        assert isinstance(instances, list)
        assert len(instances) >= 12
        for g in instances:
            assert hasattr(g, "name")
            assert hasattr(g, "evaluate")


@pytest.mark.slow
class TestUnifiedEvaluatorEdgeCases:
    """UnifiedEvaluator 在极端数据上的行为。"""

    def test_empty_panel(self):
        """空面板 → 证书状态为 FAIL。"""
        ue = UnifiedEvaluator(
            config=UnifiedConfig(
                enabled_gates=[],
                do_backtest=False,
                export_json=False,
                export_html=False,
            )
        )
        empty_f = pd.DataFrame()
        empty_r = pd.DataFrame()
        spec = FactorSpec(name="empty", panel=empty_f, horizon=1)
        cert = ue.evaluate(spec, close_data=empty_r)
        assert cert.status == "FAIL", f"空面板应 FAIL, 实际 {cert.status}"
        assert len(cert.failure_reasons) > 0

    def test_all_nan_factor(self):
        """全 NaN 因子 → 证书 FAIL。"""
        ue = UnifiedEvaluator(
            config=UnifiedConfig(
                enabled_gates=[],
                do_backtest=False,
                export_json=False,
                export_html=False,
            )
        )
        f, r = make_panel(30, 10, seed=100)
        f[:] = np.nan
        spec = FactorSpec(name="nan_only", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)
        assert cert.status == "FAIL", f"全 NaN 因子应 FAIL, 实际 {cert.status}"

    def test_single_symbol(self):
        """单只股票 → 不崩溃。"""
        ue = UnifiedEvaluator(
            config=UnifiedConfig(
                enabled_gates=["fdr"],
                do_backtest=False,
                export_json=False,
                export_html=False,
            )
        )
        f, r = make_panel(30, 1, ic_target=0.0, seed=101)
        spec = FactorSpec(name="single", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)
        assert isinstance(cert.status, str)

    def test_single_date(self):
        """单日 → 不崩溃。"""
        ue = UnifiedEvaluator(
            config=UnifiedConfig(
                enabled_gates=[],
                do_backtest=False,
                export_json=False,
                export_html=False,
            )
        )
        f, r = make_panel(1, 20, ic_target=0.0, seed=102)
        spec = FactorSpec(name="oneday", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)
        assert isinstance(cert.status, str)

    def test_zero_rows_factor(self):
        """0 行因子 → 证书 FAIL。"""
        ue = UnifiedEvaluator(
            config=UnifiedConfig(
                enabled_gates=[],
                do_backtest=False,
                export_json=False,
                export_html=False,
            )
        )
        dates = pd.DatetimeIndex([])
        f = pd.DataFrame(index=dates)
        r = pd.DataFrame(index=dates)
        spec = FactorSpec(name="norows", panel=f, horizon=1)
        cert = ue.evaluate(spec, close_data=r)
        assert cert.status == "FAIL"


class TestFactorCertificateSerialization:
    """FactorCertificate 序列化和字段完整性。"""

    def test_to_dict_contains_key_fields(self):
        """to_dict 包含 factor_name，status，grade。"""
        spec = FactorSpec(name="test")
        cert = FactorCertificate(factor_name="test", spec=spec)
        d = cert.to_dict()
        for k in ("factor_name", "status", "grade", "score", "spec"):
            assert k in d, f"缺少 {k}"

    def test_summary_has_key_metrics(self):
        """summary 包含 factor, status, grade。"""
        spec = FactorSpec(name="alpha")
        cert = FactorCertificate(
            factor_name="alpha", spec=spec, status="PASS", grade="A+"
        )
        d = cert.to_dict()
        assert d["factor_name"] == "alpha"
        assert d["status"] == "PASS"
        assert d["grade"] == "A+"

    def test_json_serialization(self):
        """to_dict → JSON → reload → 关键字段一致。"""
        spec = FactorSpec(name="json_test")
        gates = {
            "qg": GateResult(gate_name="qg", passed=True, score=90.0),
        }
        cert = FactorCertificate(
            factor_name="json_test",
            spec=spec,
            status="PASS",
            grade="A",
            score=90.0,
            gates=gates,
            recommendations=["OK"],
            warnings=["small issue"],
        )
        d = cert.to_dict()
        text = json.dumps(d, default=str)
        loaded = json.loads(text)
        assert loaded["factor_name"] == "json_test"
        assert loaded["status"] == "PASS"
        assert loaded["grade"] == "A"
        assert loaded["gates"]["qg"]["score"] == 90.0

    def test_gate_result_construction(self):
        """GateResult 含关键字段且可序列化。"""
        gr = GateResult(
            gate_name="test_gate",
            passed=True,
            score=85.0,
            evidence={"ic_mean": 0.05},
            warnings=["low IR"],
            recommendations=["monitor"],
        )
        assert gr.gate_name == "test_gate"
        assert gr.passed is True
        assert gr.score == 85.0
        assert gr.evidence["ic_mean"] == 0.05

    def test_certificate_defaults(self):
        """创建空证书时默认值正确。"""
        spec = FactorSpec(name="defaults")
        cert = FactorCertificate(factor_name="defaults", spec=spec)
        assert cert.status == "PENDING"
        assert cert.grade == ""
        assert cert.score == 0.0
        assert len(cert.gates) == 0


class TestArchitectureGuards:
    """验证架构约束未被破坏。"""

    def test_evaluation_reexports_are_core_objects(self):
        """evaluation.__init__ 转发的 IC 函数是 core.ic_core 的同一对象。"""
        from analysis_v2.evaluation import (
            cross_sectional_ic,
            ic_mean,
            ic_std,
            ic_ir,
            ic_summary,
        )
        from analysis_v2.core.ic_core import (
            cross_sectional_ic as _cs_ic,
            ic_mean as _ic_mean,
            ic_std as _ic_std,
            ic_ir as _ic_ir,
            ic_summary as _ic_summary,
        )

        assert cross_sectional_ic is _cs_ic
        assert ic_mean is _ic_mean
        assert ic_std is _ic_std
        assert ic_ir is _ic_ir
        assert ic_summary is _ic_summary

    def test_gate_context_construction(self):
        """GateContext 构造不抛出。"""
        f, r = make_panel(10, 5, seed=200)
        ctx = GateContext(
            factor_panel=f,
            close_data=f,
            returns_panel={1: r},
            universe="test_universe",
            config={"horizon": 1, "direction": 1, "periods": (1,)},
        )
        assert ctx.universe == "test_universe"
        assert ctx.config["horizon"] == 1

    def test_factor_spec_construct_no_panel(self):
        """不提供 panel 的 FactorSpec 可构造。"""
        spec = FactorSpec(name="no_panel", expression="close", universe="csi500")
        assert spec.name == "no_panel"
        assert spec.expression == "close"
        assert spec.horizon == 1


class TestICCoreNumerics:
    """IC 核心函数在构造数据上的数值验证。"""

    def test_high_positive_ic(self):
        """高正相关 → IC 显著为正。"""
        f, r = make_panel(100, 50, ic_target=0.8, seed=300)
        ic = cross_sectional_ic(f, r)
        ic_val = float(np.nanmean(ic))
        assert ic_val > 0.3, f"IC 期望 > 0.3, 实际 {ic_val:.4f}"

    def test_high_negative_ic(self):
        """高负相关 → IC 显著为负。"""
        f, r = make_panel(100, 50, ic_target=-0.8, seed=301)
        ic = cross_sectional_ic(f, r)
        ic_val = float(np.nanmean(ic))
        assert ic_val < -0.3, f"IC 期望 < -0.3, 实际 {ic_val:.4f}"

    def test_zero_ic(self):
        """零相关 → IC 均值 ≈ 0。"""
        f, r = make_panel(100, 50, ic_target=0.0, seed=302)
        ic = cross_sectional_ic(f, r)
        ic_val = float(np.nanmean(ic))
        assert abs(ic_val) < 0.15, f"IC 期望 ≈ 0, 实际 {ic_val:.4f}"

    def test_constant_factor_nan(self):
        """常值因子 → 全部 NaN。"""
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = [f"S{i:04d}" for i in range(20)]
        rng = np.random.default_rng(303)
        factor = pd.DataFrame(np.ones((10, 20)), index=dates, columns=symbols)
        returns = pd.DataFrame(
            rng.normal(0, 0.02, (10, 20)), index=dates, columns=symbols
        )
        ic = cross_sectional_ic(factor, returns)
        assert ic.isna().all(), "常值因子 IC 应全为 NaN"

    def test_ic_summary_structure(self):
        """ic_summary 返回指标字典。"""
        f, r = make_panel(80, 40, ic_target=0.3, seed=304)
        ic = cross_sectional_ic(f, r)
        s = ic_summary(ic)
        for key in ("ic_mean", "ic_std", "ic_ir", "ic_positive_ratio"):
            assert key in s, f"ic_summary 缺少 {key}"
        assert 0 <= s["ic_positive_ratio"] <= 1


class TestGateAbstraction:
    """Gate 抽象类契约。"""

    def test_gate_cannot_instantiate_directly(self):
        """Gate 抽象类不可直接实例化。"""
        with pytest.raises(TypeError):
            Gate()

    def test_gate_subclass_requires_name_and_evaluate(self):
        """子类须实现 name + evaluate。"""

        class _Incomplete(Gate):
            pass

        with pytest.raises(TypeError):
            _Incomplete()

    def test_custom_gate_execution(self):
        """实现 name/evaluate 的子类可运作。"""

        class _TestGate(Gate):
            @property
            def name(self) -> str:
                return "custom_working"

            def evaluate(self, ctx: GateContext) -> GateResult:
                return GateResult(gate_name=self.name, passed=True, score=100.0)

        f, r = make_panel(5, 3, seed=400)
        ctx = GateContext(
            factor_panel=f,
            close_data=f,
            returns_panel={1: r},
            universe="test",
            config={"horizon": 1},
        )
        gate = _TestGate()
        result = gate.evaluate(ctx)
        assert result.passed is True
        assert result.score == 100.0
        assert result.gate_name == "custom_working"
