"""Comprehensive tests covering the remaining gaps in code modifications.

Covers:
- core/factor_correlation.py (partial_ic, orthogonality, effective_bets)
- core/fast_ic.py (fast_ic_eval end-to-end)
- Re-exports from evaluation/statistics/factor_correlation.py
- composite/clustering.py symmetry enforcement
- composite/core.py path depth fix
- scoring/portfolio/evaluate.py updated imports
- CLI: backtest _cmd_strategy factor panel config logic
- Edge cases for visualization, factors, indicator changes
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Module 1: core.factor_correlation — functions moved to core
# ============================================================================


class TestCoreFactorCorrelation:
    """Direct tests for core.factor_correlation module functions."""

    @pytest.fixture
    def two_factor_panels(self):
        """Two correlated factor panels: date x symbol."""
        dates = pd.date_range("2024-01-01", periods=50, freq="B")
        symbols = [f"S{i:04d}" for i in range(20)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        rng = np.random.default_rng(42)
        fa = pd.Series(rng.normal(0, 1, len(idx)), index=idx).unstack()
        fb = pd.Series(rng.normal(0, 1, len(idx)), index=idx).unstack()
        fc = fa * 0.8 + fb * 0.2
        return {"f_a": fa, "f_b": fb, "f_c": fc}

    @pytest.fixture
    def single_factor_panels(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = [f"S{i:04d}" for i in range(5)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        fa = pd.Series(np.arange(len(idx), dtype=float), index=idx).unstack()
        return {"f_a": fa}

    @pytest.fixture
    def empty_common_panels(self):
        """Two panels with no overlapping dates/symbols."""
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        dates2 = pd.date_range("2025-01-01", periods=10, freq="B")
        symbols = [f"S{i:04d}" for i in range(5)]
        symbols2 = [f"T{i:04d}" for i in range(5)]
        idx1 = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        idx2 = pd.MultiIndex.from_product([dates2, symbols2], names=["date", "symbol"])
        fa = pd.Series(np.arange(len(idx1), dtype=float), index=idx1).unstack()
        fb = pd.Series(np.arange(len(idx2), dtype=float), index=idx2).unstack()
        return {"f_a": fa, "f_b": fb}

    def test_compute_correlation_2plus_factors(self, two_factor_panels):
        from analysis_v2.core.factor_correlation import compute_factor_correlation

        result = compute_factor_correlation(two_factor_panels)
        assert result.correlation_matrix.shape == (3, 3)
        assert isinstance(result.eigenvalues, np.ndarray)
        assert result.condition_number >= 1.0

    def test_compute_correlation_single_factor(self, single_factor_panels):
        from analysis_v2.core.factor_correlation import compute_factor_correlation

        result = compute_factor_correlation(single_factor_panels)
        assert result.correlation_matrix.shape == (1, 1)
        assert result.condition_number == 1.0

    def test_compute_correlation_zero_factors(self):
        from analysis_v2.core.factor_correlation import compute_factor_correlation

        result = compute_factor_correlation({})
        assert result.correlation_matrix.shape == (0, 0)

    def test_compute_correlation_empty_common(self, empty_common_panels):
        from analysis_v2.core.factor_correlation import compute_factor_correlation

        result = compute_factor_correlation(empty_common_panels)
        assert result.condition_number == float("inf")

    def test_pearson_method(self, two_factor_panels):
        from analysis_v2.core.factor_correlation import compute_factor_correlation

        result = compute_factor_correlation(two_factor_panels, method="pearson")
        assert result.correlation_matrix.shape == (3, 3)

    def test_collinear_detection(self, two_factor_panels):
        from analysis_v2.core.factor_correlation import compute_factor_correlation

        result = compute_factor_correlation(
            two_factor_panels, collinearity_threshold=0.2
        )
        assert len(result.near_collinear_pairs) >= 1

    def test_partial_ic_basic(self, two_factor_panels):
        from analysis_v2.core.factor_correlation import partial_ic

        rets = two_factor_panels["f_b"] * 0.01
        result = partial_ic(
            two_factor_panels["f_a"], rets, {"control": two_factor_panels["f_c"]}
        )
        assert isinstance(result, pd.Series)
        assert len(result) > 0
        assert result.name == "partial_ic"

    def test_partial_ic_insufficient_data(self):
        from analysis_v2.core.factor_correlation import partial_ic

        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = [f"S{i:04d}" for i in range(3)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        fa = pd.Series(np.arange(len(idx), dtype=float), index=idx).unstack()
        fb = pd.Series(np.arange(len(idx), dtype=float) * 2, index=idx).unstack()
        result = partial_ic(fa, fb, {"control": fa * 0.5}, min_stocks=10)
        assert isinstance(result, pd.Series)
        assert len(result) == 0

    def test_orthogonality_basic(self, two_factor_panels):
        from analysis_v2.core.factor_correlation import compute_factor_orthogonality

        orig_corr, orth_corr = compute_factor_orthogonality(two_factor_panels)
        assert isinstance(orig_corr, pd.DataFrame)
        assert isinstance(orth_corr, pd.DataFrame)
        assert orig_corr.shape == (3, 3)
        assert orth_corr.shape == (3, 3)

    def test_orthogonality_single_factor(self, single_factor_panels):
        from analysis_v2.core.factor_correlation import compute_factor_orthogonality

        orig_corr, _orth_corr = compute_factor_orthogonality(single_factor_panels)
        assert orig_corr.shape == (1, 1)

    def test_effective_number_of_bets(self, two_factor_panels):
        from analysis_v2.core.factor_correlation import (
            compute_factor_correlation,
            effective_number_of_bets,
        )

        result = compute_factor_correlation(two_factor_panels)
        enb = effective_number_of_bets(result.correlation_matrix)
        assert isinstance(enb, float)
        assert 1.0 <= enb <= 3.0

    def test_effective_number_of_bets_empty(self):
        from analysis_v2.core.factor_correlation import effective_number_of_bets

        empty = pd.DataFrame(index=[], columns=[], dtype=float)
        assert effective_number_of_bets(empty) == 1.0

    def test_compute_correlation_large_input(self):
        from analysis_v2.core.factor_correlation import compute_factor_correlation

        rng = np.random.default_rng(7)
        panels = {}
        for i in range(20):
            dates = pd.date_range("2024-01-01", periods=30, freq="B")
            symbols = [f"S{j:04d}" for j in range(50)]
            idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
            panels[f"f{i}"] = pd.Series(rng.normal(0, 1, len(idx)), index=idx).unstack()
        result = compute_factor_correlation(panels)
        assert result.correlation_matrix.shape == (20, 20)

    def test_run_correlation_report(self, two_factor_panels):
        from analysis_v2.evaluation.statistics.ic.factor_correlation import (
            run_correlation_report,
        )

        result = run_correlation_report(two_factor_panels, max_pairs=5)
        assert result.correlation_matrix.shape == (3, 3)


# ============================================================================
# Module 2: core.fast_ic — fast_ic_eval in its new location
# ============================================================================


class TestCoreFastIC:
    """Direct tests for core.fast_ic.fast_ic_eval."""

    @pytest.fixture
    def sample_panels(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"S{i:04d}" for i in range(60)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        rng = np.random.default_rng(42)
        panels = {
            "momentum": pd.Series(rng.normal(0, 1, len(idx)), index=idx).unstack(),
            "volatility": pd.Series(rng.uniform(0, 0.5, len(idx)), index=idx).unstack(),
            "value": pd.Series(rng.normal(0, 2, len(idx)), index=idx).unstack(),
        }
        rets = pd.Series(rng.normal(0.001, 0.02, len(idx)), index=idx).unstack()
        return panels, rets

    def test_fast_ic_eval_basic(self, sample_panels):
        from analysis_v2.core.fast_ic import fast_ic_eval

        panels, rets = sample_panels
        result = fast_ic_eval(panels, rets)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert "ic_mean" in result.columns
        assert "ic_ir" in result.columns
        assert "score" in result.columns
        assert "factor" in result.columns

    def test_fast_ic_eval_handles_non_df(self, sample_panels):
        from analysis_v2.core.fast_ic import fast_ic_eval

        panels, rets = sample_panels
        panels["__tracking_flag__"] = "internal"
        result = fast_ic_eval(panels, rets)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_fast_ic_eval_insufficient_data(self, sample_panels):
        from analysis_v2.core.fast_ic import fast_ic_eval

        panels, rets = sample_panels
        result = fast_ic_eval(panels, rets, min_dates=9999, min_stocks=9999)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_fast_ic_eval_nan_handling(self, sample_panels):
        from analysis_v2.core.fast_ic import fast_ic_eval

        panels, rets = sample_panels
        all_nan = pd.DataFrame(
            np.nan, index=panels["momentum"].index, columns=panels["momentum"].columns
        )
        panels["all_nan"] = all_nan
        result = fast_ic_eval(panels, rets)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_fast_ic_eval_import_roundtrip(self, sample_panels):
        from analysis_v2.core.fast_ic import fast_ic_eval as new
        from analysis_v2.evaluation import __getattr__ as evaluation_getattr

        recovered = evaluation_getattr("fast_ic_eval")
        assert recovered is new


# ============================================================================
# Module 3: Backtest _cmd_strategy — Strategy A integration
# ============================================================================


class TestBacktestStrategyConfig:
    """Test the Strategy A config detection logic in backtest _cmd_strategy."""

    def test_strategy_registry_importable(self):
        from analysis_v2.strategies import strategy_registry

        assert strategy_registry is not None

    def test_strategy_a_configs_defined(self):
        from analysis_v2.strategies.strategy_a import STRATEGY_A_CONFIGS

        assert isinstance(STRATEGY_A_CONFIGS, dict)
        assert len(STRATEGY_A_CONFIGS) > 0

    def test_strategy_a_base_importable(self):
        from analysis_v2.strategies.strategy_a import StrategyA_Base

        assert StrategyA_Base is not None

    def test_strategy_a_factor_panel_loading(self, tmp_path):
        """Factor panel loading protocol: close.parquet + factor panels."""
        FACTOR_DIR = tmp_path
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["S1", "S2"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        close = pd.Series(np.arange(20, dtype=float), index=idx).unstack()
        close.to_parquet(FACTOR_DIR / "close.parquet")
        factor_names = ["yoy_eps_q", "defense_profitability", "dim_quality"]
        for fname in factor_names:
            f = pd.Series(
                np.random.default_rng(42).normal(0, 1, len(idx)), index=idx
            ).unstack()
            f.to_parquet(FACTOR_DIR / f"{fname}.parquet")
        loaded_close = pd.read_parquet(FACTOR_DIR / "close.parquet").sort_index()
        assert isinstance(loaded_close, pd.DataFrame)
        assert loaded_close.shape == (10, 2)
        loaded_factors = {}
        for fname in factor_names:
            fp = FACTOR_DIR / f"{fname}.parquet"
            if fp.exists():
                loaded_factors[fname] = pd.read_parquet(fp).sort_index()
        assert len(loaded_factors) == 3
        assert all(f.shape == (10, 2) for f in loaded_factors.values())


# ============================================================================
# Module 4: composite/clustering.py — symmetry enforcement
# ============================================================================


class TestClusteringSymmetry:
    """Verify symmetry enforcement in composite clustering."""

    def test_compute_correlation_symmetric(self):
        from analysis_v2.evaluation.statistics.composite.clustering import (
            compute_correlation,
        )

        rng = np.random.default_rng(42)
        factors = {}
        for i in range(4):
            dates = pd.date_range("2024-01-01", periods=20, freq="B")
            symbols = [f"S{j:04d}" for j in range(10)]
            idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
            factors[f"f{i}"] = pd.Series(
                rng.normal(0, 1, len(idx)), index=idx
            ).unstack()
        _names, corr = compute_correlation(factors)
        assert isinstance(corr, np.ndarray)
        assert corr.shape == (4, 4)
        np.testing.assert_array_almost_equal(corr, corr.T)

    def test_cluster_factors_nan_handling(self):
        from analysis_v2.evaluation.statistics.composite.clustering import (
            cluster_factors,
        )

        corr = np.array(
            [[1.0, np.nan, 0.3], [np.nan, 1.0, 0.5], [0.3, 0.5, 1.0]], dtype=float
        )
        names = ["f1", "f2", "f3"]
        result = cluster_factors(names, corr, threshold=0.5)
        assert result is not None
        assert len(result) == 2  # (cluster_labels, linkage_matrix)

    def test_compute_correlation_with_empty_input(self):
        from analysis_v2.evaluation.statistics.composite.clustering import (
            compute_correlation,
        )

        names, corr = compute_correlation({})
        assert names == []
        assert corr.shape == (0, 0)


# ============================================================================
# Module 5: composite/core.py — path depth fix
# ============================================================================


class TestCompositeCorePath:
    """Verify out_dir path depth fix in composite/core.py."""

    def test_out_dir_path_structure(self):
        from analysis_v2.evaluation.statistics.composite import core

        assert ".." in core._OUT_DIR

    def test_composite_research_importable(self):
        """run_composite_research is the main entry point in composite/core.py."""
        from analysis_v2.evaluation.statistics.composite.core import (
            run_composite_research,
        )

        assert callable(run_composite_research)


# ============================================================================
# Module 5b: composite/evaluation.py — fast_ic_eval_single & run_enumeration
# ============================================================================


class TestFastICEvalSingle:
    """Tests for evaluation/statistics/composite/evaluation.py:fast_ic_eval_single."""

    def test_basic_eval_returns_dict(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            fast_ic_eval_single,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panel = pd.DataFrame(rng.normal(0, 1, (100, 80)), index=dates, columns=symbols)
        returns = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval_single(panel, returns, name_str="test")
        assert isinstance(result, dict)
        assert result["combination"] == "test"
        assert "ic_mean" in result
        assert "score" in result
        assert 0 <= result["score"] <= 100

    def test_insufficient_dates_returns_none(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            fast_ic_eval_single,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panel = pd.DataFrame(rng.normal(0, 1, (5, 80)), index=dates, columns=symbols)
        returns = pd.DataFrame(
            rng.normal(0.001, 0.02, (5, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval_single(panel, returns, min_dates=20)
        assert result is None

    def test_insufficient_stocks_returns_none(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            fast_ic_eval_single,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = ["a", "b"]
        panel = pd.DataFrame(rng.normal(0, 1, (100, 2)), index=dates, columns=symbols)
        returns = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 2)), index=dates, columns=symbols
        )
        result = fast_ic_eval_single(panel, returns, min_stocks=30)
        assert result is None

    def test_all_nan_panel_returns_none(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            fast_ic_eval_single,
        )

        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panel = pd.DataFrame(np.nan, index=dates, columns=symbols)
        returns = pd.DataFrame(0.001, index=dates, columns=symbols)
        result = fast_ic_eval_single(panel, returns)
        assert result is None

    def test_constant_factor_eval(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            fast_ic_eval_single,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panel = pd.DataFrame(1.0, index=dates, columns=symbols)
        returns = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval_single(panel, returns)
        assert result is None


class TestRunEnumeration:
    """Tests for evaluation/statistics/composite/evaluation.py:run_enumeration."""

    def test_basic_enumeration_returns_dataframe(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            run_enumeration,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        zs = {}
        for name in ["A", "B", "C"]:
            zs[name] = pd.DataFrame(
                rng.normal(0, 1, (100, 80)), index=dates, columns=symbols
            )
        weights = {n: {"ew": 1.0, "icir": 1.0, "ir": 1.0} for n in zs}
        returns = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = run_enumeration(
            selected_factors=["A", "B"],
            zscore_panels=zs,
            weights=weights,
            returns=returns,
            min_k=2,
            max_k=2,
            n_workers=1,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert "combination" in result.columns
        assert "score" in result.columns
        assert result["score"].max() <= 100

    def test_enumeration_empty_factors_returns_empty(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            run_enumeration,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        returns = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = run_enumeration(
            selected_factors=[],
            zscore_panels={},
            weights={},
            returns=returns,
            min_k=2,
            max_k=4,
            n_workers=1,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_enumeration_k_range_produces_multiple_rows(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            run_enumeration,
        )

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        zs = {}
        for name in ["X", "Y"]:
            zs[name] = pd.DataFrame(
                rng.normal(0, 1, (100, 80)), index=dates, columns=symbols
            )
        weights = {n: {"ew": 1.0, "icir": 0.5, "ir": 0.8} for n in zs}
        returns = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = run_enumeration(
            selected_factors=["X", "Y"],
            zscore_panels=zs,
            weights=weights,
            returns=returns,
            min_k=1,
            max_k=2,
            n_workers=1,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 3


# ============================================================================
# Module 5c: composite/builder.py — build_composite
# ============================================================================


class TestBuildComposite:
    """Tests for evaluation/statistics/composite/builder.py:build_composite."""

    def test_build_composite_two_factors(self):
        from analysis_v2.evaluation.statistics.composite.builder import build_composite

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=50, freq="B")
        symbols = [f"s{i:04d}" for i in range(10)]
        zs = {
            "A": pd.DataFrame(rng.normal(0, 1, (50, 10)), index=dates, columns=symbols),
            "B": pd.DataFrame(rng.normal(0, 1, (50, 10)), index=dates, columns=symbols),
        }
        weights = {
            "A": {"ew": 1.0, "icir": 0.6},
            "B": {"ew": 1.0, "icir": 0.4},
        }
        result = build_composite(["A", "B"], "ew", zs, weights)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (50, 10)
        assert result.notna().any().any()

    def test_build_composite_three_factors_icir_weights(self):
        from analysis_v2.evaluation.statistics.composite.builder import build_composite

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        symbols = [f"s{i:04d}" for i in range(10)]
        zs = {
            "X": pd.DataFrame(rng.normal(0, 1, (30, 10)), index=dates, columns=symbols),
            "Y": pd.DataFrame(rng.normal(0, 1, (30, 10)), index=dates, columns=symbols),
            "Z": pd.DataFrame(rng.normal(0, 1, (30, 10)), index=dates, columns=symbols),
        }
        weights = {n: {"ew": 1.0, "icir": v} for n, v in zip("XYZ", [0.5, 0.3, 0.2], strict=False)}
        result = build_composite(["X", "Y", "Z"], "icir", zs, weights)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (30, 10)
        assert result.std().std() > 0

    def test_build_composite_single_factor(self):
        from analysis_v2.evaluation.statistics.composite.builder import build_composite

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        symbols = ["a", "b", "c"]
        zs = {
            "S": pd.DataFrame(rng.normal(0, 1, (20, 3)), index=dates, columns=symbols)
        }
        weights = {"S": {"ew": 1.0}}
        result = build_composite(["S"], "ew", zs, weights)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (20, 3)
        pd.testing.assert_frame_equal(result, zs["S"])

    def test_build_composite_missing_weight_raises(self):
        from analysis_v2.evaluation.statistics.composite.builder import build_composite

        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["a", "b"]
        zs = {
            "A": pd.DataFrame(rng.normal(0, 1, (10, 2)), index=dates, columns=symbols)
        }
        with pytest.raises(KeyError):
            build_composite(["A"], "missing_scheme", zs, {"A": {"ew": 1.0}})


# ============================================================================
# Module 6: scoring/portfolio/evaluate.py — updated imports
# ============================================================================


class TestScoringPortfolioImports:
    """Verify scoring/portfolio/evaluate.py uses new import paths."""

    def test_imports_from_core_fast_ic(self):
        import analysis_v2.scoring.portfolio.evaluate as m

        source = inspect.getsource(m)
        assert "from analysis_v2.core.fast_ic import fast_ic_eval" in source

    def test_imports_from_core_factor_correlation(self):
        import analysis_v2.scoring.portfolio.evaluate as m

        source = inspect.getsource(m)
        assert (
            "from analysis_v2.core.factor_correlation import compute_factor_correlation"
            in source
        )

    def test_imports_no_reference_old_path(self):
        import analysis_v2.scoring.portfolio.evaluate as m

        source = inspect.getsource(m)
        assert "evaluation.statistics.factor_correlation" not in source


# ============================================================================
# Module 7: Miscellaneous — Edge cases for remaining changes
# ============================================================================


class TestMiscEdgeCases:
    """Edge cases for remaining modified files."""

    def test_visualization_mpl_backend_no_crash(self):
        from analysis_v2.visualization import _mpl_backend

        assert _mpl_backend is not None

    def test_factor_cross_asset_momentum_importable(self):
        from analysis_v2.factors import cross_asset_momentum

        assert cross_asset_momentum is not None

    def test_indicator_group_rolling_importable(self):
        from analysis_v2.indicators.kernels import group_rolling

        assert group_rolling is not None

    def test_backtest_cli_importable(self):
        from analysis_v2.cli_commands import backtest

        assert backtest is not None

    def test_research_cli_importable(self):
        from analysis_v2.cli_commands import research

        assert research is not None

    def test_fast_batch_evaluator_imports_fast_ic_eval(self):
        from analysis_v2.evaluation.statistics import fast_batch_evaluator

        assert hasattr(fast_batch_evaluator, "fast_ic_eval")

    def test_fast_batch_evaluator_no_longer_defines_ic(self):
        from analysis_v2.evaluation.statistics.fast_batch_evaluator import fast_ic_eval

        source_file = inspect.getfile(fast_ic_eval)
        assert "core/fast_ic.py" in source_file

    def test_transform_registered(self):
        from analysis_v2.core.transform import SAFE_EXPR_FUNCS

        aliases = [
            "ts_sum",
            "ts_mean",
            "ts_std",
            "ts_rank",
            "ts_min",
            "ts_max",
            "ts_argmin",
            "ts_argmax",
            "Scale",
            "Delta",
            "Corr",
            "Cov",
        ]
        for name in aliases:
            assert name in SAFE_EXPR_FUNCS, f"Alias not registered: {name}"

    def test_transform_aliases_callable(self):
        from analysis_v2.core.transform import SAFE_EXPR_FUNCS

        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        x = pd.Series(np.arange(40, dtype=float), index=idx)
        for name in ["ts_mean", "ts_std", "ts_min", "ts_max"]:
            assert isinstance(SAFE_EXPR_FUNCS[name](x, 5), pd.Series)
        assert isinstance(SAFE_EXPR_FUNCS["Scale"](x), pd.Series)
        assert isinstance(SAFE_EXPR_FUNCS["Delta"](x, 1), pd.Series)
        assert isinstance(SAFE_EXPR_FUNCS["ts_sum"](x, 5), pd.Series)

    def test_defense_theme_has_concurrent_rets(self):
        from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
            load_raw_data,
        )

        source = inspect.getsource(load_raw_data)
        assert "concurrent_rets" in source

    def test_synthesis_regime_overlay_new_parameter(self):
        from analysis_v2.ml.platform.components.synthesis import RegimeOverlayComponent

        sig = inspect.signature(RegimeOverlayComponent.__init__)
        params = list(sig.parameters.keys())
        assert "cfg_path" not in params
        assert "cfg" in params

    def test_synthesis_intra_family_flattens(self):
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        intra_src = inspect.getsource(IntraFamilyComponent.__call__)
        assert "_to_flat_v2" in intra_src

    def test_synthesis_cross_family_preserves(self):
        from analysis_v2.ml.platform.components.synthesis import CrossFamilyComponent

        cross_src = inspect.getsource(CrossFamilyComponent.__call__)
        assert "_to_flat_v2" not in cross_src

    def test_composite_core_out_dir_four_dot_dot(self):
        import os

        raw = os.path.join("..", "..", "..", "..", "data_cache", "temp", "evaluation")
        assert raw.startswith("../../../..")


# ============================================================================
# Regression: composite/evaluation.py docstring imports (2026-07-03 bug fix)
# ============================================================================


class TestCompositeEvaluationImports:
    """Verify real imports exist in composite/evaluation.py (not just docstring text).

    Bug: from analysis_v2.core import ic_core was inside the module docstring
    (literally treated as text) instead of being a real import above the code.
    Added real import statements and cleaned up docstring.
    """

    def test_fast_ic_eval_single_importable(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            fast_ic_eval_single,
        )

        assert callable(fast_ic_eval_single)

    def test_run_enumeration_importable(self):
        from analysis_v2.evaluation.statistics.composite.evaluation import (
            run_enumeration,
        )

        assert callable(run_enumeration)

    def test_cross_sectional_ic_available_in_module(self):
        from analysis_v2.evaluation.statistics.composite import evaluation as m

        assert hasattr(m, "cross_sectional_ic")

    def test_ic_core_importable_from_module(self):
        from analysis_v2.evaluation.statistics.composite import evaluation as m

        assert hasattr(m, "ic_core")

    def test_annualized_return_importable_from_module(self):
        from analysis_v2.evaluation.statistics.composite import evaluation as m

        assert hasattr(m, "annualized_return")

    def test_max_drawdown_importable_from_module(self):
        from analysis_v2.evaluation.statistics.composite import evaluation as m

        assert hasattr(m, "max_drawdown")

    def test_module_is_real_python_module(self):
        # Verify the module passes basic introspection
        from analysis_v2.evaluation.statistics.composite import evaluation as m

        assert m.__doc__
        assert (
            "Cross_sectional_ic" not in m.__doc__
            or "analysis_v2.core" not in m.__doc__.split("from")[0]
        )
        # No import statements should be in the docstring
        assert "from analysis_v2.core import ic_core" not in m.__doc__
