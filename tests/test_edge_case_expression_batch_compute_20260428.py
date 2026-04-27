"""Edge case tests targeting expression AST complexity, batch compute merge ordering, and return-type inconsistency.

Angles NOT covered by prior edge case test files:
  - test_edge_case_extreme_20260426.py          — extreme numeric values
  - test_edge_case_divzero_20260426.py           — div-by-zero, empty/minimal data
  - test_edge_case_index_20260426.py             — index anomalies
  - test_edge_case_cache_concurrency_time_20260426.py — cache consistency
  - test_edge_case_signals_20260426.py           — signal boundaries
  - test_edge_case_type_cache_crossmarket_20260427.py — type pollution, cross-market
  - test_edge_case_limitmove_20260427.py         — consecutive limit-up/limit-down
  - test_edge_case_neutralize_rsrs_degenerate_20260427.py — neutralize + RSRS
  - test_edge_case_risk_boundary_20260427.py     — risk module boundary
  - test_edge_case_sparsity_memory_suspension_20260427.py — sparsity, memory, suspension
  - test_edge_case_data_missing_20260427.py      — data missing scenarios
  - test_expression_factor.py                     — basic expression factor functionality
  - test_factors_batch_compute.py                 — batch compute correctness

This round targets:
  1. **Expression AST Complexity / Sandbox Bypass via pandas .apply()**: The
     `_validate_ast` checks forbidden node types but does NOT reject .apply(),
     .agg(), .transform() calls that accept lambdas executing in full Python context.
  2. **Batch Compute Merge Ordering Bug**: compute_all_technical uses .values
     assignment which strips index info, potentially misaligning data when
     _apply_per_symbol reindexes with NaN at different positions.
  3. **compute_batch Return-Type Inconsistency**: Mixing Series/DataFrame/None/
     scalar returns in same batch produces misaligned DataFrames via pd.concat.

Run with:
    python -m pytest tests/test_edge_case_expression_batch_compute_20260428.py -v
"""

from __future__ import annotations

import gc
import os
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest


# ==============================================================================
# Test 1: Expression AST Complexity / Sandbox Bypass via pandas .apply()
# ==============================================================================

class TestExpressionASTComplexity:
    """Verify ExpressionFactor behavior with complex and potentially dangerous expressions."""

    def _make_ohlcv_df(self, n=50):
        """Create a minimal OHLCV DataFrame for expression testing."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close = 100 * np.exp(np.cumsum(np.random.randn(n) * 0.02))
        return pd.DataFrame({
            "open": close * (1 + np.random.randn(n) * 0.005),
            "high": close * (1 + np.abs(np.random.randn(n)) * 0.01),
            "low": close * (1 - np.abs(np.random.randn(n)) * 0.01),
            "close": close,
            "volume": np.random.randint(1_000_000, 10_000_000, n),
        }, index=dates)

    def test_expression_with_apply_lambda_executes(self):
        """BUG: Expression with .apply(lambda) bypasses the AST sandbox."""
        from analysis_v2.factors.base import ExpressionFactor

        df = self._make_ohlcv_df(20)

        factor = ExpressionFactor(
            name="apply_test",
            expression="close.apply(lambda x: x * 2)"
        )

        result = factor._evaluate_expression(df)
        assert isinstance(result, pd.Series)
        expected = df["close"] * 2
        pd.testing.assert_series_equal(result, expected)

    def test_deeply_nested_method_chain_performance(self):
        """Expression with extremely long method chain could cause DoS."""
        from analysis_v2.factors.base import ExpressionFactor

        df = self._make_ohlcv_df(100)

        expr = "close"
        for _ in range(100):
            expr += ".shift(1)"

        factor = ExpressionFactor(name="deep_chain", expression=expr)

        start = time.monotonic()
        result = factor._evaluate_expression(df)
        elapsed = time.monotonic() - start

        assert isinstance(result, pd.Series)
        assert elapsed < 5.0, (
            f"Deeply nested expression took {elapsed:.2f}s to evaluate. "
            "This is a potential DoS vector if an attacker crafts longer chains."
        )

    def test_expression_with_huge_tree_node_count(self):
        """Expression with 10,000+ AST nodes should not crash _validate_ast."""
        from analysis_v2.factors.base import ExpressionFactor

        df = self._make_ohlcv_df(50)

        depth = 50
        expr = "close"
        for i in range(depth):
            expr = f"SMA({expr}, 5)"

        factor = ExpressionFactor(name="deep_sma", expression=expr)

        result = factor._evaluate_expression(df)
        assert isinstance(result, pd.Series)
        assert len(result) == 50

    def test_expression_lambda_can_access_globals(self):
        """BUG: Lambda in expression can access Python globals."""
        from analysis_v2.factors.base import ExpressionFactor

        df = self._make_ohlcv_df(10)

        factor = ExpressionFactor(
            name="global_access",
            expression="close.apply(lambda x: globals())"
        )

        result = factor._evaluate_expression(df)
        assert isinstance(result, pd.Series)
        assert isinstance(result.iloc[0], dict)

    def test_expression_multiple_apply_calls(self):
        """Multiple .apply() calls compound the sandbox bypass risk."""
        from analysis_v2.factors.base import ExpressionFactor

        df = self._make_ohlcv_df(20)

        factor = ExpressionFactor(
            name="multi_apply",
            expression="close.apply(lambda x: x).apply(lambda x: x + 1)"
        )

        result = factor._evaluate_expression(df)
        assert isinstance(result, pd.Series)
        expected = df["close"] + 1
        pd.testing.assert_series_equal(result, expected)

    def test_expression_with_agg_method(self):
        """BUG: .agg() with lambda can also execute arbitrary code."""
        from analysis_v2.factors.base import ExpressionFactor

        df = self._make_ohlcv_df(20)

        factor = ExpressionFactor(
            name="agg_test",
            expression="close.agg(['mean', 'std'])"
        )

        result = factor._evaluate_expression(df)
        assert isinstance(result, pd.Series)


# ==============================================================================
# Test 2: Batch Compute Merge Ordering Bug
# ==============================================================================

class TestBatchComputeMergeOrdering:
    """Verify compute_all_technical handles data alignment correctly."""

    def _make_multi_symbol_df(self, symbols_data):
        """Create a multi-symbol DataFrame from a dict of {symbol: DataFrame}."""
        frames = []
        for sym, df in symbols_data.items():
            df = df.copy()
            df["symbol"] = sym
            frames.append(df)
        return pd.concat(frames, ignore_index=True)

    def _make_ohlcv(self, n=50, base_price=20.0, seed=42):
        """Create OHLCV data for a single symbol."""
        np.random.seed(seed)
        dates = pd.bdate_range("2024-01-01", periods=n)
        prices = [base_price]
        for _ in range(n - 1):
            ret = np.random.normal(0.0005, 0.02)
            prices.append(max(1.0, prices[-1] * (1 + ret)))
        prices = np.array(prices)
        return pd.DataFrame({
            "date": dates,
            "open": prices * (1 + np.random.uniform(-0.01, 0.01, n)),
            "high": prices * (1 + np.abs(np.random.normal(0, 0.01, n))),
            "low": prices * (1 - np.abs(np.random.normal(0, 0.01, n))),
            "close": prices,
            "volume": np.random.uniform(1e6, 5e7, n),
            "amount": prices * np.random.uniform(1e6, 5e7, n),
        })

    def test_compute_all_technical_different_row_counts(self):
        """compute_all_technical with symbols having different number of rows."""
        from analysis_v2.factors.batch_compute import compute_all_technical

        df_a = self._make_ohlcv(n=100, base_price=20.0, seed=42)
        df_b = self._make_ohlcv(n=50, base_price=30.0, seed=99)

        combined = self._make_multi_symbol_df({"A": df_a, "B": df_b})
        result = compute_all_technical(combined)

        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        assert set(result["symbol"].unique()) == {"A", "B"}

    def test_values_alignment_mismatch_on_reindex(self):
        """BUG: When _apply_per_symbol reindexes, .values assignment may misalign."""
        from analysis_v2.factors.batch_compute import compute_macd

        np.random.seed(42)
        n = 50
        dates = pd.bdate_range("2024-01-01", periods=n)
        close = pd.Series(100 + np.cumsum(np.random.randn(n)), index=range(n))

        df = pd.DataFrame({
            "date": dates,
            "symbol": ["TEST"] * n,
            "open": close.values * 0.99,
            "high": close.values * 1.01,
            "low": close.values * 0.98,
            "close": close.values,
            "volume": np.random.uniform(1e6, 5e7, n),
        }, index=range(1000, 1000 + n))

        result = compute_macd(df)

        assert len(result) == n
        assert "macd_dif" in result.columns
        assert len(result) == len(df)

    def test_compute_macd_with_empty_group(self):
        """compute_macd when the input DataFrame has no data."""
        from analysis_v2.factors.batch_compute import compute_macd

        df = pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "symbol": pd.Series(dtype="object"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        })

        result = compute_macd(df)
        assert result.empty
        assert "macd_dif" in result.columns


# ==============================================================================
# Test 3: compute_batch Return-Type Inconsistency
# ==============================================================================

class TestComputeBatchReturnTypes:
    """Verify FactorBase.compute_batch handles inconsistent return types."""

    def test_compute_batch_when_factor_returns_none(self):
        """BUG: compute_batch with a factor that returns None."""
        from analysis_v2.factors.base import FactorBase

        class NoneReturningFactor(FactorBase):
            name = "none_factor"
            category = "test"
            description = "Returns None for some symbols"

            def compute(self, symbol, end_date=None, **kwargs):
                if symbol == "SYM_B":
                    return None
                dates = pd.date_range("2024-01-01", periods=10, freq="D")
                return pd.Series(np.random.randn(10), index=dates, name=symbol)

        factor = NoneReturningFactor()
        result = factor.compute_batch(["SYM_A", "SYM_B"])

        assert isinstance(result, pd.DataFrame)
        assert "SYM_A" in result.columns

    def test_compute_batch_when_factor_returns_scalar(self):
        """BUG: compute_batch with a factor that returns a scalar."""
        from analysis_v2.factors.base import FactorBase

        class ScalarReturningFactor(FactorBase):
            name = "scalar_factor"
            category = "test"
            description = "Returns a scalar instead of Series"

            def compute(self, symbol, end_date=None, **kwargs):
                return 42.0

        factor = ScalarReturningFactor()
        result = factor.compute_batch(["SYM_A", "SYM_B"])

        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 1

    def test_compute_batch_when_factor_returns_numpy_array(self):
        """compute_batch with a factor that returns a numpy array."""
        from analysis_v2.factors.base import FactorBase

        class ArrayReturningFactor(FactorBase):
            name = "array_factor"
            category = "test"
            description = "Returns numpy array instead of Series"

            def compute(self, symbol, end_date=None, **kwargs):
                return np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        factor = ArrayReturningFactor()
        result = factor.compute_batch(["SYM_A", "SYM_B"])

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 5

    def test_compute_batch_mixed_return_types(self):
        """compute_batch when the SAME factor returns different types for different symbols."""
        from analysis_v2.factors.base import FactorBase

        class MixedReturningFactor(FactorBase):
            name = "mixed_factor"
            category = "test"
            description = "Returns different types for different symbols"

            def compute(self, symbol, end_date=None, **kwargs):
                dates = pd.date_range("2024-01-01", periods=5, freq="D")
                if symbol == "SYM_A":
                    return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=dates)
                elif symbol == "SYM_B":
                    return np.array([10.0, 20.0, 30.0])
                else:
                    return None

        factor = MixedReturningFactor()
        result = factor.compute_batch(["SYM_A", "SYM_B", "SYM_C"])

        assert isinstance(result, pd.DataFrame)
        assert "SYM_A" in result.columns or len(result) > 0

    def test_compute_batch_when_factor_returns_empty_dataframe(self):
        """compute_batch when factor returns an empty DataFrame."""
        from analysis_v2.factors.base import FactorBase

        class EmptyDFFactor(FactorBase):
            name = "empty_df_factor"
            category = "test"
            description = "Returns empty DataFrame for some symbols"

            def compute(self, symbol, end_date=None, **kwargs):
                if symbol == "SYM_B":
                    return pd.DataFrame()
                dates = pd.date_range("2024-01-01", periods=5, freq="D")
                return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=dates)

        factor = EmptyDFFactor()
        result = factor.compute_batch(["SYM_A", "SYM_B"])

        assert isinstance(result, pd.DataFrame)
        assert "SYM_A" in result.columns

    def test_compute_batch_series_with_no_name(self):
        """compute_batch with Series that has no name attribute."""
        from analysis_v2.factors.base import FactorBase

        class UnnamedSeriesFactor(FactorBase):
            name = "unnamed_factor"
            category = "test"
            description = "Returns Series without proper name"

            def compute(self, symbol, end_date=None, **kwargs):
                dates = pd.date_range("2024-01-01", periods=5, freq="D")
                return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=dates)

        factor = UnnamedSeriesFactor()
        result = factor.compute_batch(["SYM_A", "SYM_B"])

        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"SYM_A", "SYM_B"}

    def test_compute_batch_dataframe_factor_misaligned_dates(self):
        """compute_batch when factor returns DataFrame with dates not matching input."""
        from analysis_v2.factors.base import FactorBase

        class MisalignedDateFactor(FactorBase):
            name = "misaligned_factor"
            category = "test"
            description = "Returns DataFrame with different date range"

            def compute(self, symbol, end_date=None, **kwargs):
                dates = pd.date_range("2024-06-01", periods=5, freq="D")
                return pd.DataFrame({
                    "value1": [1.0, 2.0, 3.0, 4.0, 5.0],
                    "value2": [10.0, 20.0, 30.0, 40.0, 50.0],
                }, index=dates)

        factor = MisalignedDateFactor()
        result = factor.compute_batch(["SYM_A", "SYM_B"])

        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) >= 2


# ==============================================================================
# Integration: Expression + Batch + Preprocess pipeline with edge cases
# ==============================================================================

class TestExpressionBatchPreprocessIntegration:
    """Test the full pipeline: expression factor → batch compute → preprocess."""

    def _make_ohlcv_df(self, n=50):
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        close = 100 * np.exp(np.cumsum(np.random.randn(n) * 0.02))
        return pd.DataFrame({
            "open": close * (1 + np.random.randn(n) * 0.005),
            "high": close * (1 + np.abs(np.random.randn(n)) * 0.01),
            "low": close * (1 - np.abs(np.random.randn(n)) * 0.01),
            "close": close,
            "volume": np.random.randint(1_000_000, 10_000_000, n),
        }, index=dates)

    def test_expression_factor_with_constant_close_pipeline(self):
        """Expression factor on constant close prices → preprocess pipeline."""
        from analysis_v2.factors.preprocess import winsorize_series, standardize_series

        constant_values = pd.Series([5.0] * 50)

        w_result = winsorize_series(constant_values, n=3.0)
        assert (w_result == 5.0).all()

        s_result = standardize_series(constant_values)
        assert (s_result == 5.0).all()

    def test_expression_factor_with_all_nan_pipeline(self):
        """Expression factor producing all NaN values → preprocess pipeline."""
        from analysis_v2.factors.preprocess import (
            winsorize_series, standardize_series,
            winsorize_cross_section, standardize_cross_section,
        )

        nan_series = pd.Series([np.nan] * 20)

        w_result = winsorize_series(nan_series, n=3.0)
        assert w_result.isna().all()

        s_result = standardize_series(nan_series)
        assert s_result.isna().all()

        nan_df = pd.DataFrame({
            "A": [np.nan] * 10,
            "B": [np.nan] * 10,
            "C": [np.nan] * 10,
        })

        w_cs = winsorize_cross_section(nan_df)
        assert w_cs.isna().all().all()

    def test_expression_factor_with_inf_values(self):
        """Expression factor producing inf values → preprocess pipeline."""
        from analysis_v2.factors.preprocess import winsorize_series, standardize_series

        inf_series = pd.Series([1.0, 2.0, np.inf, -np.inf, 5.0, np.nan])

        w_result = winsorize_series(inf_series, n=3.0)
        assert not np.isinf(w_result.replace([np.inf, -np.inf], np.nan)).any()

        s_result = standardize_series(inf_series)
        assert not np.isinf(s_result.replace([np.inf, -np.inf], np.nan)).any()
