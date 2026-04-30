"""Edge case tests targeting ExpressionFactor pathological expression evaluation.

Angle: 表达式因子病理输入 — 除零、缺失列引用、全NaN/inf结果

  ExpressionFactor (_evaluate_expression) parses and evaluates user-defined
  string expressions against OHLCV DataFrames. Previous tests covered:
  - test_expression_factor.py — basic functionality (known passing path)
  - test_edge_case_expression_batch_compute_20260428.py — batch compute with expressions

  This round targets untested edge cases in ExpressionFactor:
  1. Division by zero in expressions (e.g., "close / volume" when volume=0)
  2. Missing column references (e.g., expression references 'adj_close' but column is 'close')
  3. Expressions producing all-NaN or all-inf outputs

  The goal is to find bugs, not prove correctness.

Run with:
    python -m pytest tests/test_edge_case_expression_factor_20260430.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sys
import os

# Seed for reproducibility
np.random.seed(42)

# Add project to path
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.factors.base import ExpressionFactor, FactorRegistry


# ==============================================================================
# Helper: create OHLCV DataFrame for testing
# ==============================================================================

def _make_ohlcv(
    n: int = 50,
    seed: int = 42,
    base_price: float = 100.0,
    price_vol: float = 0.02,
    volume_base: float = 1_000_000.0,
    start_date: str = "2024-01-01",
    force_constant: bool = False,
    zero_volume: bool = False,
) -> pd.DataFrame:
    """Create OHLCV DataFrame with various pathological modes."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(start=start_date, periods=n)

    if force_constant:
        close = pd.Series([base_price] * n, index=dates)
        high = pd.Series([base_price] * n, index=dates)
        low = pd.Series([base_price] * n, index=dates)
        open_price = pd.Series([base_price] * n, index=dates)
    else:
        returns = rng.normal(0, price_vol, n)
        close = pd.Series(base_price * np.cumprod(1 + returns), index=dates)
        high = close * (1 + rng.uniform(0, price_vol * 2, n))
        low = close * (1 - rng.uniform(0, price_vol * 2, n))
        open_price = close.shift(1).fillna(close.iloc[0])

    if zero_volume:
        volume = pd.Series([0.0] * n, index=dates)
    else:
        volume = pd.Series(
            rng.uniform(volume_base * 0.5, volume_base * 2, n),
            index=dates
        )

    return pd.DataFrame({
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
    }, index=dates)


# ==============================================================================
# Test 1: Division by zero in expressions
#
#  ExpressionFactor uses ast.parse + eval to execute expressions.
#  If the expression contains "close / volume" and volume is all 0,
#  the result is inf (or NaN if both are 0).
#
#  The code calls result.replace([np.inf, -np.inf], np.nan) at the end,
#  which converts inf to nan. But intermediate division by zero during
#  evaluation may still produce warnings or behave unexpectedly.
#
#  Real scenario: stocks with zero volume (suspended, newly listed with no trades)
# ==============================================================================

class TestExpressionDivisionByZero:
    """Verify ExpressionFactor behavior when expression divides by zero."""

    def test_close_divided_by_zero_volume(self):
        """BUG: Expression 'close / volume' with all-zero volume produces inf/nan.

        The expression evaluator converts inf to nan at the end, but the
        intermediate calculation may emit RuntimeWarning or produce unexpected
        intermediate values.
        """
        df = _make_ohlcv(n=50, zero_volume=True)

        # Create expression factor
        factor = ExpressionFactor(
            name="test_division",
            expression="close / volume",
            description="Test division by zero",
        )

        # Evaluate against zero-volume data
        result = factor._evaluate_expression(df)

        # Result should be all NaN (inf converted to nan)
        assert isinstance(result, (pd.Series, pd.DataFrame))
        # Check that inf has been converted to nan
        finite_mask = np.isfinite(result.values) if hasattr(result, 'values') else np.isfinite(result)
        assert not np.any(np.isinf(result.values)) or result.isna().all(), (
            "BUG: Expression close/volume with zero volume should convert inf to nan"
        )

    def test_division_by_constant_zero(self):
        """BUG: Expression 'close / 0' should produce inf, then nan after cleaning."""
        df = _make_ohlcv(n=30)

        factor = ExpressionFactor(
            name="test_zero_div",
            expression="close / 0",
            description="Division by zero constant",
        )

        result = factor._evaluate_expression(df)

        # All values should be inf, then converted to nan
        assert isinstance(result, (pd.Series, pd.DataFrame))
        # The final result should have no inf values (cleaned to nan)
        if isinstance(result, pd.Series):
            assert not np.any(np.isinf(result))
        else:
            for col in result.columns:
                assert not np.any(np.isinf(result[col]))

    def test_volume_ratio_with_zero_in_denominator(self):
        """BUG: Expression 'volume / volume' when all volume is 0 produces 0/0=nan."""
        df = _make_ohlcv(n=30, zero_volume=True)

        factor = ExpressionFactor(
            name="vol_ratio",
            expression="volume / volume",
            description="Volume ratio with zero volume",
        )

        result = factor._evaluate_expression(df)

        # 0/0 = nan, all should be nan
        assert isinstance(result, (pd.Series, pd.DataFrame))
        # Either all nan (safe) or the result is handled somehow
        result_values = result.values.flatten() if hasattr(result, 'values') else result
        assert not np.any(np.isinf(result_values)), "inf should be cleaned to nan"

    def test_nested_division_by_zero(self):
        """BUG: Nested expression '(close / volume) * volume' with zero volume.

        Even if the division produces inf, multiplying by 0 should produce nan.
        But inf * 0 = nan in IEEE arithmetic.
        """
        df = _make_ohlcv(n=30, zero_volume=True)

        factor = ExpressionFactor(
            name="nested_div",
            expression="(close / volume) * volume",
            description="Nested division by zero",
        )

        result = factor._evaluate_expression(df)
        assert isinstance(result, (pd.Series, pd.DataFrame))
        # inf * 0 = nan, so final result should be all nan
        assert result.isna().all(), (
            "Nested expression with zero volume should produce all nan"
        )


# ==============================================================================
# Test 2: Missing column references in expressions
#
#  ExpressionFactor._build_context() creates local variables from DataFrame columns.
#  If the expression references a column that doesn't exist, NameError is raised.
#
#  Real scenario: user writes expression for 'adj_close' but data source returns 'close'
# ==============================================================================

class TestExpressionMissingColumns:
    """Verify ExpressionFactor behavior when expression references missing columns."""

    def test_expression_references_nonexistent_column(self):
        """BUG: Expression referencing missing column raises NameError.

        The expression 'adj_close / close' references 'adj_close' which
        doesn't exist in standard OHLCV data. This should raise a clear
        ValueError, not a cryptic NameError from the eval.
        """
        df = _make_ohlcv(n=30)

        # Verify 'adj_close' is not in the DataFrame
        assert 'adj_close' not in df.columns, "Test assumption: adj_close not in df"

        factor = ExpressionFactor(
            name="adj_test",
            expression="adj_close / close",
            description="Test missing column reference",
        )

        # Should raise ValueError with clear message, not NameError
        with pytest.raises((ValueError, NameError), match="adj_close|不存在|not found"):
            factor._evaluate_expression(df)

    def test_expression_with_typo_in_column_name(self):
        """BUG: Expression with typo in column name (e.g., 'clos' instead of 'close')."""
        df = _make_ohlcv(n=30)

        factor = ExpressionFactor(
            name="typo_test",
            expression="clos / open",  # 'clos' is a typo
            description="Test typo in column name",
        )

        with pytest.raises((ValueError, NameError)):
            factor._evaluate_expression(df)

    def test_expression_case_sensitive_column_reference(self):
        """BUG: DataFrames use lowercase columns but expression uses uppercase."""
        df = _make_ohlcv(n=30)

        # DataFrame has lowercase columns
        assert all(c.lower() == c for c in df.columns)

        factor = ExpressionFactor(
            name="case_test",
            expression="CLOSE / OPEN",  # uppercase
            description="Test case mismatch in column name",
        )

        # Should raise NameError since CLOSE is not defined
        with pytest.raises((ValueError, NameError)):
            factor._evaluate_expression(df)

    def test_expression_with_partial_column_name(self):
        """BUG: Expression references 'close' but DataFrame has 'price_close'."""
        df = _make_ohlcv(n=30)
        # Rename close to something else
        df_renamed = df.rename(columns={'close': 'price_close'})

        factor = ExpressionFactor(
            name="partial_test",
            expression="close / open",
            description="Test partial column name match",
        )

        with pytest.raises((ValueError, NameError)):
            factor._evaluate_expression(df_renamed)


# ==============================================================================
# Test 3: Expressions producing all-NaN or all-inf outputs
#
#  Some expressions naturally produce all-NaN or all-inf values:
#  - "close / close - 1" when all close are identical (0/0 = nan)
#  - "log(close)" when close <= 0 (log of non-positive is nan)
#  - Expressions involving NaN columns
#
#  The code replaces inf/-inf with nan, but NaN values remain.
# ==============================================================================

class TestExpressionAllNaNOutputs:
    """Verify ExpressionFactor behavior when expression produces all-NaN/inf values."""

    def test_expression_close_minus_close_identical_prices(self):
        """BUG: Expression 'close - close' with identical prices produces 0 - 0 = 0, not nan.

        Wait, this should produce 0. But 'close / close - 1' with identical
        prices produces 1 - 1 = 0, which is correct.

        Let's test 'close / close' which should be 1.0 for all non-zero close.
        """
        df = _make_ohlcv(n=30, force_constant=True)

        factor = ExpressionFactor(
            name="close_ratio",
            expression="close / close",
            description="Close divided by itself",
        )

        result = factor._evaluate_expression(df)

        # close / close = 1.0 (except for 0/0 which is nan)
        # With constant non-zero prices, should be all 1.0
        assert isinstance(result, (pd.Series, pd.DataFrame))
        valid = result.dropna()
        assert len(valid) > 0, "Should have some valid values"

    def test_expression_log_of_positive_constant(self):
        """log of constant positive prices should be constant, not nan."""
        df = _make_ohlcv(n=30, base_price=100.0, force_constant=True)

        factor = ExpressionFactor(
            name="log_test",
            expression="np.log(close)",
            description="Log of constant close",
        )

        result = factor._evaluate_expression(df)

        assert isinstance(result, (pd.Series, pd.DataFrame))
        # log(100) ≈ 4.605, should be same for all rows
        valid = result.dropna()
        assert len(valid) > 0, "Should have valid log values"
        if len(valid) > 1:
            assert np.allclose(valid, valid.iloc[0]), (
                "log of constant close should be constant"
            )

    def test_expression_with_nan_propagation(self):
        """BUG: Expression that propagates NaN from input data.

        If close has NaN values, 'close * 2' should propagate NaN.
        """
        df = _make_ohlcv(n=30)
        df.loc[df.index[5:10], 'close'] = np.nan  # Inject NaN

        factor = ExpressionFactor(
            name="nan_prop",
            expression="close * 2",
            description="NaN propagation test",
        )

        result = factor._evaluate_expression(df)

        assert isinstance(result, (pd.Series, pd.DataFrame))
        # NaN * 2 = NaN, so positions 5:10 should be NaN
        nan_positions = result.iloc[5:10] if isinstance(result, pd.Series) else result.iloc[5:10, 0]
        assert nan_positions.isna().all(), "NaN should propagate through multiplication"

    def test_expression_pct_change_all_constant_produces_zero(self):
        """pct_change on constant series should produce 0, not NaN or inf."""
        df = _make_ohlcv(n=30, force_constant=True)

        factor = ExpressionFactor(
            name="pct_change_test",
            expression="close.pct_change()",
            description="pct_change on constant prices",
        )

        result = factor._evaluate_expression(df)

        assert isinstance(result, (pd.Series, pd.DataFrame))
        # pct_change on constant = (same - same) / same = 0/anything = 0
        valid = result.dropna()
        assert len(valid) > 0
        # First element is always NaN (no previous value), rest should be 0
        assert (valid.iloc[1:] == 0.0).all(), (
            "pct_change on constant prices should be 0 for all non-first elements"
        )

    def test_expression_with_all_identical_returns_std_zero(self):
        """BUG: Expression 'close.pct_change().std()' with constant prices = 0."""
        df = _make_ohlcv(n=30, force_constant=True)

        factor = ExpressionFactor(
            name="std_test",
            expression="close.pct_change().std()",
            description="std of constant returns",
        )

        result = factor._evaluate_expression(df)

        assert isinstance(result, (pd.Series, pd.DataFrame))
        # std of constant = 0
        valid = result.dropna()
        assert len(valid) > 0
        assert valid.iloc[0] == 0.0, "std of constant returns should be exactly 0"


# ==============================================================================
# Test 4: Expression with pathological DataFrame shapes
# ==============================================================================

class TestExpressionPathologicalShapes:
    """Verify ExpressionFactor behavior with pathological DataFrame shapes."""

    def test_single_row_dataframe(self):
        """BUG: Expression evaluation on single-row DataFrame."""
        df = _make_ohlcv(n=1)

        factor = ExpressionFactor(
            name="single_row",
            expression="close / open",
            description="Single row expression",
        )

        result = factor._evaluate_expression(df)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_empty_dataframe(self):
        """Expression evaluation on empty DataFrame should return empty."""
        df = pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])

        factor = ExpressionFactor(
            name="empty_test",
            expression="close / open",
            description="Empty DataFrame test",
        )

        result = factor._evaluate_expression(df)
        assert isinstance(result, (pd.Series, pd.DataFrame))
        assert len(result) == 0 or result.empty

    def test_single_column_dataframe(self):
        """BUG: Expression 'close / volume' on DataFrame without volume column."""
        df = _make_ohlcv(n=30)
        df = df[['close']]  # Only close column

        factor = ExpressionFactor(
            name="single_col",
            expression="close / volume",
            description="Expression requiring missing column",
        )

        with pytest.raises((ValueError, NameError)):
            factor._evaluate_expression(df)


# ==============================================================================
# Test 5: Expression syntax error handling
# ==============================================================================

class TestExpressionSyntaxErrors:
    """Verify ExpressionFactor handles syntax errors gracefully."""

    def test_unmatched_parentheses(self):
        """BUG: Expression with unmatched parentheses."""
        df = _make_ohlcv(n=30)

        factor = ExpressionFactor(
            name="syntax_error",
            expression="close / (open",  # Unmatched parenthesis
            description="Syntax error test",
        )

        with pytest.raises(ValueError, match="语法|syntax"):
            factor._evaluate_expression(df)

    def test_invalid_operator_sequence(self):
        """BUG: Expression with invalid operator sequence."""
        df = _make_ohlcv(n=30)

        factor = ExpressionFactor(
            name="invalid_op",
            expression="close + + open",  # Double plus
            description="Invalid operator sequence",
        )

        with pytest.raises(ValueError, match="语法|syntax"):
            factor._evaluate_expression(df)

    def test_empty_expression(self):
        """BUG: Empty expression string."""
        df = _make_ohlcv(n=30)

        factor = ExpressionFactor(
            name="empty_expr",
            expression="",
            description="Empty expression",
        )

        with pytest.raises((ValueError, SyntaxError)):
            factor._evaluate_expression(df)


# ==============================================================================
# Test 6: Expression with overflow/underflow
# ==============================================================================

class TestExpressionNumericOverflow:
    """Verify ExpressionFactor handles numeric overflow/underflow."""

    def test_expression_with_very_small_close_values(self):
        """BUG: Close prices at 1e-300 (underflow to 0)."""
        df = _make_ohlcv(n=30, base_price=1e-300, force_constant=True)

        factor = ExpressionFactor(
            name="tiny_price",
            expression="np.log(close)",
            description="Log of very small prices",
        )

        result = factor._evaluate_expression(df)

        # log(1e-300) = -690.775, but with underflow it might be -inf
        assert isinstance(result, (pd.Series, pd.DataFrame))
        # Should handle gracefully, producing finite or nan values

    def test_expression_with_very_large_close_values(self):
        """BUG: Close prices at 1e300 (overflow to inf)."""
        df = _make_ohlcv(n=30, base_price=1e300, force_constant=True)

        factor = ExpressionFactor(
            name="huge_price",
            expression="close * close",
            description="Square of very large prices",
        )

        result = factor._evaluate_expression(df)

        # 1e300 * 1e300 = 1e600 which overflows to inf
        assert isinstance(result, (pd.Series, pd.DataFrame))
        # The result should have inf converted to nan
        assert not np.any(np.isinf(result.values)), (
            "Overflow should be converted to nan"
        )


# ==============================================================================
# Summary test
# ==============================================================================

def test_run_summary():
    """Always pass - summary of what this test file covers."""
    assert True, "Edge case tests for ExpressionFactor pathology"
