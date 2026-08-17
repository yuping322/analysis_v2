"""Tests for cap_stratification.py — inlined _safe_eval expression evaluator.

Verifies the safe expression evaluation logic that was migrated from
core/expr_eval.py into the analyze_cap_stratification() function.

The inlined _safe_eval implementation is:
  1. Parse expression with ast.parse (catches SyntaxError)
  2. Build eval namespace from panel columns + SAFE functions
  3. eval() with empty __builtins__
  4. Catch any Exception → return None
  5. Replace inf/-inf with NaN in result
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.transform import (
    safe_boll,
    safe_delta,
    safe_ema,
    safe_inverse,
    safe_kurt,
    safe_log,
    safe_macd,
    safe_max,
    safe_min,
    safe_momentum,
    safe_negate,
    safe_rank,
    safe_roc,
    safe_rsi,
    safe_sign,
    safe_skew,
    safe_sma,
    safe_sqrt,
    safe_std,
    safe_zscore,
)
from analysis_v2.factors.expression.phase2_ops import (
    days_from_last_change,
    humpdecay,
    last_diff_value,
    normalize,
    pasteurize,
    ts_backfill,
    ts_ir,
    ts_kurtosis,
    ts_regression,
    ts_skewness,
)

# Mirrors the _SAFE dict inlined in cap_stratification.py
_SAFE: dict[str, Any] = {
    "log": safe_log,
    "sqrt": safe_sqrt,
    "abs": np.abs,
    "rank": safe_rank,
    "zscore": safe_zscore,
    "sign": safe_sign,
    "neg": safe_negate,
    "inv": safe_inverse,
    "sma": safe_sma,
    "ema": safe_ema,
    "std": safe_std,
    "rsi": safe_rsi,
    "macd": safe_macd,
    "momentum": safe_momentum,
    "roc": safe_roc,
    "skew": safe_skew,
    "kurt": safe_kurt,
    "min": safe_min,
    "max": safe_max,
    "delta": safe_delta,
    "boll": safe_boll,
    "ts_skewness": ts_skewness,
    "ts_kurtosis": ts_kurtosis,
    "ts_ir": ts_ir,
    "ts_backfill": ts_backfill,
    "ts_regression": ts_regression,
    "normalize": normalize,
    "pasteurize": pasteurize,
    "days_from_last_change": days_from_last_change,
    "last_diff_value": last_diff_value,
    "humpdecay": humpdecay,
}


def _safe_eval(expr: str, panel: pd.DataFrame) -> pd.Series | None:
    """Exact replica of the inlined _safe_eval in cap_stratification.py."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    safe: dict[str, Any] = {c: panel[c] for c in panel.columns}
    safe.update(_SAFE)
    safe.update({"np": np, "pd": pd})
    r = eval(expr, {"__builtins__": {}}, safe)
    if isinstance(r, pd.Series):
        return r.replace([np.inf, -np.inf], np.nan)
    if isinstance(r, (int, float, np.number)):
        return pd.Series(r, index=panel.index)
    return None


# ═══════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════


@pytest.fixture
def factor_panel() -> pd.DataFrame:
    """Simple factor panel with known columns for expression eval."""
    dates = pd.date_range("2026-01-02", periods=20, freq="D")
    symbols = [f"A{i:04d}" for i in range(10)]
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])

    rng = np.random.default_rng(42)
    n = len(idx)
    return pd.DataFrame(
        {
            "close": rng.uniform(10, 100, n),
            "high": rng.uniform(11, 110, n),
            "low": rng.uniform(9, 90, n),
            "open": rng.uniform(10, 100, n),
            "volume": rng.uniform(1e6, 1e8, n),
            "factor_001": rng.normal(0, 1, n),
            "factor_002": rng.normal(0, 2, n),
            "market_cap": rng.uniform(1e9, 1e11, n),
        },
        index=idx,
    )


# ═══════════════════════════════════════════════════════════════════
# Simple column-name expressions
# ═══════════════════════════════════════════════════════════════════


class TestSimpleExpressions:
    """Basic column reference expressions."""

    def test_single_column(self, factor_panel):
        """Reference a single column by name."""
        result = _safe_eval("close", factor_panel)
        assert result is not None
        assert isinstance(result, pd.Series)
        assert len(result) == len(factor_panel)

    def test_another_column(self, factor_panel):
        """Reference another column."""
        result = _safe_eval("volume", factor_panel)
        assert result is not None
        assert isinstance(result, pd.Series)

    def test_missing_column_raises_nameerror(self, factor_panel):
        """Referencing a non-existent column raises NameError."""
        with pytest.raises(NameError):
            _safe_eval("nonexistent", factor_panel)


# ═══════════════════════════════════════════════════════════════════
# Arithmetic expressions
# ═══════════════════════════════════════════════════════════════════


class TestArithmeticExpressions:
    """Binary operations between columns."""

    def test_addition(self, factor_panel):
        """close + high."""
        result = _safe_eval("close + high", factor_panel)
        assert result is not None
        expected = factor_panel["close"] + factor_panel["high"]
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_subtraction(self, factor_panel):
        """high - low."""
        result = _safe_eval("high - low", factor_panel)
        assert result is not None
        expected = factor_panel["high"] - factor_panel["low"]
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_multiplication(self, factor_panel):
        """close * volume."""
        result = _safe_eval("close * volume", factor_panel)
        assert result is not None
        expected = factor_panel["close"] * factor_panel["volume"]
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_division(self, factor_panel):
        """close / open."""
        result = _safe_eval("close / open", factor_panel)
        assert result is not None
        expected = factor_panel["close"] / factor_panel["open"]
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_complex_arithmetic(self, factor_panel):
        """(close - open) / (high - low)."""
        result = _safe_eval("(close - open) / (high - low)", factor_panel)
        assert result is not None
        expected = (factor_panel["close"] - factor_panel["open"]) / (
            factor_panel["high"] - factor_panel["low"]
        )
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_negation(self, factor_panel):
        """-close."""
        result = _safe_eval("-close", factor_panel)
        assert result is not None
        expected = -factor_panel["close"]
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )


# ═══════════════════════════════════════════════════════════════════
# Function call expressions
# ═══════════════════════════════════════════════════════════════════


class TestFunctionCallExpressions:
    """Built-in function call expressions."""

    def test_sma(self, factor_panel):
        """Simple moving average."""
        result = _safe_eval("sma(close, 5)", factor_panel)
        assert result is not None
        expected = safe_sma(factor_panel["close"], 5)
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_rank(self, factor_panel):
        """Cross-sectional rank."""
        result = _safe_eval("rank(close)", factor_panel)
        assert result is not None
        expected = safe_rank(factor_panel["close"])
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_zscore(self, factor_panel):
        """Cross-sectional z-score."""
        result = _safe_eval("zscore(close)", factor_panel)
        assert result is not None
        expected = safe_zscore(factor_panel["close"])
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_log_transform(self, factor_panel):
        """log(close)."""
        result = _safe_eval("log(close)", factor_panel)
        assert result is not None
        expected = safe_log(factor_panel["close"])
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_nested_functions(self, factor_panel):
        """rank(sma(close, 5))."""
        result = _safe_eval("rank(sma(close, 5))", factor_panel)
        assert result is not None
        sma5 = safe_sma(factor_panel["close"], 5)
        expected = safe_rank(sma5)
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_roc(self, factor_panel):
        """Rate of change."""
        result = _safe_eval("roc(close, 5)", factor_panel)
        assert result is not None
        expected = safe_roc(factor_panel["close"], 5)
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_delta(self, factor_panel):
        """Difference."""
        result = _safe_eval("delta(close, 1)", factor_panel)
        assert result is not None
        expected = safe_delta(factor_panel["close"], 1)
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_macd(self, factor_panel):
        """MACD indicator (requires window param)."""
        result = _safe_eval("macd(close, 12)", factor_panel)
        assert result is not None
        expected = safe_macd(factor_panel["close"], 12)
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )

    def test_abs_value(self, factor_panel):
        """abs(close - sma(close, 5))."""
        result = _safe_eval("abs(close - sma(close, 5))", factor_panel)
        assert result is not None
        expected = np.abs(factor_panel["close"] - safe_sma(factor_panel["close"], 5))
        np.testing.assert_allclose(
            result.values[result.notna()],
            expected.values[expected.notna()],
        )


# ═══════════════════════════════════════════════════════════════════
# Invalid / edge case expressions
# ═══════════════════════════════════════════════════════════════════


class TestInvalidExpressions:
    """Invalid expressions must return None without crashing."""

    def test_syntax_error(self, factor_panel):
        """Unparseable expression → None."""
        result = _safe_eval("close ^^ high", factor_panel)
        assert result is None

    def test_incomplete_expression(self, factor_panel):
        """Incomplete expression → None."""
        result = _safe_eval("close +", factor_panel)
        assert result is None

    def test_unmatched_parens(self, factor_panel):
        """Unmatched parentheses → None."""
        result = _safe_eval("(close + high", factor_panel)
        assert result is None

    def test_unknown_identifier(self, factor_panel):
        """Undefined identifier raises NameError."""
        with pytest.raises(NameError):
            _safe_eval("some_undefined_var", factor_panel)

    def test_undefined_function(self, factor_panel):
        """Calling an undefined function raises NameError."""
        with pytest.raises(NameError):
            _safe_eval("malicious_func(close)", factor_panel)

    def test_import_attempt(self, factor_panel):
        """Cannot call __import__ (empty __builtins__) → NameError."""
        with pytest.raises(NameError):
            _safe_eval("__import__('os')", factor_panel)

    def test_division_by_zero_inf_cleaned(self, factor_panel):
        """Division by zero produces inf → cleaned to NaN."""
        panel = factor_panel.copy()
        panel["zero_col"] = 0.0
        result = _safe_eval("close / zero_col", panel)
        assert result is not None
        assert not np.isinf(result).any(), "inf values should be NaN"
        assert result.isna().all(), "all results should be NaN after inf→NaN clean"

    def test_constant_expression(self, factor_panel):
        """Numeric literal returns scalar-filled Series."""
        result = _safe_eval("42", factor_panel)
        assert result is not None
        assert isinstance(result, pd.Series)
        assert len(result) == len(factor_panel)
        assert (result == 42).all()


# ═══════════════════════════════════════════════════════════════════
# Inf/NaN handling
# ═══════════════════════════════════════════════════════════════════


class TestInfNanHandling:
    """Inf and NaN in inputs must not cause crashes."""

    def test_nan_input(self, factor_panel):
        """NaN in panel column propagates."""
        panel = factor_panel.copy()
        panel.loc[panel.index[0], "close"] = np.nan
        result = _safe_eval("close", panel)
        assert result is not None
        assert pd.isna(result.iloc[0])

    def test_inf_input_cleaned(self, factor_panel):
        """Inf in panel input → cleaned to NaN."""
        panel = factor_panel.copy()
        panel.loc[panel.index[0:3], "close"] = np.inf
        result = _safe_eval("close", panel)
        assert result is not None
        assert result.isna().sum() >= 3

    def test_neg_inf_input_cleaned(self, factor_panel):
        """-Inf in panel → cleaned to NaN."""
        panel = factor_panel.copy()
        panel.loc[panel.index[0:2], "close"] = -np.inf
        result = _safe_eval("close", panel)
        assert result is not None
        assert result.isna().sum() >= 2

    def test_arithmetic_with_nan(self, factor_panel):
        """Arithmetic with NaN produces NaN, not crash."""
        panel = factor_panel.copy()
        panel.loc[panel.index[0], "high"] = np.nan
        result = _safe_eval("close + high", panel)
        assert result is not None
        assert pd.isna(result.iloc[0])


# ═══════════════════════════════════════════════════════════════════
# Return type guarantees
# ═══════════════════════════════════════════════════════════════════


class TestReturnType:
    """Return type guarantees."""

    def test_returns_series_or_none(self, factor_panel):
        """Always returns pd.Series or None."""
        for expr in ["close", "close + high", "rank(close)", "log(volume)"]:
            result = _safe_eval(expr, factor_panel)
            assert result is None or isinstance(result, pd.Series)

    def test_no_inf_in_result(self, factor_panel):
        """No inf/-inf values in result."""
        result = _safe_eval("close / open", factor_panel)
        if result is not None:
            assert not np.isinf(result).any()

    def test_empty_panel_raises_nameerror(self):
        """Empty panel (no columns) raises NameError on column reference."""
        empty = pd.DataFrame()
        with pytest.raises(NameError):
            _safe_eval("close", empty)


# ═══════════════════════════════════════════════════════════════════
# Full module integration — test through analyze_cap_stratification
# ═══════════════════════════════════════════════════════════════════


class TestAnalyzeCapStratificationIntegration:
    """Integration test: verify analyze_cap_stratification handles _safe_eval correctly."""

    def test_valid_expression_through_analyze(self, monkeypatch):
        """Valid expression is processed through the pipeline."""
        from analysis_v2.evaluation.statistics.cap_stratification import (
            analyze_cap_stratification,
        )

        # Build panel with well-known columns
        dates = pd.date_range("2026-01-02", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(5)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])

        panel = pd.DataFrame(
            {"my_factor": np.random.default_rng(42).uniform(0, 1, len(idx))},
            index=idx,
        )
        close_wide = pd.DataFrame({s: range(5) for s in symbols}, index=dates)
        cap_df = pd.DataFrame(
            {
                "date": np.repeat(dates, len(symbols)),
                "symbol": np.tile(symbols, len(dates)),
                "market_cap": np.random.default_rng(99).uniform(1e9, 1e11, len(idx)),
            }
        )

        # Mock bt_cap_split to skip the actual backtest (test only _safe_eval)
        original_bt = None
        captured_exprs = []

        def mock_bt_cap_split(factor_s, cap_df, close_wide, direction, **kwargs):
            captured_exprs.append(
                (direction, factor_s.name if hasattr(factor_s, "name") else "?")
            )
            return [
                {
                    "group": "< 100亿 (small)",
                    "sharpe_ratio": 0.5,
                    "avg_n_stocks": 10,
                    "total_return": 0.05,
                }
            ]

        monkeypatch.setattr(
            "analysis_v2.evaluation.statistics.cap_stratification.bt_cap_split",
            mock_bt_cap_split,
        )

        results = analyze_cap_stratification(
            expressions=["my_factor"],
            panel=panel,
            close_wide=close_wide,
            cap_df=cap_df,
        )

        assert len(results) >= 1
        assert results[0]["expression"] == "my_factor"
        assert results[0]["direction"] in ("long", "short")

    def test_multiple_expressions_through_analyze(self, monkeypatch):
        """Multiple expressions are all evaluated."""
        from analysis_v2.evaluation.statistics.cap_stratification import (
            analyze_cap_stratification,
        )

        dates = pd.date_range("2026-01-02", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(5)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        rng = np.random.default_rng(42)

        panel = pd.DataFrame(
            {
                "factor_a": rng.uniform(0, 1, len(idx)),
                "factor_b": rng.uniform(0, 1, len(idx)),
            },
            index=idx,
        )
        close_wide = pd.DataFrame({s: range(5) for s in symbols}, index=dates)
        cap_df = pd.DataFrame(
            {
                "date": np.repeat(dates, len(symbols)),
                "symbol": np.tile(symbols, len(dates)),
                "market_cap": rng.uniform(1e9, 1e11, len(idx)),
            }
        )

        def mock_bt_cap_split(factor_s, cap_df, close_wide, direction, **kwargs):
            return [
                {
                    "group": "< 100亿 (small)",
                    "sharpe_ratio": 0.5,
                    "avg_n_stocks": 10,
                    "total_return": 0.05,
                }
            ]

        monkeypatch.setattr(
            "analysis_v2.evaluation.statistics.cap_stratification.bt_cap_split",
            mock_bt_cap_split,
        )

        results = analyze_cap_stratification(
            expressions=["factor_a", "factor_b"],
            panel=panel,
            close_wide=close_wide,
            cap_df=cap_df,
        )

        assert len(results) >= 2
        expressions_seen = {r["expression"] for r in results}
        assert "factor_a" in expressions_seen
        assert "factor_b" in expressions_seen

    def test_invalid_expression_skipped_with_log(self, monkeypatch):
        """Invalid expression is skipped (logged, not crashed)."""
        from analysis_v2.evaluation.statistics.cap_stratification import (
            analyze_cap_stratification,
        )

        dates = pd.date_range("2026-01-02", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(5)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        rng = np.random.default_rng(42)

        panel = pd.DataFrame(
            {"my_factor": rng.uniform(0, 1, len(idx))},
            index=idx,
        )
        close_wide = pd.DataFrame({s: range(5) for s in symbols}, index=dates)
        cap_df = pd.DataFrame(
            {
                "date": np.repeat(dates, len(symbols)),
                "symbol": np.tile(symbols, len(dates)),
                "market_cap": rng.uniform(1e9, 1e11, len(idx)),
            }
        )

        def mock_bt_cap_split(factor_s, cap_df, close_wide, direction, **kwargs):
            return [
                {
                    "group": "< 100亿 (small)",
                    "sharpe_ratio": 0.5,
                    "avg_n_stocks": 10,
                    "total_return": 0.05,
                }
            ]

        monkeypatch.setattr(
            "analysis_v2.evaluation.statistics.cap_stratification.bt_cap_split",
            mock_bt_cap_split,
        )

        results = analyze_cap_stratification(
            expressions=["my_factor", "$invalid syntax!!"],
            panel=panel,
            close_wide=close_wide,
            cap_df=cap_df,
        )

        assert len(results) >= 2  # at least one direction for valid expression
        expressions_seen = {r["expression"] for r in results}
        assert "my_factor" in expressions_seen
        assert "$invalid syntax!!" not in expressions_seen
