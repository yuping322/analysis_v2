"""
Edge case tests - 刁钻角度 suite v2 (20260529_late)

Novel angles NOT covered by previous suites:
  - Previous: DuckDB schema, discontinuous dates, concurrent cache
  - THIS SUITE: 
    1. Expression parser edge cases (Unicode, malformed, deeply nested)
    2. Phase2 ops edge cases (zero window, all-NaN correlation, OLS regression)
    3. Panel phase2 edge cases (empty panel, single row, NaN propagation)

Run with: python -m pytest tests/test_edge_case_20260529_刁钻角度_v2.py -v
"""

import numpy as np
import pandas as pd
import pytest
import tempfile
import os


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 1: Expression Parser Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestExpressionParserEdgeCases:
    """Test expression parser with unusual/edge case inputs."""

    def test_parser_with_unicode_function_names(self):
        """Parser should reject non-ASCII identifiers in function names."""
        from analysis_v2.factors.expression.compiler import compile_formula
        from analysis_v2.factors.expression.parser import parse
        
        # Unicode in function name - should raise ValueError
        with pytest.raises(ValueError):
            tokens = [("FUNC", "求和")]  # Chinese "sum"
            parse(tokens)

    def test_parser_with_deeply_nested_parentheses(self):
        """Parser should handle deeply nested expressions."""
        from analysis_v2.factors.expression.parser import parse
        
        # Create deeply nested: ((((((a + b))))))
        expr = "(" * 20 + "close + open" + ")" * 20
        
        # Should parse without stack overflow
        tokens = [("LPAREN", "(")] * 20 + [("COLUMN", "CLOSE"), ("OP", "+"), ("COLUMN", "OPEN")] + [("RPAREN", ")")] * 20
        node = parse(tokens)
        assert node is not None

    def test_parser_with_empty_parentheses(self):
        """Parser should handle empty parentheses in function calls."""
        from analysis_v2.factors.expression.parser import parse
        
        # Empty function call: SUM()
        tokens = [("FUNC", "SUM"), ("LPAREN", "("), ("RPAREN", ")")]
        node = parse(tokens)
        
        # Should parse as function with 0 arguments
        assert node.node_type == "func"
        assert node.value == "SUM"
        assert len(node.children) == 0

    def test_parser_malformed_number_scientific_notation(self):
        """Parser should handle scientific notation numbers."""
        from analysis_v2.factors.expression.lexer import tokenize
        
        # Valid scientific notation: 1e10, 2.5e-3
        tokens = tokenize("CLOSE + 1e10 - 2.5e-3")
        
        # Tokenize should succeed
        assert len(tokens) > 0
        
        # Get number tokens
        num_tokens = [t for t in tokens if t[0] == "NUMBER"]
        assert len(num_tokens) >= 2

    def test_parser_invalid_token_sequence(self):
        """Parser should reject invalid token sequences."""
        from analysis_v2.factors.expression.parser import parse
        
        # Invalid: COLUMN COLUMN (two columns in a row without operator)
        tokens = [("COLUMN", "CLOSE"), ("COLUMN", "OPEN")]
        
        with pytest.raises(ValueError):
            parse(tokens)

    def test_parser_unclosed_string_in_formula(self):
        """Parser should handle edge case of unclosed string-like tokens."""
        from analysis_v2.factors.expression.lexer import tokenize
        
        # Tokens that look like strings but aren't properly terminated
        # The lexer shouldn't produce string tokens anyway, but let's test
        expr = "CLOSE + 123.456.789"  # Malformed number with two decimal points
        tokens = tokenize(expr)
        
        # Should not crash lexer
        assert tokens is not None


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 2: Phase2 Ops Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestPhase2OpsEdgeCases:
    """Test phase2 operations with extreme/edge case inputs."""

    def test_ts_regression_zero_window(self):
        """Regression with window=0 should be handled gracefully."""
        from analysis_v2.factors.expression.phase2_ops import ts_regression
        
        series_y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=pd.date_range("2024-01-01", periods=5))
        series_x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=pd.date_range("2024-01-01", periods=5))
        
        # window=0 should not cause division by zero or infinite loop
        result = ts_regression(series_y, series_x, window=0)
        
        # Should return all NaN for window <= 0
        assert result.isna().all()

    def test_ts_regression_all_identical_values(self):
        """Regression with all identical X values (zero variance)."""
        from analysis_v2.factors.expression.phase2_ops import ts_regression
        
        series_y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=pd.date_range("2024-01-01", periods=5))
        series_x = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0], index=pd.date_range("2024-01-01", periods=5))  # All same!
        
        result = ts_regression(series_y, series_x, window=5)
        
        # Should handle zero variance in X without crash
        assert len(result) == 5

    def test_ts_corr_all_nan_input(self):
        """Correlation when all values are NaN."""
        from analysis_v2.factors.expression.phase2_ops import ts_corr
        
        series_a = pd.Series([np.nan, np.nan, np.nan, np.nan], index=pd.date_range("2024-01-01", periods=4))
        series_b = pd.Series([np.nan, np.nan, np.nan, np.nan], index=pd.date_range("2024-01-01", periods=4))
        
        result = ts_corr(series_a, series_b, window=4)
        
        # Should return all NaN, not crash
        assert result.isna().all()

    def test_ts_corr_with_constant_window(self):
        """Correlation with window smaller than data length."""
        from analysis_v2.factors.expression.phase2_ops import ts_corr
        
        series_a = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=pd.date_range("2024-01-01", periods=6))
        series_b = pd.Series([1.1, 2.2, 3.3, 4.4, 5.5, 6.6], index=pd.date_range("2024-01-01", periods=6))
        
        result = ts_corr(series_a, series_b, window=3)
        
        # Should have some valid correlation values
        assert len(result) == 6
        # Last few values should be valid (correlation of identical linear series)
        assert result.iloc[-1] > 0.99

    def test_humpdecay_extreme_decay_factor(self):
        """Hump decay with extreme decay factors (0, 1, very large)."""
        from analysis_v2.factors.expression.phase2_ops import humpdecay
        
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=pd.date_range("2024-01-01", periods=5))
        
        # Decay factor = 0 should give last value only
        result_zero = humpdecay(series, decay_factor=0)
        assert result_zero.iloc[-1] == 5.0
        
        # Decay factor = 1 should be roughly equal weighted average
        result_one = humpdecay(series, decay_factor=1)
        assert not result_one.isna().all()

    def test_last_diff_value_all_same(self):
        """last_diff_value when all values are identical."""
        from analysis_v2.factors.expression.phase2_ops import last_diff_value
        
        series = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0], index=pd.date_range("2024-01-01", periods=5))
        
        result = last_diff_value(series, window=5)
        
        # All same values -> diff = 0
        assert result.iloc[-1] == 0.0

    def test_days_from_last_change_immediate_change(self):
        """days_from_last_change when change happens at first element."""
        from analysis_v2.factors.expression.phase2_ops import days_from_last_change
        
        series = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0], index=pd.date_range("2024-01-01", periods=5))
        # Change at index 0 (first element)
        series.iloc[0] = 999.0
        
        result = days_from_last_change(series)
        
        # Last element should count from first change
        assert result.iloc[-1] == 4

    def test_ts_argmax_empty_valid_window(self):
        """ts_argmax when valid values are sparse."""
        from analysis_v2.factors.expression.phase2_ops import ts_argmax
        
        series = pd.Series([np.nan, np.nan, 3.0, np.nan, np.nan], 
                          index=pd.date_range("2024-01-01", periods=5))
        
        result = ts_argmax(series, window=5)
        
        # Should return index of max valid value
        assert result.iloc[-1] >= 2  # Index 2 (0-based) should be in range

    def test_ts_zscore_single_element_window(self):
        """ts_zscore with window=1 (no variance)."""
        from analysis_v2.factors.expression.phase2_ops import ts_zscore
        
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=pd.date_range("2024-01-01", periods=5))
        
        result = ts_zscore(series, window=1)
        
        # Window=1 -> std=0 -> division by zero -> should be NaN
        assert result.isna().all()


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 3: Panel Phase2 Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestPanelPhase2EdgeCases:
    """Test panel operations with extreme/edge case inputs."""

    def test_panel_normalize_all_identical_values(self):
        """Normalize panel where all values are identical."""
        from analysis_v2.factors.expression.panel_phase2 import panel_normalize
        
        # Create panel where all values in a column are identical
        index = pd.MultiIndex.from_product([["2024-01-01", "2024-01-02", "2024-01-03"], 
                                           ["A", "B"]], names=["date", "symbol"])
        df = pd.DataFrame({"value": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0]}, index=index)
        
        result = panel_normalize(df, "value")
        
        # Should not crash on zero variance
        assert len(result) == 6

    def test_panel_bucket_single_element_group(self):
        """Bucket operation with groups containing single elements."""
        from analysis_v2.factors.expression.panel_phase2 import panel_bucket
        
        index = pd.MultiIndex.from_product([["2024-01-01", "2024-01-02"], 
                                           ["A", "B", "C"]], names=["date", "symbol"])
        df = pd.DataFrame({
            "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "group": ["X", "Y", "Z", "X", "Y", "Z"]  # All unique groups
        }, index=index)
        
        result = panel_bucket(df, "value", "group", num_buckets=3)
        
        # Each group has 2 elements - should work
        assert len(result) == 6

    def test_panel_pasteurize_all_nan_column(self):
        """Pasteurize panel where the target column is all NaN."""
        from analysis_v2.factors.expression.panel_phase2 import panel_pasteurize
        
        index = pd.MultiIndex.from_product([["2024-01-01", "2024-01-02"], 
                                           ["A", "B"]], names=["date", "symbol"])
        df = pd.DataFrame({"value": [np.nan, np.nan, np.nan, np.nan]}, index=index)
        
        result = panel_pasteurize(df, "value", clip_ratio=3.0)
        
        # Should handle all-NaN without crash
        assert len(result) == 4
        assert result["value"].isna().all()

    def test_panel_group_rank_empty_groups(self):
        """Group rank with some empty group labels."""
        from analysis_v2.factors.expression.panel_phase2 import panel_group_rank
        
        index = pd.MultiIndex.from_product([["2024-01-01", "2024-01-02"], 
                                           ["A", "B"]], names=["date", "symbol"])
        df = pd.DataFrame({
            "value": [1.0, 2.0, 3.0, 4.0],
            "group": ["X", "", "X", ""]  # Empty string group
        }, index=index)
        
        result = panel_group_rank(df, "value", "group")
        
        # Should handle empty group without crash
        assert len(result) == 4

    def test_panel_ts_regression_single_date(self):
        """Time-series regression on panel with only one date."""
        from analysis_v2.factors.expression.panel_phase2 import panel_ts_regression
        
        index = pd.MultiIndex.from_product([["2024-01-01"], 
                                           ["A", "B", "C"]], names=["date", "symbol"])
        df = pd.DataFrame({
            "y": [1.0, 2.0, 3.0],
            "x": [1.1, 2.2, 3.3]
        }, index=index)
        
        result = panel_ts_regression(df, "y", "x", window=5)
        
        # Single date -> no time series -> should return NaN
        assert result["y"].isna().all()


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 4: Expression Evaluator Edge Cases  
# ═══════════════════════════════════════════════════════════════════════════════

class TestExpressionEvaluatorEdgeCases:
    """Test expression evaluator with edge case inputs."""

    def test_evaluate_with_datetime_index_not_sorted(self):
        """Expression evaluation with unsorted datetime index."""
        from analysis_v2.factors.expression.evaluator import evaluate_expression
        
        # Create DataFrame with unsorted index
        df = pd.DataFrame({
            "close": [10.0, 11.0, 9.0, 12.0],
            "open": [9.0, 10.0, 8.0, 11.0]
        }, index=pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-04", "2024-01-02"]))
        
        # MA function should work even with unsorted index
        result = evaluate_expression("MA(close, 3)", df)
        
        # Should compute without error
        assert len(result) == 4

    def test_evaluate_expression_with_infinity_input(self):
        """Evaluate expression where input contains infinity."""
        from analysis_v2.factors.expression.evaluator import evaluate_expression
        
        df = pd.DataFrame({
            "close": [1.0, np.inf, 3.0, -np.inf],
            "open": [1.0, 2.0, 3.0, 4.0]
        })
        
        # Should handle infinity without crashing
        result = evaluate_expression("close * 2", df)
        
        assert len(result) == 4
        assert result.iloc[1] == np.inf

    def test_evaluate_panel_multi_index_empty_dataframe(self):
        """Panel expression evaluation on empty dataframe."""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression
        
        index = pd.MultiIndex.from_product([[], []], names=["date", "symbol"])
        df = pd.DataFrame({"close": []}, index=index)
        
        # Should not crash on empty data
        result = evaluate_panel_expression("CLOSE", df, raw_columns=["close"])
        
        assert len(result) == 0

    def test_safe_eval_with_nested_dict_access(self):
        """Safe eval should block dict-like access patterns."""
        from analysis_v2.factors.expression.safe_eval import safe_eval
        
        # Attempt to access dict-like structure
        expr = "().__class__.__bases__[0].__subclasses__()"
        
        result = safe_eval(expr, {"x": 1})
        
        # Should be blocked (return error or None)
        assert result is None or "error" in str(result).lower() or result == ""

    def test_safe_eval_division_by_zero_expr(self):
        """Safe eval with explicit division by zero."""
        from analysis_v2.factors.expression.safe_eval import safe_eval
        
        # This should evaluate to inf or nan, not crash
        result = safe_eval("1 / 0", {"x": 1})
        
        # Should handle division by zero gracefully
        assert result is not None


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 5: Compiler Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestCompilerEdgeCases:
    """Test formula compiler with edge case inputs."""

    def test_compile_empty_expression(self):
        """Compile empty string - should fail gracefully."""
        from analysis_v2.factors.expression.compiler import compile_formula
        
        with pytest.raises(ValueError):
            compile_formula("")

    def test_compile_whitespace_only(self):
        """Compile whitespace-only expression."""
        from analysis_v2.factors.expression.compiler import compile_formula
        
        with pytest.raises(ValueError):
            compile_formula("   ")

    def test_compile_very_long_formula(self):
        """Compile extremely long formula (stress test)."""
        from analysis_v2.factors.expression.compiler import compile_formula
        
        # Create formula with many nested operations
        expr = "MA(CLOSE, 5) + " * 100 + "MA(CLOSE, 5)"
        expr = expr[:-3]  # Remove trailing " + "
        
        # Should not cause stack overflow
        node = compile_formula(expr)
        assert node is not None

    def test_validate_formula_with_unknown_columns_strict(self):
        """Validate formula with unknown columns in strict mode."""
        from analysis_v2.factors.expression.compiler import validate_formula
        
        is_valid, errors, warnings = validate_formula(
            "UNKNOWN_COL * 5",
            strict=True,
            known_columns={"CLOSE", "OPEN"}
        )
        
        assert not is_valid
        assert len(errors) > 0
        assert "UNKNOWN_COL" in errors[0]

    def test_compile_formula_with_negative_window(self):
        """Compile formula with negative window parameter."""
        from analysis_v2.factors.expression.compiler import compile_formula
        from analysis_v2.factors.expression.evaluator import evaluate_expression
        
        # Negative window - should parse but may produce NaN at runtime
        expr = compile_formula("MA(CLOSE, -5)")
        python_expr = expr.to_python()
        
        df = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0, 5.0]})
        
        # Should not crash during evaluation
        result = evaluate_expression(python_expr, df)
        
        # Negative window -> all NaN
        assert result.isna().all()


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 6: Functions Edge Cases  
# ═══════════════════════════════════════════════════════════════════════════════

class TestFunctionsEdgeCases:
    """Test individual functions with extreme edge cases."""

    def test_SMA_zero_window(self):
        """SMA with window=0."""
        from analysis_v2.factors.expression.functions import SMA
        
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        
        result = SMA(series, timeperiod=0)
        
        # Should handle window=0 (probably all NaN)
        assert result.isna().all() or result.iloc[-1] == 5.0

    def test_EMA_span_negative(self):
        """EMA with negative span."""
        from analysis_v2.factors.expression.functions import EMA
        
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        
        result = EMA(series, span=-5)
        
        # Negative span should not crash
        assert len(result) == 5

    def test_HHV_negative_period(self):
        """HHV with negative period."""
        from analysis_v2.factors.expression.functions import HHV
        
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        
        result = HHV(series, timeperiod=-10)
        
        # Should handle gracefully
        assert len(result) == 5

    def test_IF_both_branches_identical(self):
        """IF with identical true/false values."""
        from analysis_v2.factors.expression.functions import IF
        
        condition = pd.Series([True, False, True, False])
        true_val = pd.Series([1.0, 1.0, 1.0, 1.0])
        false_val = pd.Series([2.0, 2.0, 2.0, 2.0])
        
        result = IF(condition, true_val, false_val)
        
        # Both branches same -> result is constant
        assert (result == 1.0).all()

    def test_CROSS_exactly_zero(self):
        """CROSS detection when values are exactly equal."""
        from analysis_v2.factors.expression.functions import CROSS
        
        series_a = pd.Series([1.0, 1.0, 2.0])
        series_b = pd.Series([1.0, 1.0, 1.0])
        
        result = CROSS(series_a, series_b)
        
        # Values exactly equal -> no cross
        assert result.sum() == 0

    def test_CROSS_consecutive_trues(self):
        """CROSS when multiple crosses happen consecutively."""
        from analysis_v2.factors.expression.functions import CROSS
        
        # A crosses B multiple times in short sequence
        series_a = pd.Series([1.0, 3.0, 2.0, 4.0, 3.0])
        series_b = pd.Series([2.0, 2.0, 3.0, 3.0, 3.0])
        
        result = CROSS(series_a, series_b)
        
        # Should detect multiple crosses
        assert result.sum() >= 2

    def test_DIFF_single_element(self):
        """DIFF on single-element series."""
        from analysis_v2.factors.expression.functions import DIFF
        
        series = pd.Series([5.0])
        
        result = DIFF(series)
        
        # Single element -> NaN
        assert len(result) == 1
        assert np.isnan(result.iloc[0])

    def test_RSI_period_1(self):
        """RSI with period=1 (very sensitive)."""
        from analysis_v2.factors.expression.functions import RSI
        
        series = pd.Series([1.0, 2.0, 1.5, 3.0, 2.5, 4.0])
        
        result = RSI(series, timeperiod=1)
        
        # Period=1 should still compute (very volatile)
        assert len(result) == 6

    def test_MACD_short_long_signal_equal(self):
        """MACD with equal short/long periods."""
        from analysis_v2.factors.expression.functions import MACD
        
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        
        result = MACD(series, fastperiod=5, slowperiod=5, signalperiod=3)
        
        # Equal periods -> MACD should be near zero
        assert len(result.columns) >= 2


# ═══════════════════════════════════════════════════════════════════════════════
# Summary fixture - optional
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def sample_ohlcv():
    """Sample OHLCV data for tests."""
    return pd.DataFrame({
        "open": [10.0, 10.1, 10.2, 10.3, 10.4],
        "high": [10.5, 10.6, 10.7, 10.8, 10.9],
        "low": [9.5, 9.6, 9.7, 9.8, 9.9],
        "close": [10.2, 10.3, 10.4, 10.5, 10.6],
        "volume": [1000000, 1100000, 1200000, 1300000, 1400000],
        "amount": [10200000, 11330000, 12480000, 13650000, 14840000],
    }, index=pd.date_range("2024-01-01", periods=5))


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
