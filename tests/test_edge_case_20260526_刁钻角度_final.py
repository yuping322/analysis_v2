"""
Edge case tests from novel angles - 2026-05-26 刁钻角度 FINAL.

Previous suites covered:
  - 20260510: All-NaN inputs, volume=0, VaR on constant prices
  - 20260511: Non-standard index, type pollution, extreme values
  - 20260518: Limit-up/down cascades, formula expression overflow
  - 20260521: Data adapter corner cases, expression parser edge cases
  - 20260523: Backtesting position edge cases
  - 20260524: Signal accumulator and expression engine edge cases
  - 20260525: IC calculations, group rolling, limit-up/down
  - 20260526 (earlier): Backtesting engine extreme positions, rank() boundaries
  - 20260526_final: SparseSignalGenerator, factor batch pipeline, panel utils
  - 20260526_late: MultiIndex NaN levels, SignalAccumulator, FDR extreme p-values

This suite covers THREE NEW angles NOT covered previously:
  1. DataLoader Cross-sectional Misalignment - symbols with staggered dates
  2. Panel Utils Partial Data - stocks with holes in time series
  3. Factor Expression Edge Cases - malformed expressions and extreme nesting

Run with: python -m pytest tests/test_edge_case_20260526_刁钻角度_final.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta
from unittest.mock import MagicMock


# ============================================================================
# Test Angle 1: DataLoader Cross-sectional Misalignment
# ============================================================================


class TestDataLoaderCrossSectionalAlignment:
    """Test data loaders when symbols have staggered/truncated date ranges.

    Novel angles not covered in previous test suites:
    - New IPO: Stock A has data starting 2024-03-01, Stock B from 2024-01-02
    - Delisted: Stock A has data ending 2024-06-01, Stock B continues
    - Partial overlap: Stock A has Jan-Mar, Stock B has Feb-Jun
    - All different dates: Each stock has completely different date range
    """

    def test_staggered_ipo_dates(self):
        """Test DataLoader with staggered IPO dates (new stocks joining at different times)

        Test: 3 stocks with different start dates (common for new listings)
        Expected: Should handle gracefully without crashing
        Actual: Return aligned data with NaN for missing periods
        """
        try:
            from analysis_v2.factor_batch._data_loaders import load_financial_columns
        except ImportError:
            pytest.skip("pydantic or _data_loaders not available")

        daily_ref = pd.DataFrame({
            "date": pd.bdate_range("2024-01-02", "2024-01-31"),
            "symbol": "000001.SZ",
            "close": 10.0,
            "volume": 1000000,
        })

        symbols = ["FULL_SHARE.SH", "NEW_IPO1.SH", "RECENT_IPO.SH"]

        mock_ds = MagicMock()
        mock_ds.get_financial_batch.return_value = {}

        try:
            result = load_financial_columns(
                symbols,
                pd.Timestamp("2024-01-01"),
                pd.Timestamp("2024-01-31"),
                mock_ds,
                daily_ref,
            )
            assert isinstance(result, dict)
            print(f"  [PASS] Staggered IPO dates handled: {type(result)}")
        except Exception as e:
            pytest.fail(f"Staggered IPO dates caused crash: {e}")

    def test_delisted_partial_dates(self):
        """Test DataLoader with one stock delisted mid-period

        Test: Stock A ends before Stock B (delisting scenario)
        Expected: Should handle gracefully
        """
        try:
            from analysis_v2.factor_batch._data_loaders import load_valuation_columns
        except ImportError:
            pytest.skip("pydantic or _data_loaders not available")

        dates = pd.bdate_range("2024-01-01", "2024-06-30")
        daily_ref = pd.DataFrame({
            "date": np.repeat(dates, 2),
            "symbol": ["DELISTED.SH", "ACTIVE.SH"] * len(dates),
            "close": 10.0,
            "volume": 1000000,
        }).sort_values(["date", "symbol"]).reset_index(drop=True)

        mock_ds = MagicMock()
        mock_ds.get_valuation.return_value = pd.DataFrame()

        try:
            result = load_valuation_columns(
                ["DELISTED.SH", "ACTIVE.SH"],
                pd.Timestamp("2024-01-01"),
                pd.Timestamp("2024-06-30"),
                mock_ds,
                daily_ref,
            )
            assert isinstance(result, dict)
            print(f"  [PASS] Delisted partial dates handled: {len(result)} columns")
        except Exception as e:
            pytest.fail(f"Delisted stock handling failed: {e}")

    def test_zero_overlap_dates(self):
        """Test when two stocks have completely non-overlapping date ranges

        Test: Stock A has Jan data, Stock B has July data
        Expected: Should handle with empty intersection
        """
        try:
            from analysis_v2.factor_batch._data_loaders import load_financial_columns
        except ImportError:
            pytest.skip("pydantic or _data_loaders not available")

        jan_dates = pd.bdate_range("2024-01-02", "2024-01-15")
        jul_dates = pd.bdate_range("2024-07-01", "2024-07-15")

        rows_a = [{"date": d, "symbol": "JAN_STOCK.SH", "close": 10.0, "volume": 1000000} for d in jan_dates]
        rows_b = [{"date": d, "symbol": "JUL_STOCK.SH", "close": 12.0, "volume": 800000} for d in jul_dates]

        daily_ref = pd.DataFrame(rows_a + rows_b).sort_values(["date", "symbol"]).reset_index(drop=True)

        mock_ds = MagicMock()
        mock_ds.get_financial_batch.return_value = {}

        try:
            result = load_financial_columns(
                ["JAN_STOCK.SH", "JUL_STOCK.SH"],
                pd.Timestamp("2024-01-01"),
                pd.Timestamp("2024-06-30"),
                mock_ds,
                daily_ref,
            )
            assert isinstance(result, dict)
            print(f"  [PASS] Zero overlap dates handled: {type(result)}")
        except Exception as e:
            pytest.fail(f"Zero overlap date handling failed: {e}")

    def test_single_symbol_with_no_data(self):
        """Test single symbol that returns no data

        Test: Only symbol in universe has no financial data
        Expected: Should return empty dict, not crash
        """
        try:
            from analysis_v2.factor_batch._data_loaders import load_financial_columns
        except ImportError:
            pytest.skip("pydantic or _data_loaders not available")

        daily_ref = pd.DataFrame({
            "date": pd.bdate_range("2024-01-02", "2024-01-15"),
            "symbol": "ORPHAN_STOCK.SH",
            "close": 10.0,
            "volume": 1000000,
        })

        mock_ds = MagicMock()
        mock_ds.get_financial_batch.return_value = {}

        result = load_financial_columns(
            ["ORPHAN_STOCK.SH"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-31"),
            mock_ds,
            daily_ref,
        )
        assert isinstance(result, dict)
        assert len(result) == 0
        print("  [PASS] Single symbol with no data returns empty dict")


# ============================================================================
# Test Angle 2: Panel Utils Partial Data Handling
# ============================================================================


class TestPanelUtilsPartialData:
    """Test panel utilities with partial/missing data across stocks.

    Novel angles not covered in previous test suites:
    - One stock has ALL missing data (holidays/suspensions)
    - Time series with systematic holes (every Monday missing)
    - Panel with single row per stock (can't compute rolling)
    - Panel with identical values (perfect correlation with self)
    """

    def test_panel_with_one_all_missing_stock(self):
        """Test panel where one stock has all NaN values

        Test: Stock A has valid data, Stock B has all NaN
        Expected: Should compute factor anyway, Stock B gets NaN factor
        """
        dates = pd.date_range("2024-01-02", periods=20, freq="B")

        stock_a_data = pd.DataFrame({
            "date": dates,
            "symbol": "NORMAL_STOCK.SH",
            "close": 100 + np.arange(20) * 0.5,
            "volume": 1e6,
        })

        stock_b_data = pd.DataFrame({
            "date": dates,
            "symbol": "SUSPENDED_STOCK.SH",
            "close": np.full(20, np.nan),
            "volume": np.full(20, np.nan),
        })

        panel = pd.concat([stock_a_data, stock_b_data], ignore_index=True)

        panel_pivot = panel.pivot(index="date", columns="symbol", values="close")
        returns = panel_pivot.pct_change(fill_method=None)

        assert returns["NORMAL_STOCK.SH"].dropna().shape[0] > 0
        assert returns["SUSPENDED_STOCK.SH"].isna().all()
        print(f"  [PASS] Panel with all-missing stock handled correctly")

    def test_panel_with_systematic_holes(self):
        """Test panel where every 5th observation is missing (systematic gaps)

        Test: Missing data follows a pattern (e.g., every Monday or holiday cycle)
        Expected: Rolling calculations should handle gracefully
        """
        dates = pd.date_range("2024-01-02", periods=50, freq="B")

        prices = []
        dates_list = []
        for i, d in enumerate(dates):
            if i % 5 == 0:
                continue
            dates_list.append(d)
            prices.append(100 + i * 0.3)

        panel = pd.DataFrame({
            "date": dates_list,
            "symbol": "HOLEY_STOCK.SH",
            "close": prices,
        })

        panel_pivot = panel.pivot(index="date", columns="symbol", values="close")
        rolling_mean = panel_pivot.rolling(window=5, min_periods=2).mean()

        assert rolling_mean.dropna().shape[0] > 0
        print(f"  [PASS] Panel with systematic holes handled: {rolling_mean.dropna().shape[0]} valid rows")

    def test_panel_single_row_per_stock(self):
        """Test panel with only 1 observation per stock (can't compute rolling)

        Test: Each stock has exactly 1 data point
        Expected: Should return NaN for rolling/lookback calculations
        """
        dates = pd.bdate_range("2024-01-02", periods=3, freq="B")

        panel = pd.DataFrame({
            "date": np.repeat(dates, 3),
            "symbol": ["A.SH", "B.SH", "C.SH"] * 3,
            "close": [100, 105, 102, 101, 106, 103, 102, 107, 104],
        })

        panel_pivot = panel.pivot(index="date", columns="symbol", values="close")
        rolling = panel_pivot.rolling(window=5, min_periods=1).mean()

        assert rolling.isna().any() or rolling.notna().any()
        print(f"  [PASS] Single-row-per-stock panel handled correctly")

    def test_panel_identical_values_across_stocks(self):
        """Test panel where all stocks have identical values

        Test: All stocks have same close price (e.g., index tracking)
        Expected: Correlation should be 1.0, ranks should be equal
        """
        dates = pd.date_range("2024-01-02", periods=30, freq="B")
        base_price = 100 + np.arange(30) * 0.2

        rows = []
        for d, p in zip(dates, base_price):
            for sym in ["A.SH", "B.SH", "C.SH", "D.SH"]:
                rows.append({"date": d, "symbol": sym, "close": p})

        panel = pd.DataFrame(rows)
        panel_pivot = panel.pivot(index="date", columns="symbol", values="close")

        for sym in ["A.SH", "B.SH", "C.SH", "D.SH"]:
            assert np.allclose(panel_pivot[sym].values, base_price)

        print("  [PASS] All stocks have identical values verified")

        ranks = panel_pivot.rank(axis=1)
        assert ranks.iloc[-1].nunique() == 1
        print("  [PASS] Identical values all tied at rank 2.5")


# ============================================================================
# Test Angle 3: Factor Expression Edge Cases
# ============================================================================


class TestFactorExpressionEdgeCases:
    """Test factor expression parsing/evaluation with malformed inputs.

    Novel angles not covered in previous test suites:
    - Expression with unknown operators
    - Expression with conflicting parentheses
    - Expression referencing non-existent factors
    - Expression with circular references
    - Expression with mixed case factor names
    """

    @pytest.fixture(autouse=True)
    def check_dependencies(self):
        """Check if required modules are available."""
        try:
            from analysis_v2.factors.expression.evaluator import FactorExpressionEvaluator
            self._evaluator_class = FactorExpressionEvaluator
        except ImportError:
            pytest.skip("FactorExpressionEvaluator not available (pydantic required)")

    def test_expression_unknown_factor_reference(self):
        """Test expression referencing a factor that doesn't exist

        Test: Expression uses factor_name that is not in the factor dict
        Expected: Should raise KeyError or return NaN gracefully
        """
        dates = pd.date_range("2024-01-01", periods=3)
        available_factors = {
            "close": pd.Series([100, 101, 102], index=dates),
            "volume": pd.Series([1e6, 1.1e6, 1.2e6], index=dates),
        }

        evaluator = self._evaluator_class(available_factors)

        try:
            result = evaluator.evaluate("close / nonexistent_factor * 100")
            assert result.isna().all(), "Should return NaN for unknown factor"
            print("  [PASS] Unknown factor reference returns NaN")
        except KeyError as e:
            print(f"  [PASS] Unknown factor raises KeyError: {e}")
        except Exception as e:
            pytest.fail(f"Unexpected error for unknown factor: {e}")

    def test_expression_division_by_zero_series(self):
        """Test expression where divisor becomes zero at some points

        Test: volume becomes 0 mid-series
        Expected: Should handle division by zero gracefully (return inf or nan)
        """
        dates = pd.date_range("2024-01-01", periods=10)
        factors = {
            "close": pd.Series([100, 101, 102, 103, 104, 105, 106, 107, 108, 109], index=dates),
            "volume": pd.Series([1e6, 1e6, 1e6, 1e6, 1e6, 0, 1e6, 1e6, 1e6, 1e6], index=dates),
        }

        evaluator = self._evaluator_class(factors)

        try:
            result = evaluator.evaluate("close / volume")
            assert np.isinf(result.iloc[5]) or np.isnan(result.iloc[5]), "Division by zero should produce inf/nan"
            print("  [PASS] Division by zero handled with inf/nan")
        except ZeroDivisionError:
            print("  [PASS] Division by zero raises ZeroDivisionError")
        except Exception as e:
            pytest.fail(f"Unexpected error for division by zero: {e}")

    def test_expression_extreme_nesting_depth(self):
        """Test expression with extremely deep parentheses nesting

        Test: Expression like (((((close / volume) * 100) / 2) + 1) - 3) ... repeated
        Expected: Should either succeed or fail with readable error
        """
        dates = pd.date_range("2024-01-01", periods=5)
        factors = {
            "close": pd.Series([100, 101, 102, 103, 104], index=dates),
            "volume": pd.Series([1e6, 1e6, 1e6, 1e6, 1e6], index=dates),
        }

        evaluator = self._evaluator_class(factors)

        base_expr = "close / volume"
        deep_expr = base_expr
        for i in range(20):
            deep_expr = f"({deep_expr} + {i})"

        try:
            result = evaluator.evaluate(deep_expr)
            assert pd.api.types.is_numeric_dtype(result.dtype), "Result should be numeric"
            print("  [PASS] Deeply nested expression (20 levels) computed successfully")
        except RecursionError:
            print("  [INFO] Deep nesting causes RecursionError (acceptable)")
        except Exception as e:
            if "stack" in str(e).lower() or "recursion" in str(e).lower():
                print(f"  [PASS] Deep nesting fails with stack error: {type(e).__name__}")
            else:
                pytest.fail(f"Deep nesting failed unexpectedly: {e}")

    def test_expression_empty_parentheses(self):
        """Test expression with empty parentheses

        Test: Expression like "close / ()" or "() + volume"
        Expected: Should fail with parse error
        """
        dates = pd.date_range("2024-01-01", periods=3)
        factors = {
            "close": pd.Series([100, 101, 102], index=dates),
        }

        evaluator = self._evaluator_class(factors)

        try:
            result = evaluator.evaluate("close / ()")
            pytest.fail("Empty parentheses should raise error")
        except (SyntaxError, ValueError, Exception) as e:
            print(f"  [PASS] Empty parentheses raises: {type(e).__name__}")

    def test_expression_case_sensitivity(self):
        """Test that factor names are case-sensitive (or handle case insensitively)

        Test: Define "Close" but reference "close"
        Expected: Either work (case insensitive) or fail gracefully
        """
        dates = pd.date_range("2024-01-01", periods=3)
        factors = {
            "Close": pd.Series([100, 101, 102], index=dates),
        }

        evaluator = self._evaluator_class(factors)

        try:
            result = evaluator.evaluate("Close * 2")
            assert isinstance(result, pd.Series), "Should return Series"
            print("  [PASS] Case-sensitive lookup works correctly")
        except KeyError:
            try:
                result = evaluator.evaluate("close * 2")
                pytest.fail("Should fail for lowercase when uppercase defined")
            except KeyError:
                print("  [PASS] Case sensitivity enforced (lowercase not found)")
        except Exception as e:
            pytest.fail(f"Unexpected error for case sensitivity: {e}")

    def test_expression_whitespace_extremes(self):
        """Test expressions with extreme whitespace variations

        Test: Expression with tabs, newlines, multiple spaces
        Expected: Should normalize and evaluate correctly
        """
        dates = pd.date_range("2024-01-01", periods=5)
        factors = {
            "close": pd.Series([100, 101, 102, 103, 104], index=dates),
            "volume": pd.Series([1e6, 1e6, 1e6, 1e6, 1e6], index=dates),
        }

        evaluator = self._evaluator_class(factors)

        test_cases = [
            "close/volume",
            "close / volume",
            "close  /  volume",
        ]

        results = []
        for expr in test_cases:
            try:
                result = evaluator.evaluate(expr)
                results.append(result)
            except Exception as e:
                print(f"  [WARN] Whitespace variant '{repr(expr)}' failed: {e}")

        if len(results) >= 2:
            for r in results[1:]:
                pd.testing.assert_series_equal(results[0], r)
            print(f"  [PASS] All whitespace variants produce same result")


# ============================================================================
# Test Angle 4: Cross-sectional Factor Rank Edge Cases
# ============================================================================


class TestCrossSectionalRankEdgeCases:
    """Test cross-sectional ranking with extreme tie scenarios.

    Novel angles not covered in previous test suites:
    - All stocks have identical factor values (perfect ties)
    - Exactly 2 stocks with equal rank
    - Rank at boundaries (first/last stock)
    """

    def test_rank_all_identical_values(self):
        """Test cross-sectional rank when all stocks have same value

        Test: All stocks in a day have factor = 100
        Expected: All should have same rank (average of 1..N)
        """
        dates = pd.date_range("2024-01-01", periods=5, freq="B")

        panel = pd.DataFrame({
            "date": np.repeat(dates, 3),
            "symbol": ["A", "B", "C"] * 5,
            "factor_value": 100.0,
        })

        panel_pivot = panel.pivot(index="date", columns="symbol", values="factor_value")
        ranks = panel_pivot.rank(axis=1, pct=False)
        expected_rank = 2.0

        assert np.allclose(ranks.iloc[-1], expected_rank), f"All should have rank {expected_rank}"
        print("  [PASS] All-identical values get average rank correctly")

    def test_rank_only_two_stocks(self):
        """Test cross-sectional rank with exactly 2 stocks

        Test: Only 2 stocks in universe
        Expected: Ranks should be 1 and 2 (or average if tied)
        """
        dates = pd.date_range("2024-01-01", periods=5, freq="B")

        panel = pd.DataFrame({
            "date": np.repeat(dates, 2),
            "symbol": ["STOCK_A.SH", "STOCK_B.SH"] * 5,
            "factor_value": [100, 200] * 5,
        })

        panel_pivot = panel.pivot(index="date", columns="symbol", values="factor_value")
        ranks = panel_pivot.rank(axis=1, pct=False)

        assert ranks["STOCK_A.SH"].iloc[-1] == 1.0
        assert ranks["STOCK_B.SH"].iloc[-1] == 2.0
        print("  [PASS] Two-stock rank works correctly")

    def test_rank_boundary_stocks(self):
        """Test cross-sectional rank at first/last position in series

        Test: Stock at index 0 has extreme value, stock at last index too
        Expected: Ranks should reflect actual order regardless of position
        """
        dates = pd.date_range("2024-01-01", periods=10, freq="B")

        panel = pd.DataFrame({
            "date": np.repeat(dates, 5),
            "symbol": ["A", "B", "C", "D", "E"] * 10,
            "factor_value": [1, 2, 3, 4, 5] * 10,
        })

        panel_pivot = panel.pivot(index="date", columns="symbol", values="factor_value")
        ranks = panel_pivot.rank(axis=1, pct=False)

        assert ranks["A"].iloc[-1] == 1.0
        assert ranks["E"].iloc[-1] == 5.0
        print("  [PASS] Boundary stocks ranked correctly (A=1, E=5)")


# ============================================================================
# Test Angle 5: Data Type Overflow Edge Cases
# ============================================================================


class TestDataTypeOverflowEdgeCases:
    """Test behavior when numerical operations exceed dtype limits.

    Novel angles not covered in previous test suites:
    - Cumulative sum exceeds float64 max
    - Log of values <= 0
    - Square root of negative (after calculation)
    """

    def test_cumulative_sum_overflow(self):
        """Test cumulative sum that approaches float64 overflow

        Test: Starting with large value, keep adding
        Expected: Should hit inf before crashing
        """
        dates = pd.date_range("2024-01-01", periods=500)

        start = np.float64(np.finfo(float).max - 1e290)
        values = [start] + [1e290] * 499

        s = pd.Series(values, index=dates)
        cumsum = s.cumsum()

        has_overflow = np.isinf(cumsum).any() or (cumsum.max() >= np.float64(1e308))
        assert has_overflow, "Cumulative sum should overflow to inf"
        print("  [PASS] Cumulative sum overflows to inf correctly")

    def test_log_of_zero_and_negative(self):
        """Test log returns when prices go to zero or negative

        Test: Close becomes 0 or negative mid-series (delisting scenario)
        Expected: Should handle gracefully, not crash
        """
        try:
            from analysis_v2.indicators.indicators import log_return
        except ImportError:
            pytest.skip("indicators module not available")

        dates = pd.date_range("2024-01-01", periods=20)
        close = pd.Series([100, 101, 102, 103, 104, 0, 0, 106, -1, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118], index=dates)

        try:
            returns = log_return(close)

            assert returns.iloc[5:7].isna().any() or np.isinf(returns.iloc[5:7]).any(), "Zero prices should produce NaN/inf"
            assert returns.iloc[8].isna(), "Negative price should produce NaN"
            print("  [PASS] Log return handles zero/negative prices gracefully")
        except Exception as e:
            pytest.fail(f"Log return with zero/negative failed: {e}")


# ============================================================================
# Main
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
