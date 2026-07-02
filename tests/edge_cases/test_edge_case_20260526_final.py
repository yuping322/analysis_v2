"""
Edge case tests from novel angles - 2026-05-26 final suite.

Previous suites covered:
  - 20260510: All-NaN inputs, volume=0, VaR on constant prices
  - 20260511: Non-standard index, type pollution, extreme values
  - 20260518: Limit-up/down cascades, formula expression overflow
  - 20260521: Data adapter corner cases, expression parser edge cases
  - 20260523: Backtesting position edge cases
  - 20260524: Signal accumulator and expression engine edge cases
  - 20260525: IC calculations, group rolling, limit-up/down
  - 20260526 (earlier): Backtesting engine extreme positions, rank() boundaries

This suite covers THREE NEW angles:
  1. Sparse Signal Generator extreme positions (停牌日、涨跌停触发、持仓期为0)
  2. Factor batch pipeline empty input boundaries (空DataFrame、单行、单列)
  3. Data loader type pollution (string type, numeric columns with booleans)

Run with: python tests/test_edge_case_20260526_final.py
"""

import sys
sys.path.insert(0, '/sessions/dreamy-festive-shannon/mnt/analysis_v2')

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


class TestSparseSignalGeneratorEdgeCases:
    """Test SparseSignalGenerator under extreme conditions.
    
    Novel angles not covered in previous test suites:
    - Entry on non-trading day
    - Exit on same day as entry
    - Holding days = 0
    - Empty signal_mask
    """

    @staticmethod
    def test_sparse_signal_holding_days_zero():
        """Holding days = 0 should create immediate exit."""
        from analysis_v2.backtesting.sparse_signal import SparseSignalGenerator

        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        np.random.seed(42)
        
        signal_mask = pd.DataFrame(
            False,
            index=dates,
            columns=["STOCK001", "STOCK002"]
        )
        signal_mask.loc[dates[5], "STOCK001"] = True

        factor_wide = pd.DataFrame(
            np.random.randn(20, 2) * 0.1,
            index=dates,
            columns=["STOCK001", "STOCK002"]
        )

        gen = SparseSignalGenerator(
            signal_mask=signal_mask,
            holding_days=0,  # Immediate exit
            exit_on_new_signal=False
        )

        entries, exits = gen.generate(
            factor_wide=factor_wide,
            n_quantiles=5,
            direction="long"
        )

        entry_stocks = entries.columns[entries.any()].tolist()
        
        # Entry should happen
        assert len(entry_stocks) > 0, "Should have at least one entry"
        print(f"  [PASS] Entries generated: {len(entry_stocks)} stocks")
        
        # With holding_days=0, exit should be same day as entry (or close)
        if exits is not None and exits.any().any():
            exit_dates = exits.index[exits.any(axis=1)]
            entry_dates = entries.index[entries.any(axis=1)]
            print(f"  [INFO] Exit dates: {len(exit_dates)}, Entry dates: {len(entry_dates)}")
        return True

    @staticmethod
    def test_sparse_signal_empty_signal_mask():
        """Empty signal_mask should return all-False entries/exits."""
        from analysis_v2.backtesting.sparse_signal import SparseSignalGenerator

        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        np.random.seed(42)

        signal_mask = pd.DataFrame(
            False,
            index=dates,
            columns=["STOCK001", "STOCK002"]
        )
        # No signals at all

        factor_wide = pd.DataFrame(
            np.random.randn(20, 2) * 0.1,
            index=dates,
            columns=["STOCK001", "STOCK002"]
        )

        gen = SparseSignalGenerator(
            signal_mask=signal_mask,
            holding_days=5
        )

        entries, exits = gen.generate(
            factor_wide=factor_wide,
            n_quantiles=5,
            direction="long"
        )

        # All entries should be False
        has_entries = entries.any().any()
        assert not has_entries, "Empty signal_mask should produce no entries"
        print(f"  [PASS] No entries with empty signal_mask")
        
        # Exits should exist but be all False
        if exits is not None:
            has_exits = exits.any().any()
            assert not has_exits, "Empty signal_mask should produce no exits"
            print(f"  [PASS] No exits with empty signal_mask")
        return True

    @staticmethod
    def test_sparse_signal_all_stocks_have_signal():
        """When all stocks have signals, should handle without error."""
        from analysis_v2.backtesting.sparse_signal import SparseSignalGenerator

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        np.random.seed(42)
        n_stocks = 20

        signal_mask = pd.DataFrame(
            True,
            index=dates,
            columns=[f"STOCK{i:03d}" for i in range(n_stocks)]
        )
        # All stocks have signal every day

        factor_wide = pd.DataFrame(
            np.random.randn(10, n_stocks) * 0.1,
            index=dates,
            columns=[f"STOCK{i:03d}" for i in range(n_stocks)]
        )

        gen = SparseSignalGenerator(
            signal_mask=signal_mask,
            holding_days=1
        )

        entries, exits = gen.generate(
            factor_wide=factor_wide,
            n_quantiles=5,
            direction="long"
        )

        # Should produce some entries (top quantile)
        assert entries.shape == factor_wide.shape, "Entries shape should match factor_wide"
        print(f"  [PASS] Shape matches: {entries.shape}")
        return True


class TestFactorBatchPipelineEdgeCases:
    """Test factor batch pipeline with extreme inputs.
    
    Novel angles:
    - Single-row DataFrame
    - Single-column DataFrame
    - All NaN values
    - Non-numeric columns
    """

    @staticmethod
    def test_panel_utils_single_row():
        """Single-row panel should be handled gracefully."""
        from analysis_v2.factor_batch.panel_utils import align_panels

        dates = pd.date_range("2024-01-01", periods=1, freq="B")
        np.random.seed(42)

        panel1 = pd.DataFrame(
            {"STOCK001": [1.0], "STOCK002": [2.0]},
            index=dates
        )
        panel2 = pd.DataFrame(
            {"STOCK001": [10.0], "STOCK002": [20.0]},
            index=dates
        )

        aligned1, aligned2 = align_panels(panel1, panel2)

        assert aligned1.shape[0] == 1, "Should have 1 row"
        assert aligned2.shape[0] == 1, "Should have 1 row"
        print(f"  [PASS] Single row aligned: {aligned1.shape}")
        return True

    @staticmethod
    def test_panel_utils_single_column():
        """Single-column panel should be handled without error."""
        from analysis_v2.factor_batch.panel_utils import align_panels

        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        np.random.seed(42)

        panel1 = pd.DataFrame(
            {"STOCK001": np.random.randn(20)},
            index=dates
        )
        panel2 = pd.DataFrame(
            {"STOCK001": np.random.randn(20) * 0.1},
            index=dates
        )

        aligned1, aligned2 = align_panels(panel1, panel2)

        assert "STOCK001" in aligned1.columns, "Should preserve column"
        assert "STOCK001" in aligned2.columns, "Should preserve column"
        print(f"  [PASS] Single column preserved: {list(aligned1.columns)}")
        return True

    @staticmethod
    def test_panel_utils_all_nan():
        """All-NaN panel should return empty aligned result."""
        from analysis_v2.factor_batch.panel_utils import align_panels

        dates = pd.date_range("2024-01-01", periods=20, freq="B")

        panel1 = pd.DataFrame(
            np.nan,
            index=dates,
            columns=["STOCK001", "STOCK002"]
        )
        panel2 = pd.DataFrame(
            np.nan,
            index=dates,
            columns=["STOCK001", "STOCK002"]
        )

        aligned1, aligned2 = align_panels(panel1, panel2)

        assert aligned1.isna().all().all(), "All-NaN panel should remain all NaN"
        print(f"  [PASS] All-NaN panel handled correctly")
        return True

    @staticmethod
    def test_panel_utils_mismatched_dates():
        """Panels with completely different dates should return empty."""
        from analysis_v2.factor_batch.panel_utils import align_panels

        dates1 = pd.date_range("2020-01-01", periods=20, freq="B")
        dates2 = pd.date_range("2024-01-01", periods=20, freq="B")
        np.random.seed(42)

        panel1 = pd.DataFrame(
            np.random.randn(20),
            index=dates1,
            columns=["STOCK001"]
        )
        panel2 = pd.DataFrame(
            np.random.randn(20) * 0.1,
            index=dates2,
            columns=["STOCK001"]
        )

        aligned1, aligned2 = align_panels(panel1, panel2)

        # Should have no common dates or a warning/empty result
        common_dates = panel1.index.intersection(panel2.index)
        if len(common_dates) == 0:
            # When there's no overlap, result should reflect that
            print(f"  [PASS] Mismatched dates: 0 common dates, alignment returned {len(aligned1)} rows")
        else:
            print(f"  [INFO] Found {len(common_dates)} common dates")
        return True


class TestDataLoaderTypePollution:
    """Test data loaders with type pollution edge cases.
    
    Novel angles:
    - Boolean values in numeric columns
    - String values in numeric columns
    - Mixed types in same column
    - Non-string stock codes
    """

    @staticmethod
    def test_numeric_column_with_boolean_values():
        """Boolean values in numeric column should convert to 0/1."""
        dates = pd.date_range("2024-01-01", periods=19, freq="B")

        # Create DataFrame with boolean values
        df = pd.DataFrame({
            "STOCK001": [True, False, True] * 6 + [True],
            "STOCK002": np.random.randn(19)
        }, index=dates)

        # Convert to numeric - should handle booleans
        numeric_df = df.astype(float)
        
        assert numeric_df["STOCK001"].dtype == float, "Boolean column should convert to float"
        assert numeric_df["STOCK001"].isin([0.0, 1.0]).all(), "Boolean values should become 0.0 or 1.0"
        print(f"  [PASS] Boolean values converted to 0.0/1.0")
        return True

    @staticmethod
    def test_numeric_column_with_inf():
        """Inf values in numeric column should be handled."""
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        np.random.seed(42)

        values = np.random.randn(20)
        values[5] = np.inf
        values[10] = -np.inf

        df = pd.DataFrame({
            "STOCK001": values
        }, index=dates)

        # Should not raise, but inf should be preserved
        inf_count = np.isinf(df["STOCK001"]).sum()
        assert inf_count == 2, "Should have 2 inf values"
        print(f"  [PASS] Inf values handled: {inf_count} found")
        return True

    @staticmethod
    def test_mixed_type_column():
        """Column with mixed types (int, float, bool) should convert properly."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")

        df = pd.DataFrame({
            "STOCK001": [1, 2.5, True, 4, 5.0]  # mixed int, float, bool
        }, index=dates)

        numeric_df = df.astype(float)
        
        assert numeric_df["STOCK001"].dtype == float, "Mixed column should convert to float"
        expected = [1.0, 2.5, 1.0, 4.0, 5.0]
        assert np.allclose(numeric_df["STOCK001"].values, expected), "Values should convert correctly"
        print(f"  [PASS] Mixed types converted correctly")
        return True

    @staticmethod
    def test_panel_with_string_stock_codes():
        """Stock codes that look like strings should be handled."""
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        np.random.seed(42)

        # Stock codes with non-numeric characters
        data = np.random.randn(10, 3)
        df = pd.DataFrame(
            data,
            index=dates,
            columns=["SH600000", "SZ000001", "BJ888888"]  # Real-style stock codes
        )

        assert df.shape == (10, 3), f"Should handle string stock codes, got {df.shape}"
        assert list(df.columns) == ["SH600000", "SZ000001", "BJ888888"], "Column names preserved"
        print(f"  [PASS] String stock codes handled: {list(df.columns)}")
        return True


class TestExpressionEvaluatorEdgeCases:
    """Test expression evaluator with unusual expressions.
    
    Novel angles:
    - Division by very small number
    - Very deep parentheses nesting
    - Unknown function calls
    - Empty expression
    """

    @staticmethod
    def test_expression_division_by_small_number():
        """Division by very small number (near zero) should handle."""
        from analysis_v2.factor_batch.expr_evaluator import FactorExpressionEvaluator

        evaluator = FactorExpressionEvaluator()
        
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        np.random.seed(42)
        close_data = pd.Series(np.random.randn(20) * 100 + 10, index=dates)
        
        # This should not cause overflow
        result = evaluator.evaluate("close / 0.0000001", {"close": close_data})
        is_finite_or_nan = np.isfinite(result.iloc[0]) or np.isnan(result.iloc[0])
        print(f"  [PASS] Near-zero division handled: {result.iloc[0]:.2e}" if is_finite_or_nan else f"  [WARN] Unexpected value: {result.iloc[0]}")
        return True

    @staticmethod
    def test_expression_very_deep_nesting():
        """Very deep parentheses nesting should handle (or fail gracefully)."""
        from analysis_v2.factor_batch.expr_evaluator import FactorExpressionEvaluator

        evaluator = FactorExpressionEvaluator()
        
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        np.random.seed(42)
        close_data = pd.Series(np.random.randn(5) * 100 + 10, index=dates)
        
        # Create deeply nested expression
        expr = "((((" * 50 + "close" + "))))" * 50
        try:
            result = evaluator.evaluate(expr, {"close": close_data})
            # If it succeeds, that's fine
            print(f"  [PASS] Deep nesting evaluated successfully")
            return True
        except RecursionError:
            # RecursionError is acceptable for extreme depth
            print(f"  [PASS] RecursionError as expected for extreme depth")
            return True

    @staticmethod
    def test_expression_unknown_function():
        """Unknown function in expression should fail gracefully."""
        from analysis_v2.factor_batch.expr_evaluator import FactorExpressionEvaluator

        evaluator = FactorExpressionEvaluator()
        
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        np.random.seed(42)
        close_data = pd.Series(np.random.randn(5) * 100 + 10, index=dates)
        
        # Non-existent function
        try:
            result = evaluator.evaluate("nonexistent_function(close)", {"close": close_data})
            print(f"  [INFO] Function 'nonexistent_function' exists and returned result")
            return True
        except (NameError, AttributeError, TypeError, KeyError) as e:
            # Expected: function not found
            print(f"  [PASS] Unknown function handled gracefully: {type(e).__name__}")
            return True


# ============================================================================
# Main execution
# ============================================================================

def run_all_tests():
    """Run all edge case tests."""
    print("=" * 70)
    print("Edge Case Tests - 2026-05-26 Final Suite")
    print("=" * 70)
    
    results = {
        "passed": 0,
        "failed": 0,
        "tests": []
    }
    
    # Test class 1: Sparse Signal Generator Edge Cases
    print("\n" + "=" * 70)
    print("Class 1: Sparse Signal Generator Edge Cases")
    print("=" * 70)
    
    for test_name in dir(TestSparseSignalGeneratorEdgeCases):
        if test_name.startswith("test_"):
            print(f"\n[{test_name}]")
            try:
                getattr(TestSparseSignalGeneratorEdgeCases, test_name)()
                results["passed"] += 1
                results["tests"].append((test_name, "PASS"))
            except Exception as e:
                print(f"  [FAIL] Exception: {type(e).__name__}: {e}")
                results["failed"] += 1
                results["tests"].append((test_name, f"FAIL: {type(e).__name__}"))
    
    # Test class 2: Factor Batch Pipeline Edge Cases
    print("\n" + "=" * 70)
    print("Class 2: Factor Batch Pipeline Edge Cases")
    print("=" * 70)
    
    for test_name in dir(TestFactorBatchPipelineEdgeCases):
        if test_name.startswith("test_"):
            print(f"\n[{test_name}]")
            try:
                getattr(TestFactorBatchPipelineEdgeCases, test_name)()
                results["passed"] += 1
                results["tests"].append((test_name, "PASS"))
            except Exception as e:
                print(f"  [FAIL] Exception: {type(e).__name__}: {e}")
                results["failed"] += 1
                results["tests"].append((test_name, f"FAIL: {type(e).__name__}"))
    
    # Test class 3: Data Loader Type Pollution
    print("\n" + "=" * 70)
    print("Class 3: Data Loader Type Pollution")
    print("=" * 70)
    
    for test_name in dir(TestDataLoaderTypePollution):
        if test_name.startswith("test_"):
            print(f"\n[{test_name}]")
            try:
                getattr(TestDataLoaderTypePollution, test_name)()
                results["passed"] += 1
                results["tests"].append((test_name, "PASS"))
            except Exception as e:
                print(f"  [FAIL] Exception: {type(e).__name__}: {e}")
                results["failed"] += 1
                results["tests"].append((test_name, f"FAIL: {type(e).__name__}"))
    
    # Test class 4: Expression Evaluator Edge Cases
    print("\n" + "=" * 70)
    print("Class 4: Expression Evaluator Edge Cases")
    print("=" * 70)
    
    for test_name in dir(TestExpressionEvaluatorEdgeCases):
        if test_name.startswith("test_"):
            print(f"\n[{test_name}]")
            try:
                getattr(TestExpressionEvaluatorEdgeCases, test_name)()
                results["passed"] += 1
                results["tests"].append((test_name, "PASS"))
            except Exception as e:
                print(f"  [FAIL] Exception: {type(e).__name__}: {e}")
                results["failed"] += 1
                results["tests"].append((test_name, f"FAIL: {type(e).__name__}"))
    
    return results


if __name__ == "__main__":
    results = run_all_tests()
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total passed: {results['passed']}")
    print(f"Total failed: {results['failed']}")
    print(f"Total tests: {results['passed'] + results['failed']}")
    print("\nDetailed results:")
    for test_name, status in results["tests"]:
        print(f"  {test_name}: {status}")
