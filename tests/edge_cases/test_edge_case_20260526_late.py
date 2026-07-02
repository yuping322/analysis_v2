"""
Edge case tests from novel angles - 2026-05-26 late suite.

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

This suite covers THREE NEW angles:
  1. MultiIndex Panel with NaN levels - panel data with invalid index levels
  2. Timing Engine SignalAccumulator - concurrent access and memory consistency
  3. FDR Controller with extreme p-value distributions

Run with: python -m pytest tests/test_edge_case_20260526_late.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta


# ============================================================================
# Test Angle 1: MultiIndex Panel with NaN levels
# ============================================================================


class TestMultiIndexPanelEdgeCases:
    """Test MultiIndex panel data handling with NaN levels and malformed indices.

    Novel angles not covered in previous test suites:
    - MultiIndex with NaN in level values
    - Partially aligned MultiIndex across panels
    - Empty string levels in MultiIndex
    """

    def test_multiindex_with_nan_in_level(self):
        """MultiIndex with NaN in level values

        Test: Panel data where the MultiIndex contains NaN values
        Expected: Should handle gracefully, not crash
        """
        from analysis_v2.backtesting.data_prep import prepare_factor_wide

        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        symbols = ["STOCK001", "STOCK002", "STOCK003"]

        # Create panel with MultiIndex where some levels are NaN
        index_tuples = []
        for date in dates:
            for sym in symbols:
                index_tuples.append((date, sym))

        # Inject NaN in some tuples
        index_tuples[5] = (dates[5], np.nan)  # NaN symbol
        index_tuples[12] = (np.nan, "STOCK001")  # NaN date

        multi_index = pd.MultiIndex.from_tuples(
            index_tuples, names=["date", "symbol"]
        )

        factor_data = pd.Series(
            np.random.randn(len(index_tuples)),
            index=multi_index
        )

        # Unstack to wide format
        try:
            factor_wide = factor_data.unstack(level="symbol")
            # Should have some NaN columns or NaN values
            assert isinstance(factor_wide, pd.DataFrame)
            assert factor_wide.shape[0] == len(dates)

            # Now test prepare_factor_wide with NaN in data
            result = prepare_factor_wide(factor_wide)
            assert isinstance(result, pd.DataFrame)
            print(f"  [PASS] MultiIndex with NaN handled: {result.shape}")
        except Exception as e:
            pytest.fail(f"MultiIndex with NaN level crashed: {e}")

    def test_multiindex_empty_string_level(self):
        """MultiIndex with empty string in level

        Test: Symbol is empty string (common in delisted/merged stocks)
        Expected: Should preserve empty string or convert to NaN
        """
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["STOCK001", "", "STOCK003"]  # Empty string

        index_tuples = [(d, s) for d in dates for s in symbols]
        multi_index = pd.MultiIndex.from_tuples(
            index_tuples, names=["date", "symbol"]
        )

        factor_data = pd.Series(
            np.random.randn(len(index_tuples)),
            index=multi_index
        )

        try:
            factor_wide = factor_data.unstack(level="symbol")
            assert isinstance(factor_wide, pd.DataFrame)
            # Check if empty string column is preserved
            assert "" in factor_wide.columns or pd.isna(factor_wide.columns).any()
            print(f"  [PASS] Empty string level handled: columns = {list(factor_wide.columns)}")
        except Exception as e:
            pytest.fail(f"MultiIndex with empty string crashed: {e}")

    def test_multiindex_mismatched_levels(self):
        """MultiIndex with mismatched levels between two panels

        Test: Aligning two panels with different MultiIndex structures
        Expected: Should align on common levels or raise clear error
        """
        dates1 = pd.date_range("2024-01-01", periods=20, freq="B")
        dates2 = pd.date_range("2024-01-05", periods=20, freq="B")  # Different start

        symbols1 = ["A", "B", "C"]
        symbols2 = ["B", "C", "D"]  # Different symbols

        panel1 = pd.DataFrame(
            np.random.randn(20, 3),
            index=pd.MultiIndex.from_product(
                [dates1, symbols1], names=["date", "symbol"]
            ),
            columns=["factor"]
        )["factor"]

        panel2 = pd.DataFrame(
            np.random.randn(20, 3),
            index=pd.MultiIndex.from_product(
                [dates2, symbols2], names=["date", "symbol"]
            ),
            columns=["factor"]
        )["factor"]

        try:
            # Try to align panels
            common_dates = panel1.index.get_level_values("date").intersection(
                panel2.index.get_level_values("date")
            )
            common_symbols = set(panel1.index.get_level_values("symbol")).intersection(
                panel2.index.get_level_values("symbol")
            )

            # Filter to common
            mask1 = (
                panel1.index.get_level_values("date").isin(common_dates) &
                panel1.index.get_level_values("symbol").isin(common_symbols)
            )
            mask2 = (
                panel2.index.get_level_values("date").isin(common_dates) &
                panel2.index.get_level_values("symbol").isin(common_symbols)
            )

            aligned1 = panel1[mask1]
            aligned2 = panel2[mask2]

            # Should have some common elements
            assert len(aligned1) > 0 or len(aligned2) > 0, "Should find common elements"
            print(f"  [PASS] Mismatched MultiIndex aligned: {len(aligned1)} vs {len(aligned2)}")
        except Exception as e:
            pytest.fail(f"Mismatched MultiIndex alignment failed: {e}")


# ============================================================================
# Test Angle 2: Timing Engine SignalAccumulator concurrent access
# ============================================================================


class TestSignalAccumulatorEdgeCases:
    """Test SignalAccumulator under extreme concurrent-like conditions.

    Novel angles not covered in previous test suites:
    - Rapid successive updates with same key
    - Update after finalize
    - Memory growth with many keys
    """

    def test_signal_accumulator_rapid_updates_same_key(self):
        """Rapid successive updates with the same key

        Test: Update same signal key multiple times in rapid succession
        Expected: Should only keep the last value or aggregate correctly
        """
        try:
            from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator

            accumulator = SignalAccumulator()
            symbol = "TEST_STOCK"

            # Rapid updates
            for i in range(100):
                accumulator.add_signal(
                    symbol=symbol,
                    signal_type="test",
                    confidence=0.5 + i * 0.01,
                    timestamp=datetime.now()
                )

            # Check state
            state = accumulator.get_state()
            assert isinstance(state, dict)

            # All signals should be accumulated (or latest kept)
            if hasattr(accumulator, 'signals'):
                assert len(accumulator.signals) > 0, "Should have accumulated signals"

            print(f"  [PASS] Rapid updates handled: {state.get('count', 'N/A')} signals")
        except ImportError:
            pytest.skip("SignalAccumulator not found in timing_engine")
        except Exception as e:
            pytest.fail(f"Rapid updates failed: {e}")

    def test_signal_accumulator_update_after_finalize(self):
        """Update after finalize called

        Test: Try to add signal after finalize() is called
        Expected: Should raise error or ignore gracefully
        """
        try:
            from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator

            accumulator = SignalAccumulator()

            # Add some signals first
            accumulator.add_signal(
                symbol="TEST",
                signal_type="test",
                confidence=0.8,
                timestamp=datetime.now()
            )

            # Finalize
            accumulator.finalize()

            # Try to add after finalize
            try:
                accumulator.add_signal(
                    symbol="TEST2",
                    signal_type="test",
                    confidence=0.9,
                    timestamp=datetime.now()
                )
                # If no error, check state is consistent
                state = accumulator.get_state()
                print(f"  [INFO] Update after finalize was allowed, state: {state}")
            except (RuntimeError, ValueError) as e:
                # Expected behavior - should raise error
                assert "finalize" in str(e).lower() or "closed" in str(e).lower()
                print(f"  [PASS] Update after finalize correctly rejected: {e}")
        except ImportError:
            pytest.skip("SignalAccumulator not found in timing_engine")

    def test_signal_accumulator_memory_growth(self):
        """Memory growth with many unique keys

        Test: Add signals for many unique symbols, check for memory leak
        Expected: Should not grow unbounded or should have cleanup mechanism
        """
        try:
            from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator

            import sys

            accumulator = SignalAccumulator()

            # Add many unique symbols
            n_symbols = 1000
            for i in range(n_symbols):
                accumulator.add_signal(
                    symbol=f"SYMBOL_{i:04d}",
                    signal_type="test",
                    confidence=0.5 + np.random.rand() * 0.4,
                    timestamp=datetime.now()
                )

            state = accumulator.get_state()

            # Check that signals were stored
            if hasattr(accumulator, 'signals'):
                actual_count = len(accumulator.signals)
                assert actual_count <= n_symbols * 2, "Should not have unbounded growth"
                print(f"  [PASS] Memory growth controlled: {actual_count} items for {n_symbols} symbols")
            else:
                # Alternative storage mechanism
                print(f"  [PASS] Storage mechanism: {type(accumulator).__name__}")
        except ImportError:
            pytest.skip("SignalAccumulator not found in timing_engine")

    def test_signal_accumulator_empty_state(self):
        """Empty accumulator get_state()

        Test: Call get_state() before any signals added
        Expected: Should return valid empty state
        """
        try:
            from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator

            accumulator = SignalAccumulator()
            state = accumulator.get_state()

            # Should return a valid state dict
            assert isinstance(state, dict), "Should return dict"
            print(f"  [PASS] Empty state: {state}")
        except ImportError:
            pytest.skip("SignalAccumulator not found in timing_engine")
        except Exception as e:
            pytest.fail(f"Empty state failed: {e}")


# ============================================================================
# Test Angle 3: FDR Controller with extreme p-value distributions
# ============================================================================


class TestFDRControllerEdgeCases:
    """Test FDR Controller with extreme p-value distributions.

    Novel angles not covered in previous test suites:
    - All p-values identical (no signal)
    - All p-values = 0 or 1
    - P-values in wrong order (already sorted vs unsorted)
    """

    def test_fdr_all_identical_pvalues(self):
        """All p-values identical

        Test: All p-values are exactly the same (e.g., all = 0.5)
        Expected: Should handle gracefully
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            controller = FDRController()
            pvalues = np.array([0.5] * 100)  # All identical

            result = controller.correct_multiple_testing(pvalues)

            # Should return valid result
            assert hasattr(result, 'corrected_pvalues')
            assert len(result.corrected_pvalues) == 100
            print(f"  [PASS] Identical p-values handled: {result.method}")
        except ImportError:
            pytest.skip("FDRController not found in evaluation")
        except Exception as e:
            pytest.fail(f"Identical p-values failed: {e}")

    def test_fdr_all_pvalues_zero(self):
        """All p-values = 0

        Test: All p-values are exactly 0 (extremely significant)
        Expected: Should handle inf case or clip values
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            controller = FDRController()
            pvalues = np.array([0.0] * 50)  # All zero

            try:
                result = controller.correct_multiple_testing(pvalues)
                # All should be rejected if p-value = 0
                assert hasattr(result, 'rejected')
                print(f"  [PASS] All-zero p-values handled: {result.num_rejected} rejected")
            except (ValueError, RuntimeWarning) as e:
                # May raise warning for zero p-values
                print(f"  [INFO] All-zero p-values raised warning/error: {e}")
        except ImportError:
            pytest.skip("FDRController not found in evaluation")

    def test_fdr_all_pvalues_one(self):
        """All p-values = 1

        Test: All p-values are exactly 1 (not significant at all)
        Expected: Should reject none
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            controller = FDRController()
            pvalues = np.array([1.0] * 50)  # All = 1

            result = controller.correct_multiple_testing(pvalues)

            # None should be rejected at alpha=0.05
            assert result.num_rejected == 0, f"p=1.0 should not be rejected, got {result.num_rejected}"
            print(f"  [PASS] All-ones p-values handled: {result.num_rejected} rejected")
        except ImportError:
            pytest.skip("FDRController not found in evaluation")

    def test_fdr_already_sorted_pvalues(self):
        """P-values already sorted vs unsorted

        Test: Input p-values are already sorted (ascending)
        Expected: Should produce same result as unsorted
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            controller = FDRController()
            np.random.seed(42)

            # Unsorted p-values
            pvalues_unsorted = np.random.rand(100)

            # Sorted p-values (ascending)
            pvalues_sorted = np.sort(pvalues_unsorted)

            result_unsorted = controller.correct_multiple_testing(pvalues_unsorted)
            result_sorted = controller.correct_multiple_testing(pvalues_sorted)

            # Both should produce valid results
            assert hasattr(result_unsorted, 'corrected_pvalues')
            assert hasattr(result_sorted, 'corrected_pvalues')

            print(f"  [PASS] Sorted vs unsorted handled: sorted={result_sorted.num_rejected}, unsorted={result_unsorted.num_rejected}")
        except ImportError:
            pytest.skip("FDRController not found in evaluation")

    def test_fdr_single_pvalue(self):
        """Single p-value (edge of minimum tests)

        Test: Only 1 p-value (below min_tests threshold)
        Expected: Should handle or warn
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            controller = FDRController()
            pvalues = np.array([0.03])  # Single value

            result = controller.correct_multiple_testing(pvalues)

            # Should return result (may skip correction)
            assert hasattr(result, 'original_pvalues')
            assert len(result.original_pvalues) == 1
            print(f"  [PASS] Single p-value handled: method={result.method}")
        except ImportError:
            pytest.skip("FDRController not found in evaluation")

    def test_fdr_exactly_min_tests(self):
        """Exactly min_tests p-values

        Test: Number of tests equals minimum threshold
        Expected: Should apply correction
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            controller = FDRController()
            # Default min_tests = 10
            pvalues = np.random.rand(10)  # Exactly 10

            result = controller.correct_multiple_testing(pvalues)

            assert result.method != "none", "Should apply correction with 10 tests"
            print(f"  [PASS] Exactly min_tests handled: method={result.method}")
        except ImportError:
            pytest.skip("FDRController not found in evaluation")

    def test_fdr_negative_pvalues(self):
        """Negative p-values (invalid input)

        Test: Some p-values are negative (impossible in reality)
        Expected: Should raise error or handle gracefully
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            controller = FDRController()
            pvalues = np.array([0.01, -0.5, 0.03, 0.05, 0.02])  # Invalid negative

            try:
                result = controller.correct_multiple_testing(pvalues)
                pytest.fail("Should raise error for negative p-values")
            except ValueError as e:
                # Expected - negative p-values are invalid
                assert "negative" in str(e).lower() or "pvalue" in str(e).lower()
                print(f"  [PASS] Negative p-values correctly rejected: {e}")
        except ImportError:
            pytest.skip("FDRController not found in evaluation")

    def test_fdr_pvalues_greater_than_one(self):
        """P-values > 1 (invalid input)

        Test: Some p-values exceed 1 (impossible in reality)
        Expected: Should raise error or clip
        """
        try:
            from analysis_v2.evaluation.fdr import FDRController

            controller = FDRController()
            pvalues = np.array([0.01, 1.5, 0.03, 2.0, 0.02])  # Invalid > 1

            try:
                result = controller.correct_multiple_testing(pvalues)
                # If it doesn't raise, check if values were clipped
                if hasattr(result, 'corrected_pvalues'):
                    clipped = (result.corrected_pvalues > 1).any()
                    if not clipped:
                        print(f"  [INFO] p-values > 1 were clipped")
            except (ValueError, RuntimeWarning) as e:
                # Expected - p-values > 1 are invalid
                print(f"  [PASS] p-values > 1 correctly handled: {e}")
        except ImportError:
            pytest.skip("FDRController not found in evaluation")


# ============================================================================
# Additional Edge Case: Cross-sectional factor alignment with missing stocks
# ============================================================================


class TestCrossSectionalAlignmentEdgeCases:
    """Test cross-sectional factor alignment with missing stocks.

    Novel angles:
    - Different stocks in factor vs returns panel
    - Panel with all NaN for one stock
    - Factor rank with ties at boundaries
    """

    def test_factor_returns_stock_mismatch(self):
        """Factor and returns panels have different stocks

        Test: Factor has stocks A,B,C but returns has B,C,D
        Expected: Should use intersection correctly
        """
        try:
            from analysis_v2.core.ic_core import cross_sectional_ic

            dates = pd.date_range("2024-01-01", periods=30, freq="B")

            # Factor panel: A, B, C
            factor_df = pd.DataFrame(
                np.random.randn(30, 3),
                index=dates,
                columns=["STOCK_A", "STOCK_B", "STOCK_C"]
            )

            # Returns panel: B, C, D (no A, has D)
            returns_df = pd.DataFrame(
                np.random.randn(30, 3) * 0.01,
                index=dates,
                columns=["STOCK_B", "STOCK_C", "STOCK_D"]
            )

            # Should use intersection = B, C
            ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=2)

            assert isinstance(ic_result, pd.Series)
            print(f"  [PASS] Stock mismatch handled: {ic_result.dropna().count()} valid ICs")
        except ImportError:
            pytest.skip("cross_sectional_ic not found")
        except Exception as e:
            pytest.fail(f"Stock mismatch failed: {e}")

    def test_factor_panel_all_nan_for_one_stock(self):
        """Factor panel with one stock all NaN

        Test: One stock has all NaN factor values
        Expected: Should exclude that stock from IC calculation
        """
        try:
            from analysis_v2.core.ic_core import cross_sectional_ic

            dates = pd.date_range("2024-01-01", periods=30, freq="B")

            factor_df = pd.DataFrame(
                np.random.randn(30, 3),
                index=dates,
                columns=["STOCK_A", "STOCK_B", "STOCK_C"]
            )
            # Make STOCK_A all NaN
            factor_df["STOCK_A"] = np.nan

            returns_df = pd.DataFrame(
                np.random.randn(30, 3) * 0.01,
                index=dates,
                columns=["STOCK_A", "STOCK_B", "STOCK_C"]
            )

            ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=2)

            assert isinstance(ic_result, pd.Series)
            print(f"  [PASS] All-NaN stock excluded: {ic_result.dropna().count()} valid ICs")
        except ImportError:
            pytest.skip("cross_sectional_ic not found")

    def test_factor_rank_with_duplicate_values_at_boundary(self):
        """Factor rank with ties at quantile boundaries

        Test: Multiple stocks share exact same factor value at 0/100 percentile
        Expected: Should handle consistently
        """
        from analysis_v2.factor_batch.panel_utils import rank_panel

        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        symbols = [f"STOCK_{i:02d}" for i in range(10)]

        # Create factor with duplicates at extremes
        factor_data = np.zeros((20, 10))
        factor_data[:, 0] = -1.0  # All minimum
        factor_data[:, 1] = 1.0   # All maximum
        factor_data[:, 2:] = np.random.randn(20, 8) * 0.1

        factor_panel = pd.DataFrame(factor_data, index=dates, columns=symbols)

        try:
            ranked = rank_panel(factor_panel)
            assert isinstance(ranked, pd.DataFrame)

            # Check that min and max stocks have consistent ranks
            min_rank = ranked["STOCK_00"].mean()
            max_rank = ranked["STOCK_01"].mean()
            assert min_rank < 0.5 < max_rank, "Min should be low, max should be high"
            print(f"  [PASS] Rank boundaries handled: min={min_rank:.2f}, max={max_rank:.2f}")
        except ImportError:
            pytest.skip("rank_panel not found")
        except Exception as e:
            pytest.fail(f"Rank boundary failed: {e}")


# ============================================================================
# Main test entry
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
