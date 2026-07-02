"""
Edge case tests - FINAL suite 20260529 (novel angles, not covered before)

Previous suites covered:
  - factors/expression: div-by-zero, inf propagation, NaN chain
  - AdversarialValidator: empty panels, single date, zero variance IC
  - AntiOverfitDetector: insufficient data, constant IC
  - CapacityAnalysis: zero turnover, missing columns
  - FactorScorer: zero thresholds, NaN inputs
  - rebuild_round_trips: short-only, mixed long/short
  - ic_stability: basic rolling IC, autocorrelation

THIS SUITE (20260529_final) covers THREE NEW angles:
  1. quality_gate.quantize_factor: zero_aware with all-positive/all-negative data
  2. sparse_signal: extreme holding_days (0, 1, huge value)
  3. ic_stability: rolling_ic_ir with extreme window (0, 1, > data length)

Run with: python -m pytest tests/test_edge_case_20260529_final.py -v

Test Results:
  [to be filled after running]
"""

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 1: quality_gate.quantize_factor Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestQuantizeFactorEdgeCases:
    """Test quantize_factor with adversarial input patterns."""

    def test_zero_aware_all_positive_data(self):
        """
        zero_aware=True with all positive values.
        
        BUG: zero_aware splits into pos/neg halves. If all positive, 
        neg_count=0, pos_count=N. Should still work but code may crash.
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C", "D", "E"]

        # All positive data
        np.random.seed(42)
        factor_data = pd.DataFrame(
            np.abs(np.random.randn(10, 5)) + 0.1,  # All > 0
            index=dates,
            columns=symbols
        )

        # zero_aware=True with all positive
        result = quantize_factor(
            factor_data, 
            quantiles=5, 
            zero_aware=True
        )

        # Should return valid quantiles 1-5, not crash
        assert result.shape == factor_data.shape
        assert result.notna().any().any(), "Should have some valid quantiles"
        assert result.min().min() >= 1, f"Min quantile should be >= 1, got {result.min().min()}"
        assert result.max().max() <= 5, f"Max quantile should be <= 5, got {result.max().max()}"

    def test_zero_aware_all_negative_data(self):
        """
        zero_aware=True with all negative values.
        
        BUG: Similar to above, pos_count=0, neg_count=N.
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C", "D", "E"]

        # All negative data
        np.random.seed(42)
        factor_data = pd.DataFrame(
            -np.abs(np.random.randn(10, 5)) - 0.1,  # All < 0
            index=dates,
            columns=symbols
        )

        result = quantize_factor(
            factor_data,
            quantiles=5,
            zero_aware=True
        )

        assert result.shape == factor_data.shape
        assert result.notna().any().any()
        assert result.min().min() >= 1
        assert result.max().max() <= 5

    def test_quantile_with_duplicates_extreme(self):
        """
        Factor data with massive duplicate values (same value repeated).
        
        BUG: pd.qcut with duplicates='drop' behavior may differ from expected.
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C", "D", "E"]

        # All same value across entire row
        factor_data = pd.DataFrame(
            1.0,  # Constant value
            index=dates,
            columns=symbols
        )

        result = quantize_factor(factor_data, quantiles=5)

        # All same value -> all quantiles should be same (after rank-based approach)
        # Or NaN if qcut fails
        assert result.shape == factor_data.shape
        # Vectorized approach should handle this
        assert result.notna().all().all() or result.isna().all().all(), \
            "Either all valid or all NaN is acceptable for constant data"


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 2: sparse_signal Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestSparseSignalEdgeCases:
    """Test SparseSignalGenerator with extreme holding_days."""

    def test_holding_days_zero(self):
        """
        SparseSignalGenerator with holding_days=0.
        
        BUG: holding_days=0 may cause division by zero or infinite loop
        in position tracking logic.
        """
        from analysis_v2.backtesting.sparse_signal import SparseSignalGenerator

        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        symbols = ["A", "B", "C", "D", "E"]

        # Signal mask with one entry
        signal_mask = pd.DataFrame(
            False,
            index=dates,
            columns=symbols
        )
        signal_mask.loc[dates[5], "A"] = True  # Entry at day 5

        factor_wide = pd.DataFrame(
            np.random.randn(20, 5),
            index=dates,
            columns=symbols
        )

        generator = SparseSignalGenerator(
            signal_mask=signal_mask,
            holding_days=0,  # Zero holding days!
            exit_on_new_signal=True
        )

        # Should not crash
        entries, exits = generator.generate(
            factor_wide=factor_wide,
            n_quantiles=5,
            direction="long"
        )

        assert entries.shape == factor_wide.shape
        assert exits is None or exits.shape == factor_wide.shape

    def test_holding_days_one(self):
        """
        SparseSignalGenerator with holding_days=1.
        
        Entry and exit should be adjacent days.
        """
        from analysis_v2.backtesting.sparse_signal import SparseSignalGenerator

        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        symbols = ["A", "B", "C", "D", "E"]

        signal_mask = pd.DataFrame(
            False,
            index=dates,
            columns=symbols
        )
        signal_mask.loc[dates[5], "A"] = True

        factor_wide = pd.DataFrame(
            np.random.randn(20, 5),
            index=dates,
            columns=symbols
        )

        generator = SparseSignalGenerator(
            signal_mask=signal_mask,
            holding_days=1,  # Minimum holding
            exit_on_new_signal=True
        )

        entries, exits = generator.generate(
            factor_wide=factor_wide,
            n_quantiles=5,
            direction="long"
        )

        # Should have entry at day 5
        assert entries.loc[dates[5], "A"] == True, "Should have entry at signal date"
        assert entries.shape == factor_wide.shape

    def test_holding_days_exceeds_data(self):
        """
        holding_days > total data length.
        
        BUG: May cause index out of bounds or endless loop.
        """
        from analysis_v2.backtesting.sparse_signal import SparseSignalGenerator

        dates = pd.date_range("2024-01-01", periods=10, freq="D")  # Only 10 days
        symbols = ["A", "B"]

        signal_mask = pd.DataFrame(
            False,
            index=dates,
            columns=symbols
        )
        signal_mask.loc[dates[5], "A"] = True

        factor_wide = pd.DataFrame(
            np.random.randn(10, 2),
            index=dates,
            columns=symbols
        )

        generator = SparseSignalGenerator(
            signal_mask=signal_mask,
            holding_days=1000,  # Exceeds data length!
            exit_on_new_signal=True
        )

        # Should handle gracefully
        entries, exits = generator.generate(
            factor_wide=factor_wide,
            n_quantiles=5,
            direction="long"
        )

        assert entries.shape == factor_wide.shape


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 3: ic_stability rolling_ic_ir Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestRollingICIREdgeCases:
    """Test rolling_ic_ir with extreme window parameters."""

    def test_rolling_ic_ir_window_zero(self):
        """
        rolling_ic_ir with window=0.
        
        BUG: Division by zero or invalid rolling window.
        """
        from analysis_v2.evaluation.ic_stability import rolling_ic_ir

        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        ic_series = pd.Series(np.random.randn(100) * 0.05, index=dates)

        with pytest.raises((ValueError, KeyError, Exception)):
            result = rolling_ic_ir(ic_series, window=0)
            # Should raise, but might return garbage instead

    def test_rolling_ic_ir_window_one(self):
        """
        rolling_ic_ir with window=1.
        
        Edge case: min_periods=window//2=0, rolling mean/std with single element.
        """
        from analysis_v2.evaluation.ic_stability import rolling_ic_ir

        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        ic_series = pd.Series(np.random.randn(50) * 0.05, index=dates)

        result = rolling_ic_ir(ic_series, window=1)

        # With window=1 and min_periods=0, should have results
        # But std of single element = 0, causing division by zero
        assert result is not None
        assert not result.isna().all(), "Should have some valid results"

    def test_rolling_ic_ir_window_larger_than_data(self):
        """
        rolling_ic_ir with window > data length.
        
        BUG: Should return all NaN but may crash or return wrong values.
        """
        from analysis_v2.evaluation.ic_stability import rolling_ic_ir

        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        ic_series = pd.Series(np.random.randn(20) * 0.05, index=dates)

        result = rolling_ic_ir(ic_series, window=100)  # > 20 data points

        # Should be all NaN or mostly NaN
        # Not crash
        assert result is not None
        assert isinstance(result, pd.Series)

    def test_rolling_ic_ir_all_nan_input(self):
        """
        rolling_ic_ir with all NaN IC series.
        
        Edge case: Should return all NaN without crashing.
        """
        from analysis_v2.evaluation.ic_stability import rolling_ic_ir

        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        ic_series = pd.Series(np.nan, index=dates)

        result = rolling_ic_ir(ic_series, window=20)

        # Should be all NaN, not crash
        assert result is not None
        assert result.isna().all(), "All NaN input should produce all NaN output"

    def test_rolling_ic_ir_constant_ic(self):
        """
        rolling_ic_ir with constant IC values (std=0).
        
        BUG: Division by zero when dividing by std.
        """
        from analysis_v2.evaluation.ic_stability import rolling_ic_ir

        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        ic_series = pd.Series(0.05, index=dates)  # Constant value

        # Should handle std=0 gracefully
        result = rolling_ic_ir(ic_series, window=20)

        assert result is not None
        # May be inf or NaN, but should not crash
        assert isinstance(result, pd.Series)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
