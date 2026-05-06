"""
Edge Case Tests: risk/drawdown.py 刁钻角度测试

测试角度选择:
  已有测试覆盖的角度:
  - signals/cross.py: test_edge_case_20260430, test_edge_case_20260430_v2
  - signals/divergence.py: test_edge_case_signals_20260426
  - risk/drawdown.py: 零测试覆盖 (P1 优先级)

  本次选取角度:
  1. **非唯一索引**: compute_max_drawdown 使用 prices.index.get_loc()
     当索引有重复值时抛出 ValueError
  2. **除零场景**: compute_drawdown 除以 cummax，当全零价格时 cummax=0
  3. **极端数值**: 极大/极小价格、inf/NaN 处理

运行方式:
    python -m pytest tests/test_edge_case_20260430_drawdown.py -v
"""

import sys
from unittest.mock import MagicMock

# Mock heavy dependencies
heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

sys.modules['analysis_v2.indicators.talib_wrapper'] = MagicMock(__all__=[])

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.risk_drawdown import (
    compute_drawdown,
    compute_max_drawdown,
    compute_recovery_time,
    monitor_drawdown_from_prices,
)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: Non-unique index (duplicate values in index)
#
# BUG: compute_max_drawdown uses prices.index.get_loc(end_idx) which fails
# with ValueError when index has duplicate values.
# ═══════════════════════════════════════════════════════════════════════════════

class TestDrawdownNonUniqueIndex:
    """
    Test edge case: duplicate index values in drawdown calculation.

    Bug: compute_max_drawdown calls prices.index.get_loc(end_idx) which raises
    ValueError when index has duplicate values (e.g., resampled data).
    """

    def test_duplicate_datetime_index_raises_error(self):
        """
        CRITICAL BUG: get_loc fails with non-unique DatetimeIndex.

        When a DatetimeIndex has duplicates, get_loc() raises ValueError:
        "found non-unique values in DatetimeIndex"
        """
        dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"])
        prices = pd.Series([100.0, 105.0, 95.0, 90.0], index=dates)

        # This should raise ValueError due to non-unique index
        with pytest.raises(ValueError, match="non-unique"):
            compute_max_drawdown(prices)

    def test_duplicate_integer_index_raises_error(self):
        """
        CRITICAL BUG: get_loc fails with non-unique integer index.
        """
        prices = pd.Series([100.0, 105.0, 95.0, 90.0], index=[1, 2, 2, 3])

        with pytest.raises(ValueError, match="non-unique"):
            compute_max_drawdown(prices)

    def test_duplicate_string_index_raises_error(self):
        """
        BUG: get_loc fails with non-unique string index.
        """
        prices = pd.Series([100.0, 105.0, 95.0, 90.0],
                          index=["a", "b", "b", "c"])

        with pytest.raises(ValueError, match="non-unique"):
            compute_max_drawdown(prices)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: Division by zero in drawdown calculation
#
# BUG: compute_drawdown computes (cummax - prices) / cummax
# When cummax is 0 (all prices are zero), this produces NaN.
# ═══════════════════════════════════════════════════════════════════════════════

class TestDrawdownDivisionByZero:
    """
    Test edge case: division by zero in drawdown calculation.

    Bug: compute_drawdown: (cummax - prices) / cummax
    When cummax is 0 (all prices = 0), we get 0/0 = nan.
    """

    def test_all_zero_prices_returns_nan(self):
        """
        CRITICAL BUG: All zero prices cause division by zero.

        cummax of all zeros is 0. (0 - 0) / 0 = nan
        """
        prices = pd.Series([0.0, 0.0, 0.0, 0.0])
        drawdown = compute_drawdown(prices)

        # Division by zero produces NaN values
        assert drawdown.isna().all(), \
            f"All-zero prices should produce NaN drawdown, got: {drawdown.values}"

    def test_single_zero_price_returns_nan(self):
        """
        Single zero price should also cause division by zero.
        """
        prices = pd.Series([0.0])
        drawdown = compute_drawdown(prices)

        # (0 - 0) / 0 = nan
        assert pd.isna(drawdown.iloc[0])

    def test_mixed_zero_and_positive_prices(self):
        """
        Edge case: starts at zero, then positive prices.
        """
        prices = pd.Series([0.0, 0.0, 5.0, 3.0, 7.0])
        drawdown = compute_drawdown(prices)

        # First two have cummax=0, division by zero produces nan
        assert pd.isna(drawdown.iloc[0])
        assert pd.isna(drawdown.iloc[1])


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: Extreme values handling
# ═══════════════════════════════════════════════════════════════════════════════

class TestDrawdownExtremeValues:
    """Test drawdown with extreme numerical values."""

    def test_very_large_prices(self):
        """Edge case: extremely large price values."""
        prices = pd.Series([1e10, 1.1e10, 9e9, 8e9, 1.2e10])
        drawdown = compute_drawdown(prices)

        # Should not overflow or produce inf
        assert not np.isinf(drawdown).any()
        assert (drawdown >= 0).all()

    def test_very_small_prices(self):
        """Edge case: extremely small price values."""
        prices = pd.Series([1e-10, 1.1e-10, 9e-11, 8e-11, 1.2e-10])
        drawdown = compute_drawdown(prices)

        # Should not underflow to zero or produce inf
        assert not np.isinf(drawdown).any()

    def test_infinity_in_prices(self):
        """Edge case: infinity in prices."""
        prices = pd.Series([100.0, np.inf, 50.0, 75.0])
        drawdown = compute_drawdown(prices)

        # Should handle inf without crashing
        assert not np.isinf(drawdown.iloc[0])

    def test_nan_in_prices(self):
        """Edge case: NaN in prices."""
        prices = pd.Series([100.0, np.nan, 90.0, 80.0, 95.0])
        drawdown = compute_drawdown(prices)

        # NaN should propagate
        assert pd.isna(drawdown.iloc[1])


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 4: Non-DatetimeIndex recovery calculation
# ═══════════════════════════════════════════════════════════════════════════════

class TestDrawdownNonDatetimeIndex:
    """Test drawdown functions with various index types."""

    def test_integer_index_recovery_days(self):
        """
        Edge case: recovery days calculation with integer index.

        For integer index: recovery_days = int(idx) - int(end_idx)
        """
        prices = pd.Series([100.0, 90.0, 80.0, 95.0, 110.0],
                          index=[10, 20, 30, 40, 50])
        result = compute_max_drawdown(prices)

        # Should handle integer index without error
        assert 'max_drawdown' in result
        assert 'start_date' in result
        assert 'end_date' in result
        assert 'recovery_days' in result

    def test_string_index(self):
        """Edge case: string index."""
        prices = pd.Series([100.0, 90.0, 80.0, 95.0],
                          index=['day1', 'day2', 'day3', 'day4'])
        result = compute_max_drawdown(prices)

        assert 'max_drawdown' in result
        assert result['max_drawdown'] > 0

    def test_float_index(self):
        """Edge case: float index."""
        prices = pd.Series([100.0, 90.0, 80.0, 95.0],
                          index=[0.0, 1.0, 2.0, 3.0])
        result = compute_max_drawdown(prices)

        assert 'max_drawdown' in result


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 5: Recovery time edge cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestRecoveryTimeEdgeCases:
    """Test compute_recovery_time edge cases."""

    def test_empty_prices(self):
        """Edge case: empty series."""
        prices = pd.Series([], dtype=float)
        result = compute_recovery_time(prices)

        assert result['max_recovery_days'] == 0
        assert result['current_recovery_days'] == 0
        assert result['in_drawdown'] == False

    def test_single_price(self):
        """Edge case: single price point."""
        prices = pd.Series([100.0])
        result = compute_recovery_time(prices)

        # No drawdown possible with single point
        assert result['in_drawdown'] == False

    def test_all_same_prices_no_drawdown(self):
        """Edge case: constant prices."""
        prices = pd.Series([100.0, 100.0, 100.0, 100.0])
        result = compute_recovery_time(prices)

        # All same price = no drawdown
        assert result['in_drawdown'] == False
        assert result['max_recovery_days'] == 0

    def test_zero_prices_recovery_time(self):
        """Edge case: all zero prices in recovery time."""
        prices = pd.Series([0.0, 0.0, 0.0])
        result = compute_recovery_time(prices)

        # Should handle gracefully without crashing
        assert 'max_recovery_days' in result
        assert 'current_recovery_days' in result
        assert 'in_drawdown' in result


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 6: monitor_drawdown_from_prices edge cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestMonitorDrawdownEdgeCases:
    """Test monitor_drawdown_from_prices edge cases."""

    def test_empty_prices(self):
        """Edge case: empty series."""
        result = monitor_drawdown_from_prices(pd.Series([], dtype=float))

        assert pd.isna(result['current_drawdown'])
        assert pd.isna(result['max_drawdown'])
        assert result['exceeds_threshold'] == False
        assert result['alert'] == False

    def test_nan_prices(self):
        """Edge case: all NaN prices."""
        prices = pd.Series([np.nan, np.nan, np.nan])
        result = monitor_drawdown_from_prices(prices)

        assert pd.isna(result['current_drawdown'])
        assert pd.isna(result['max_drawdown'])


# ═══════════════════════════════════════════════════════════════════════════════
# SUMMARY TEST
# ═══════════════════════════════════════════════════════════════════════════════

def test_run_summary():
    """
    This test always passes and prints a summary.
    Run with: pytest tests/test_edge_case_20260430_drawdown.py -v -s
    """
    print("\n" + "="*70)
    print("EDGE CASE TEST SUMMARY - risk/drawdown.py")
    print("="*70)
    print("Tested modules:")
    print("  1. risk/drawdown.py: compute_max_drawdown non-unique index bug")
    print("  2. risk/drawdown.py: compute_drawdown division by zero")
    print("  3. risk/drawdown.py: extreme values handling")
    print("="*70)
    assert True