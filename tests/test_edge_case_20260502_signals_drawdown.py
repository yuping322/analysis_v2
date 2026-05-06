"""
Edge Case Tests - 空数据/极小数据、索引异常、数据缺失

测试角度选择:
    1. 空数据/极小数据 - 0行、1行、2行数据输入
    2. 索引异常 - 非日期索引、重复索引、乱序索引
    3. 数据缺失 - 部分列缺失、部分数据缺失

测试目标:
    - risk/drawdown.py 模块（此前无测试）
    - signals/divergence.py 模块（此前无测试）

运行方式:
    python -m pytest tests/test_edge_case_20260502_signals_drawdown.py -v
"""
import sys
from unittest.mock import MagicMock, patch

# Mock heavy dependencies
heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: 空数据/极小数据 - 0行、1行、2行数据输入
#
# 测试模块在极小数据量下的行为
# ═══════════════════════════════════════════════════════════════════════════════

class TestEmptyAndTinyData:
    """Test drawdown and divergence modules with empty/tiny data."""

    # --- Drawdown module tests ---

    def test_compute_drawdown_empty_series(self):
        """Test compute_drawdown with empty Series."""
        from analysis_v2.backtesting.risk_drawdown import compute_drawdown

        empty_series = pd.Series(dtype='float64')
        result = compute_drawdown(empty_series)

        assert isinstance(result, pd.Series)
        assert len(result) == 0

    def test_compute_drawdown_single_element(self):
        """Test compute_drawdown with single element."""
        from analysis_v2.backtesting.risk_drawdown import compute_drawdown

        single_elem = pd.Series([100.0], index=[pd.Timestamp('2024-01-01')])
        result = compute_drawdown(single_elem)

        assert isinstance(result, pd.Series)
        assert len(result) == 1
        assert result.iloc[0] == 0.0

    def test_compute_drawdown_two_elements(self):
        """Test compute_drawdown with two elements."""
        from analysis_v2.backtesting.risk_drawdown import compute_drawdown

        two_elems = pd.Series([100.0, 90.0], index=pd.date_range('2024-01-01', periods=2))
        result = compute_drawdown(two_elems)

        assert isinstance(result, pd.Series)
        assert len(result) == 2
        assert result.iloc[0] == 0.0
        assert result.iloc[1] == pytest.approx(0.1)

    def test_compute_max_drawdown_empty(self):
        """Test compute_max_drawdown with empty Series."""
        from analysis_v2.backtesting.risk_drawdown import compute_max_drawdown

        empty_series = pd.Series(dtype='float64')
        result = compute_max_drawdown(empty_series)

        assert isinstance(result, dict)
        assert result['max_drawdown'] == 0.0
        assert result['start_date'] is None
        assert result['end_date'] is None
        assert result['recovery_days'] == 0

    # --- Divergence module tests ---

    def test_find_local_extrema_empty(self):
        """Test _find_local_extrema with empty Series."""
        from analysis_v2.signals.divergence import _find_local_extrema

        empty_series = pd.Series(dtype='float64')
        highs, lows = _find_local_extrema(empty_series)

        assert isinstance(highs, pd.Series)
        assert isinstance(lows, pd.Series)
        assert len(highs) == 0
        assert len(lows) == 0

    def test_find_local_extrema_single_element(self):
        """Test _find_local_extrema with single element."""
        from analysis_v2.signals.divergence import _find_local_extrema

        single_elem = pd.Series([100.0], index=[pd.Timestamp('2024-01-01')])
        highs, lows = _find_local_extrema(single_elem)

        assert not highs.any()
        assert not lows.any()

    def test_rsi_divergence_signal_empty_data(self):
        """Test RSIDivergenceSignal with empty data."""
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()

        signal = RSIDivergenceSignal(data_source=mock_ds)
        result = signal.detect("TEST_SYMBOL")

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
        assert list(result.columns) == ['date', 'type', 'direction', 'strength', 'metadata']


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 索引异常 - 非日期索引、重复索引、乱序索引
#
# 测试模块在异常索引下的行为
# ═══════════════════════════════════════════════════════════════════════════════

class TestIndexAnomalies:
    """Test drawdown and divergence modules with index anomalies."""

    # --- Drawdown module tests ---

    def test_compute_max_drawdown_integer_index(self):
        """Test compute_max_drawdown with integer index (non-datetime)."""
        from analysis_v2.backtesting.risk_drawdown import compute_max_drawdown

        # Integer index instead of datetime
        prices = pd.Series([100, 110, 105, 95, 100], index=[0, 1, 2, 3, 4])
        result = compute_max_drawdown(prices)

        assert isinstance(result, dict)
        assert result['max_drawdown'] == pytest.approx(0.1363636)  # (110-95)/110
        assert result['start_date'] == 1
        assert result['end_date'] == 3
        assert result['recovery_days'] == 1  # 4-3

    def test_compute_max_drawdown_duplicate_index(self):
        """Test compute_max_drawdown with duplicate index."""
        from analysis_v2.backtesting.risk_drawdown import compute_max_drawdown

        # Duplicate index values
        prices = pd.Series(
            [100, 110, 105, 95, 100],
            index=[
                pd.Timestamp('2024-01-01'),
                pd.Timestamp('2024-01-02'),
                pd.Timestamp('2024-01-02'),  # Duplicate
                pd.Timestamp('2024-01-03'),
                pd.Timestamp('2024-01-04')
            ]
        )

        # Should handle or raise reasonable error
        try:
            result = compute_max_drawdown(prices)
            assert isinstance(result, dict)
        except Exception as e:
            assert isinstance(e, (KeyError, ValueError))

    def test_compute_recovery_time_non_datetime_index(self):
        """Test compute_recovery_time with non-datetime index."""
        from analysis_v2.backtesting.risk_drawdown import compute_recovery_time

        prices = pd.Series([100, 90, 85, 90, 95], index=[100, 101, 102, 103, 104])
        result = compute_recovery_time(prices)

        assert isinstance(result, dict)
        assert 'max_recovery_days' in result
        assert 'current_recovery_days' in result
        assert 'in_drawdown' in result

    # --- Divergence module tests ---

    def test_find_local_extrema_non_datetime_index(self):
        """Test _find_local_extrema with non-datetime index."""
        from analysis_v2.signals.divergence import _find_local_extrema

        series = pd.Series([10, 20, 15, 25, 20, 30], index=[1, 2, 3, 4, 5, 6])
        highs, lows = _find_local_extrema(series, window=3)

        assert isinstance(highs, pd.Series)
        assert isinstance(lows, pd.Series)

    def test_rsi_divergence_signal_non_datetime_data(self):
        """Test RSIDivergenceSignal with data that has non-datetime index."""
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [105, 106, 107],
            'low': [95, 96, 97],
            'close': [102, 103, 104],
            'volume': [100000, 200000, 300000],
        }, index=[0, 1, 2])  # Integer index

        signal = RSIDivergenceSignal(data_source=mock_ds)
        result = signal.detect("TEST_SYMBOL")

        assert isinstance(result, pd.DataFrame)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 数据缺失 - 部分列缺失、部分数据缺失
#
# 测试模块在数据缺失情况下的行为
# ═══════════════════════════════════════════════════════════════════════════════

class TestMissingData:
    """Test drawdown and divergence modules with missing data."""

    # --- Drawdown module tests ---

    def test_compute_drawdown_with_nans(self):
        """Test compute_drawdown with NaN values in price series."""
        from analysis_v2.backtesting.risk_drawdown import compute_drawdown

        prices = pd.Series([100, np.nan, 105, 95, np.nan, 100], index=pd.date_range('2024-01-01', periods=6))
        result = compute_drawdown(prices)

        assert isinstance(result, pd.Series)
        assert len(result) == 6
        # NaN in input should lead to NaN in output
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[4])

    def test_compute_max_drawdown_with_many_nans(self):
        """Test compute_max_drawdown with many NaN values."""
        from analysis_v2.backtesting.risk_drawdown import compute_max_drawdown

        prices = pd.Series([np.nan, np.nan, 100, np.nan, np.nan], index=pd.date_range('2024-01-01', periods=5))
        result = compute_max_drawdown(prices)

        assert isinstance(result, dict)

    def test_monitor_drawdown_from_prices_all_nan(self):
        """Test monitor_drawdown_from_prices with all NaN prices."""
        from analysis_v2.backtesting.risk_drawdown import monitor_drawdown_from_prices

        prices = pd.Series([np.nan, np.nan, np.nan], index=pd.date_range('2024-01-01', periods=3))
        result = monitor_drawdown_from_prices(prices)

        assert isinstance(result, dict)
        assert pd.isna(result['current_drawdown'])
        assert pd.isna(result['max_drawdown'])

    # --- Divergence module tests ---

    def test_find_local_extrema_with_nans(self):
        """Test _find_local_extrema with NaN values in series."""
        from analysis_v2.signals.divergence import _find_local_extrema

        series = pd.Series([10, np.nan, 15, 20, np.nan, 25], index=pd.date_range('2024-01-01', periods=6))
        highs, lows = _find_local_extrema(series, window=3)

        assert isinstance(highs, pd.Series)
        assert isinstance(lows, pd.Series)

    def test_rsi_divergence_signal_with_nans(self):
        """Test RSIDivergenceSignal with NaN values in data."""
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100, np.nan, 102],
            'high': [105, 106, np.nan],
            'low': [95, np.nan, 97],
            'close': [102, 103, np.nan],
            'volume': [100000, np.nan, 300000],
        }, index=pd.date_range('2024-01-01', periods=3))

        signal = RSIDivergenceSignal(data_source=mock_ds)
        result = signal.detect("TEST_SYMBOL")

        assert isinstance(result, pd.DataFrame)

    def test_macd_divergence_signal_missing_columns(self):
        """Test MACDDivergenceSignal with missing columns in data."""
        from analysis_v2.signals.divergence import MACDDivergenceSignal

        mock_ds = MagicMock()
        # Missing 'volume' column
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [105, 106, 107],
            'low': [95, 96, 97],
            'close': [102, 103, 104],
        }, index=pd.date_range('2024-01-01', periods=3))

        signal = MACDDivergenceSignal(data_source=mock_ds)

        # Should either handle or raise reasonable error
        try:
            result = signal.detect("TEST_SYMBOL")
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            assert isinstance(e, (KeyError, ValueError))
