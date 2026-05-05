"""
Edge case tests from 2026-05-02: Signals and Drawdown
Focus on:
- Index anomalies (non-datetime index for drawdown)
- Extreme values (all volume=0 for volume breakout)
- Missing data (missing high/low columns for breakout)
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock

try:
    from alt_data_pipeline.risk.drawdown import compute_max_drawdown, compute_recovery_time
    from alt_data_pipeline.signals.breakthrough import VolumeBreakoutSignal, BreakoutSignal
    from alt_data_pipeline.data.abstract_data_source import AbstractDataSource
    HAS_ALT_PIPELINE = True
except ImportError:
    HAS_ALT_PIPELINE = False


@pytest.mark.skipif(not HAS_ALT_PIPELINE, reason="alt_data_pipeline not available")
class TestEdgeCaseDrawdownIndexAnomaly:
    """Test drawdown functions with non-datetime index (index anomaly)"""

    def test_compute_max_drawdown_integer_index(self):
        """Test compute_max_drawdown with integer (non-DatetimeIndex) index"""
        prices = pd.Series(
            [100, 105, 110, 100, 95, 100, 115],
            index=[1001, 1002, 1003, 1004, 1005, 1006, 1007]
        )

        result = compute_max_drawdown(prices)

        assert isinstance(result, dict)
        assert "max_drawdown" in result
        assert "start_date" in result
        assert "end_date" in result
        assert "recovery_days" in result
        assert result["max_drawdown"] > 0
        # start_date/end_date should preserve the input index type
        assert isinstance(result["start_date"], (int, np.integer))
        assert isinstance(result["end_date"], (int, np.integer))

    def test_compute_recovery_time_integer_index(self):
        """Test compute_recovery_time with integer (non-DatetimeIndex) index"""
        prices = pd.Series(
            [100, 105, 110, 100, 95, 100, 115],
            index=[1001, 1002, 1003, 1004, 1005, 1006, 1007]
        )

        result = compute_recovery_time(prices)

        assert isinstance(result, dict)
        assert "max_recovery_days" in result
        assert "current_recovery_days" in result
        assert "in_drawdown" in result


@pytest.mark.skipif(not HAS_ALT_PIPELINE, reason="alt_data_pipeline not available")
class TestEdgeCaseVolumeBreakoutExtremeValues:
    """Test VolumeBreakoutSignal with all volume = 0 (extreme values)"""

    def test_volume_breakout_all_zero_volume(self):
        """Test VolumeBreakoutSignal when all volume values are zero"""
        mock_ds = Mock(spec=AbstractDataSource)

        df = pd.DataFrame({
            "open": [10, 11, 12, 13, 14],
            "high": [11, 12, 13, 14, 15],
            "low": [9, 10, 11, 12, 13],
            "close": [10, 11, 12, 13, 14],
            "volume": [0, 0, 0, 0, 0]
        }, index=pd.date_range("2025-01-01", periods=5))

        mock_ds.get_stock_daily.return_value = df

        signal = VolumeBreakoutSignal(window=3, data_source=mock_ds)
        result = signal.detect("000001.SZ")

        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert len(result) == 0
        # Verify volumes are not inf
        assert not np.any(np.isinf(df["volume"]))


@pytest.mark.skipif(not HAS_ALT_PIPELINE, reason="alt_data_pipeline not available")
class TestEdgeCaseBreakoutDataMissingColumns:
    """Test BreakoutSignal with missing columns (data missing)"""

    def test_breakout_missing_high_low_columns(self):
        """Test BreakoutSignal when 'high' and 'low' columns are missing"""
        mock_ds = Mock(spec=AbstractDataSource)

        df = pd.DataFrame({
            "open": [10, 11, 12, 13, 14],
            "close": [10, 11, 12, 13, 14],
            "volume": [1000, 2000, 3000, 4000, 5000]
        }, index=pd.date_range("2025-01-01", periods=5))

        mock_ds.get_stock_daily.return_value = df

        signal = BreakoutSignal(window=3, data_source=mock_ds)

        with pytest.raises((KeyError, ValueError)):
            signal.detect("000001.SZ")
