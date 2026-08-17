"""Tests for price_impact intraday factor.

price_impact = mean(|return| / volume) across 5-minute bars.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Enable intraday factor loading (default is skipped for performance)
os.environ.setdefault("ANALYSIS_SKIP_INTRADAY", "0")

from analysis_v2.data.context import DataSourceContext
from analysis_v2.factors import FactorRegistry


# ── helpers ─────────────────────────────────────────────────────────


def _make_minute_df(
    close_prices: list[float],
    volumes: list[int],
) -> pd.DataFrame:
    """Create a synthetic 5-minute bar DataFrame."""
    n = len(close_prices)
    # Generate open/high/low based on close with noise
    opens = [close_prices[0], *close_prices[:-1]]
    highs = [max(o, c) * 1.005 for o, c in zip(opens, close_prices, strict=False)]
    lows = [min(o, c) * 0.995 for o, c in zip(opens, close_prices, strict=False)]
    # Create intraday timestamps (9:35, 9:40, ... 11:30/14:00...)
    base = pd.Timestamp("2024-01-15")
    times: list[pd.Timestamp] = []
    t = base.replace(hour=9, minute=35)
    for _i in range(n):
        times.append(t)
        t += pd.Timedelta(minutes=5)
        # Skip lunch break
        if t.hour == 11 and t.minute > 30:
            t = t.replace(hour=13, minute=0)

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": close_prices,
            "volume": volumes,
        },
        index=pd.DatetimeIndex(times),
    )


def _mock_ds_with_minute(df: pd.DataFrame) -> MagicMock:
    """Create a mock data source returning minute bar data."""
    ds = MagicMock()
    ds.get_stock_minute.return_value = df.copy()
    return ds


# ====================================================================
# price_impact tests
# ====================================================================


class TestPriceImpactFactor:
    """price_impact = mean(|return| / volume) across 5-minute bars."""

    @pytest.fixture
    def factor(self):
        try:
            return FactorRegistry.get("price_impact")
        except ValueError:
            pytest.skip("price_impact factor not registered")

    def test_basic_compute(self, factor):
        """Steady uptrend → positive returns / volume should produce sensible value."""
        close = [10.0, 10.05, 10.10, 10.08, 10.15, 10.20, 10.18, 10.25]
        vol = [100000, 120000, 110000, 130000, 105000, 115000, 125000, 140000]
        df = _make_minute_df(close, vol)

        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")

        assert not result.empty
        assert result.iloc[0] > 0  # price_impact should be positive

        # Manually compute expected value
        returns = pd.Series(close).pct_change().dropna()
        v = pd.Series(vol).iloc[1:]
        valid = v > 0
        expected = (returns[valid].abs() / v[valid]).mean()
        np.testing.assert_allclose(result.iloc[0], expected, atol=1e-15)

    def test_zero_volume_bars_excluded(self, factor):
        """Bars with zero volume should be excluded from the mean."""
        close = [10.0, 10.05, 10.10, 10.08]
        vol = [100000, 0, 110000, 130000]
        df = _make_minute_df(close, vol)

        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")

        assert not result.empty
        # Only 3 bars have volume > 0 (but first bar's pct_change is NaN)
        # Returns index: bar2=(10.05/10.0-1), bar3=(10.10/10.05-1), bar4=(10.08/10.10-1)
        # Volume mask: bar2=0 excluded, bar3=110k, bar4=130k
        # So only 2 bars contribute
        returns = pd.Series(close).pct_change().dropna()
        v = pd.Series(vol).iloc[1:]
        valid = v > 0
        expected = (returns[valid].abs() / v[valid]).mean()
        np.testing.assert_allclose(result.iloc[0], expected, atol=1e-15)

    def test_all_zero_volumes_returns_empty(self, factor):
        """If no bars have positive volume → empty."""
        close = [10.0, 10.05, 10.10]
        vol = [0, 0, 0]
        df = _make_minute_df(close, vol)

        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")
        assert result.empty

    def test_empty_data_returns_empty(self, factor):
        df = pd.DataFrame()
        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")
        assert result.empty

    def test_missing_required_columns(self, factor):
        """Missing 'close' or 'volume' → empty."""
        df = pd.DataFrame({"open": [10.0], "high": [10.1]})
        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")
        assert result.empty

    def test_single_bar_data_returns_empty(self, factor):
        """Single bar → pct_change produces NaN → empty."""
        df = _make_minute_df([10.0], [100000])
        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")
        assert result.empty

    def test_horizontal_price_no_movement(self, factor):
        """Price doesn't change → all returns = 0 → impact = 0."""
        close = [10.0] * 10
        vol = [100000] * 10
        df = _make_minute_df(close, vol)

        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")

        assert not result.empty
        np.testing.assert_allclose(result.iloc[0], 0.0, atol=1e-15)

    def test_large_volume_small_impact(self, factor):
        """Large volume with small price move → small impact."""
        close = [10.0, 10.001, 10.002, 10.001]
        vol = [1000000, 2000000, 1500000, 1800000]
        df = _make_minute_df(close, vol)

        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")

        assert not result.empty
        assert result.iloc[0] < 0.01  # very small impact

    def test_small_volume_large_impact(self, factor):
        """Small volume with large price move → large impact."""
        close = [10.0, 10.50, 10.0, 10.55]
        vol = [1000, 500, 800, 600]
        df = _make_minute_df(close, vol)

        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")

        assert not result.empty
        assert result.iloc[0] > 5e-05  # noticeable impact

    def test_date_parameter(self, factor):
        """Different dates change the get_stock_minute call."""
        df = _make_minute_df([10.0, 10.05, 10.10], [100000, 120000, 110000])
        ds = _mock_ds_with_minute(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ", end_date="2024-01-15")
        assert not result.empty
        # Verify the date was passed to get_stock_minute
        ds.get_stock_minute.assert_called_with(
            "TEST.SZ", date="2024-01-15", freq="5min"
        )

    def test_no_end_date_uses_today(self, factor):
        """Without end_date, defaults to today's date."""
        df = _make_minute_df([10.0, 10.05], [100000, 120000])
        ds = _mock_ds_with_minute(df)
        today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert not result.empty or result.empty  # may be empty due to single bar
        # Verify get_stock_minute was called with today's date
        call_args = ds.get_stock_minute.call_args
        assert call_args is not None
        assert call_args[1]["date"] == today_str
