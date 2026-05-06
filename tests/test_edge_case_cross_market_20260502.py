"""Edge case tests targeting cross-market price scale sensitivity.

Angle: 跨市场 — 不同价格区间的股票 (1元股 vs 1000元股 vs 1000000元股)

  This test verifies that signals and risk calculations are scale-invariant
  where they should be, and correctly handle absolute price scales where needed.

  Key issues to test:
  1. BollingerBreakoutSignal strength is (price - upper)/upper → should be scale-invariant
  2. ATR stop loss uses absolute price → should scale with price level
  3. Volatility calculations (returns-based) should be scale-invariant
  4. Signals using percentage changes should behave identically across price scales
  5. Potential numerical issues with very high prices (1e6) or very low prices (0.01)

  Real scenarios:
  - A-shares (0.01-1000 yuan)
  - US stocks ($0.01-$100,000+)
  - Cryptocurrencies ($0.0001-$100,000+)
  - Different share classes with different price levels

Run with:
    python -m pytest tests/test_edge_case_cross_market_20260502.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ==============================================================================
# Test 1: 不同价格水平下的布林带突破信号 (Scale Invariance Check)
#
#  BollingerBreakoutSignal strength = (close - upper)/upper.
#  This should be identical for a 10x scaled price series, since
#  (10c - 10u)/10u = (c - u)/u.
# ==============================================================================

class TestCrossMarketScaleInvariance:
    """Verify that signals/factors are scale-invariant where appropriate."""

    @staticmethod
    def _generate_ohlcv(base_price: float, n: int = 60, seed: int = 42) -> pd.DataFrame:
        """Generate OHLCV data with a given base price level."""
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        np.random.seed(seed)
        returns = np.random.randn(n) * 0.02  # 2% daily returns
        close = base_price * np.cumprod(1 + returns)
        return pd.DataFrame({
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        }, index=dates)

    def test_bollinger_breakout_scale_invariance(self):
        """BollingerBreakoutSignal strength should be scale-invariant.

        Scaling all prices by a factor should produce identical
        signal strengths and trigger timings.
        """
        from analysis_v2.signals.breakthrough import BollingerBreakoutSignal
        from unittest.mock import MagicMock

        # Generate data at 3 different price levels (10x scaling each)
        df1 = self._generate_ohlcv(base_price=10.0, n=60)  # 10元股
        df2 = self._generate_ohlcv(base_price=100.0, n=60)  # 100元股
        df3 = self._generate_ohlcv(base_price=1000.0, n=60)  # 1000元股

        # Test all 3 price levels
        results = []
        for df in [df1, df2, df3]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            signal = BollingerBreakoutSignal(window=20, num_std=2.0, data_source=mock_ds)
            result = signal.detect("SYM001")
            results.append(result)

        # All 3 results should have the same signals with the same strengths
        res1, res2, res3 = results
        assert len(res1) == len(res2) == len(res3)
        if len(res1) > 0:
            # Strengths should be equal (up to floating point precision)
            pd.testing.assert_series_equal(
                res1["strength"].reset_index(drop=True),
                res2["strength"].reset_index(drop=True),
                rtol=1e-9, atol=1e-12,
                check_names=False,
            )
            pd.testing.assert_series_equal(
                res1["strength"].reset_index(drop=True),
                res3["strength"].reset_index(drop=True),
                rtol=1e-9, atol=1e-12,
                check_names=False,
            )

    def test_atr_stop_loss_scales_with_price(self):
        """ATR stop loss should scale linearly with price level.

        compute_atr_stop_loss_from_prices uses:
            stop_loss_price = current_price - multiplier * atr_value
        Since ATR scales with price, the stop loss should also scale.
        """
        from analysis_v2.backtesting.risk_volatility import compute_atr_stop_loss_from_prices

        # Generate data at 3 price levels
        df1 = self._generate_ohlcv(base_price=10.0, n=60)
        df2 = self._generate_ohlcv(base_price=100.0, n=60)
        df3 = self._generate_ohlcv(base_price=1000.0, n=60)

        res1 = compute_atr_stop_loss_from_prices(df1["close"], df1["high"], df1["low"], multiplier=2.0, window=14)
        res2 = compute_atr_stop_loss_from_prices(df2["close"], df2["high"], df2["low"], multiplier=2.0, window=14)
        res3 = compute_atr_stop_loss_from_prices(df3["close"], df3["high"], df3["low"], multiplier=2.0, window=14)

        # Stop loss prices should scale by 10x
        np.testing.assert_allclose(res2["stop_loss_price"], res1["stop_loss_price"] * 10.0, rtol=1e-3)
        np.testing.assert_allclose(res3["stop_loss_price"], res2["stop_loss_price"] * 10.0, rtol=1e-3)

    def test_volatility_calculation_scale_invariance(self):
        """Volatility (returns-based) should be scale-invariant.

        compute_volatility_from_prices uses percentage returns,
        so scaling prices should not change volatility.
        """
        from analysis_v2.backtesting.risk_volatility import compute_volatility_from_prices

        # Generate data at 3 price levels
        df1 = self._generate_ohlcv(base_price=10.0, n=60)
        df2 = self._generate_ohlcv(base_price=100.0, n=60)
        df3 = self._generate_ohlcv(base_price=1000.0, n=60)

        res1 = compute_volatility_from_prices(df1["close"], df1["high"], df1["low"], window=20, annualize=True)
        res2 = compute_volatility_from_prices(df2["close"], df2["high"], df2["low"], window=20, annualize=True)
        res3 = compute_volatility_from_prices(df3["close"], df3["high"], df3["low"], window=20, annualize=True)

        # Volatility should be identical across price levels
        np.testing.assert_allclose(res1["volatility"], res2["volatility"], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(res1["volatility"], res3["volatility"], rtol=1e-9, atol=1e-12)


# ==============================================================================
# Test 2: 极端价格水平 (Very Low/Very High Prices)
#
#  Test numerical stability with:
#  - Very low prices (0.01 yuan, near tick size)
#  - Very high prices (1e6 yuan, potential floating point issues)
# ==============================================================================

class TestExtremePriceLevels:
    """Test signals/factors at very low and very high price levels."""

    @staticmethod
    def _generate_extreme_ohlcv(base_price: float, n: int = 60, seed: int = 42) -> pd.DataFrame:
        """Generate OHLCV at extreme price levels."""
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        np.random.seed(seed)
        returns = np.random.randn(n) * 0.01  # 1% daily returns
        close = base_price * np.cumprod(1 + returns)
        return pd.DataFrame({
            "open": close * 0.998,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        }, index=dates)

    def test_very_low_price_stability(self):
        """Test signals/factors with very low prices (0.01 yuan).

        Check for:
        - No division by tiny numbers
        - No numerical instability with small price movements
        - No KeyErrors or unexpected exceptions
        """
        from analysis_v2.signals.breakthrough import (
            BollingerBreakoutSignal, BreakoutSignal, HighLowSignal
        )
        from analysis_v2.backtesting.risk_volatility import (
            compute_volatility_from_prices, compute_atr_stop_loss_from_prices
        )
        from unittest.mock import MagicMock

        df = self._generate_extreme_ohlcv(base_price=0.01, n=60)

        # Test all breakthrough signals
        signals = [
            BollingerBreakoutSignal(window=20, data_source=MagicMock()),
            BreakoutSignal(window=20, data_source=MagicMock()),
            HighLowSignal(window=20, data_source=MagicMock()),
        ]

        for signal in signals:
            signal.data_source.get_stock_daily.return_value = df
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)

        # Test risk calculations
        vol_res = compute_volatility_from_prices(df["close"], df["high"], df["low"])
        atr_res = compute_atr_stop_loss_from_prices(df["close"], df["high"], df["low"])
        assert not np.isnan(vol_res["volatility"])
        assert not np.isnan(atr_res["stop_loss_price"])

    def test_very_high_price_stability(self):
        """Test signals/factors with very high prices (1e6 yuan).

        Check for:
        - No floating point overflow
        - No precision loss with large numbers
        - No KeyErrors or unexpected exceptions
        """
        from analysis_v2.signals.breakthrough import (
            BollingerBreakoutSignal, BreakoutSignal, HighLowSignal
        )
        from analysis_v2.backtesting.risk_volatility import (
            compute_volatility_from_prices, compute_atr_stop_loss_from_prices
        )
        from unittest.mock import MagicMock

        df = self._generate_extreme_ohlcv(base_price=1e6, n=60)

        # Test all breakthrough signals
        signals = [
            BollingerBreakoutSignal(window=20, data_source=MagicMock()),
            BreakoutSignal(window=20, data_source=MagicMock()),
            HighLowSignal(window=20, data_source=MagicMock()),
        ]

        for signal in signals:
            signal.data_source.get_stock_daily.return_value = df
            result = signal.detect("SYM001")
            assert isinstance(result, pd.DataFrame)

        # Test risk calculations
        vol_res = compute_volatility_from_prices(df["close"], df["high"], df["low"])
        atr_res = compute_atr_stop_loss_from_prices(df["close"], df["high"], df["low"])
        assert not np.isnan(vol_res["volatility"])
        assert not np.isnan(atr_res["stop_loss_price"])


# ==============================================================================
# Test 3: 价格突变 (Price Jumps Across Scales)
#
#  Test what happens when a stock's price suddenly jumps 100x (e.g., split reverse).
#  This tests:
#  - ATR calculations (sensitive to absolute price changes)
#  - Volatility calculations (uses returns, so should handle it)
#  - Signal trigger logic (e.g., is a 100x jump considered a breakout?)
# ==============================================================================

class TestPriceJumpAcrossScales:
    """Test behavior when price suddenly jumps by a large factor."""

    @staticmethod
    def _generate_price_jump_ohlcv() -> pd.DataFrame:
        """Generate OHLCV with a 100x price jump on day 30."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        np.random.seed(42)
        # First 30 days: $10 base price
        returns1 = np.random.randn(30) * 0.02
        close1 = 10.0 * np.cumprod(1 + returns1)
        # Next 30 days: $1000 base price (100x jump)
        returns2 = np.random.randn(30) * 0.02
        close2 = close1[-1] * 100 * np.cumprod(1 + returns2)
        close = pd.concat([pd.Series(close1), pd.Series(close2)], ignore_index=True)
        return pd.DataFrame({
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.abs(np.random.randn(60)) * 1e6 + 1e4,
        }, index=dates)

    def test_price_jump_breakout_detection(self):
        """BreakoutSignal should detect the price jump as a breakout."""
        from analysis_v2.signals.breakthrough import BreakoutSignal
        from unittest.mock import MagicMock

        df = self._generate_price_jump_ohlcv()
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = BreakoutSignal(window=20, data_source=mock_ds)
        result = signal.detect("SYM001")

        # There should be a breakout on the day of the jump (day 30)
        jump_date = df.index[30]
        assert jump_date in result["date"].values, "Price jump should trigger a breakout"

    def test_price_jump_atr_behavior(self):
        """ATR should increase dramatically after a price jump."""
        from analysis_v2.backtesting.risk_volatility import compute_atr_stop_loss_from_prices
        from analysis_v2.indicators import atr

        df = self._generate_price_jump_ohlcv()
        atr_series = atr(df["high"], df["low"], df["close"], window=14)

        # ATR before the jump (day 29)
        atr_before = atr_series.iloc[29]
        # ATR after the jump (day 35)
        atr_after = atr_series.iloc[35]

        # ATR should be much larger after the jump
        assert atr_after > atr_before * 10, "ATR should increase after 100x price jump"
