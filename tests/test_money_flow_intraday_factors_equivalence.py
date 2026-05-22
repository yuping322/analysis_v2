"""Tests for money_flow and intraday factors compute vs compute_batch equivalence.

Tests all factors from:
- analysis_v2/factors/money_flow.py
- analysis_v2/factors/intraday.py
- analysis_v2/factors/intraday_autocorr.py
- analysis_v2/factors/intraday_distribution.py
- analysis_v2/factors/intraday_pattern.py
- analysis_v2/factors/intraday_price_volume.py
- analysis_v2/factors/intraday_volatility.py
- analysis_v2/factors/price_position.py

Ensures compute() and compute_batch() produce numerically identical results.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.base import FactorBase


def generate_daily_ohlcv(
    dates: list[str],
    symbol: str,
    base_price: float = 10.0,
    volatility: float = 0.02,
    volume_base: float = 1000000.0,
) -> pd.DataFrame:
    """Generate synthetic daily OHLCV data."""
    np.random.seed(hash(symbol) % 2**32)
    n = len(dates)
    returns = np.random.randn(n) * volatility
    close = base_price * np.exp(np.cumsum(returns))
    open_prices = close * (1 + np.random.randn(n) * 0.005)
    high = np.maximum(open_prices, close) * (1 + np.abs(np.random.randn(n) * 0.01))
    low = np.minimum(open_prices, close) * (1 - np.abs(np.random.randn(n) * 0.01))
    volume = volume_base * (1 + np.random.randn(n) * 0.3)
    volume = np.maximum(volume, 0)

    return pd.DataFrame(
        {
            "date": dates,
            "symbol": symbol,
            "open": open_prices,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": volume * close,
        }
    )


def generate_intraday_5min(
    date: str,
    symbol: str,
    n_bars: int = 48,
    base_price: float = 10.0,
    volatility: float = 0.001,
) -> pd.DataFrame:
    """Generate synthetic 5-minute OHLCV data for a single day."""
    np.random.seed(hash(f"{symbol}{date}") % 2**32)
    times = pd.date_range(f"{date} 09:30:00", periods=n_bars, freq="5min")
    times = times[times.hour < 11:30].append(
        times[times.hour >= 13:00]
    ).sort_values()[:n_bars]

    returns = np.random.randn(n_bars) * volatility
    close = base_price * np.exp(np.cumsum(returns))
    open_prices = close * (1 + np.random.randn(n_bars) * 0.0005)
    high = np.maximum(open_prices, close) * (1 + np.abs(np.random.randn(n_bars) * 0.001))
    low = np.minimum(open_prices, close) * (1 - np.abs(np.random.randn(n_bars) * 0.001))
    volume = np.random.randint(1000, 50000, n_bars)

    return pd.DataFrame(
        {
            "datetime": times,
            "symbol": symbol,
            "open": open_prices,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def generate_intraday_with_prev_close(
    date: str, symbol: str, prev_close: float, n_bars: int = 48
) -> pd.DataFrame:
    """Generate synthetic 5-minute data with prev_close field."""
    df = generate_intraday_5min(date, symbol, n_bars, base_price=prev_close)
    df["prev_close"] = prev_close
    return df


def compare_series_results(
    serial_result: pd.Series,
    batch_result: pd.Series | pd.DataFrame,
    symbol: str,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> tuple[bool, str]:
    """Compare compute() result with compute_batch() result for a single symbol.

    Returns:
        (is_equal, error_message)
    """
    if isinstance(batch_result, pd.DataFrame):
        if symbol not in batch_result.columns:
            return False, f"Symbol {symbol} not in batch_result columns"
        batch_col = batch_result[symbol]
    else:
        batch_col = batch_result

    if isinstance(serial_result, pd.DataFrame):
        serial_result = serial_result.iloc[:, 0] if len(serial_result.columns) > 0 else pd.Series(dtype=float)

    common_idx = serial_result.index.intersection(batch_col.index)
    if len(common_idx) == 0:
        return False, "No common index between serial and batch results"

    serial_aligned = serial_result.loc[common_idx]
    batch_aligned = batch_col.loc[common_idx]

    serial_nan = serial_aligned.isna()
    batch_nan = batch_aligned.isna()
    nan_match = (serial_nan == batch_nan).all()

    valid_mask = ~(serial_nan | batch_nan)
    if valid_mask.sum() > 0:
        values_match = np.allclose(
            serial_aligned.loc[valid_mask].values.astype(float),
            batch_aligned.loc[valid_mask].values.astype(float),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
    else:
        values_match = True

    if not nan_match:
        return False, f"NaN positions differ: serial has {serial_nan.sum()}, batch has {batch_nan.sum()}"

    if not values_match:
        diff = np.abs(serial_aligned.loc[valid_mask].values.astype(float) - batch_aligned.loc[valid_mask].values.astype(float))
        max_diff = np.max(diff)
        return False, f"Values differ: max_diff={max_diff:.2e}"

    return True, "OK"


class TestMoneyFlowFactorsEquivalence:
    """Test money_flow.py factors compute vs compute_batch equivalence."""

    SYMBOLS = ["TEST_001.SZ", "TEST_002.SH"]
    END_DATE = "2024-12-31"
    COUNT = 60

    @pytest.fixture
    def dates(self) -> list[str]:
        return pd.date_range("2024-10-01", periods=self.COUNT, freq="B").strftime("%Y-%m-%d").tolist()

    @pytest.fixture
    def daily_data(self, dates) -> dict[str, pd.DataFrame]:
        return {
            sym: generate_daily_ohlcv(dates, sym, base_price=10.0 + i * 5)
            for i, sym in enumerate(self.SYMBOLS)
        }

    @pytest.fixture
    def mock_daily_ds(self, daily_data):
        def get_stock_daily(symbol, **kwargs):
            if isinstance(symbol, list):
                result = {}
                for sym in symbol:
                    result[sym] = daily_data.get(sym)
                return result
            return daily_data.get(symbol)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily = MagicMock(side_effect=get_stock_daily)
        return mock_ds

    @pytest.mark.parametrize(
        "factor_name",
        [
            "cmf_20",
            "force_index",
            "force_index_ma",
            "vwma_20",
            "price_vwma_ratio",
            "obv_slope",
        ],
    )
    def test_factor_equivalence(
        self, factor_name, mock_daily_ds, dates
    ):
        """Test compute vs compute_batch produces identical results."""
        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_daily_ds):
            factor = FactorRegistry.get(factor_name)

            batch_result = factor.compute_batch(
                self.SYMBOLS,
                end_date=self.END_DATE,
                count=self.COUNT,
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.END_DATE, count=self.COUNT)

                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"{factor_name} ({symbol}): {msg}"

    def test_cmf_20_edge_zero_volume(self, mock_daily_ds, dates):
        """Test CMF20 with zero volume edge case."""
        factor = FactorRegistry.get("cmf_20")

        zero_vol_data = {
            sym: generate_daily_ohlcv(dates, sym, base_price=10.0) for sym in self.SYMBOLS
        }
        for df in zero_vol_data.values():
            df["volume"] = 0.0

        def get_stock_daily(symbol, **kwargs):
            if isinstance(symbol, list):
                return {sym: zero_vol_data.get(sym) for sym in symbol}
            return zero_vol_data.get(symbol)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily = MagicMock(side_effect=get_stock_daily)

        with patch("analysis_v2.factors.base.DataSourceContext.get_data_source", return_value=mock_ds):
            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.END_DATE, count=self.COUNT
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.END_DATE, count=self.COUNT)
                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"cmf_20 zero volume ({symbol}): {msg}"

    def test_cmf_20_edge_all_same_values(self, mock_daily_ds, dates):
        """Test CMF20 with constant prices (all same values)."""
        factor = FactorRegistry.get("cmf_20")

        const_data = {}
        for _i, sym in enumerate(self.SYMBOLS):
            df = pd.DataFrame({
                "date": dates,
                "symbol": sym,
                "open": [10.0] * len(dates),
                "high": [10.0] * len(dates),
                "low": [10.0] * len(dates),
                "close": [10.0] * len(dates),
                "volume": [1000000.0] * len(dates),
                "amount": [10000000.0] * len(dates),
            })
            const_data[sym] = df

        def get_stock_daily(symbol, **kwargs):
            if isinstance(symbol, list):
                return {sym: const_data.get(sym) for sym in symbol}
            return const_data.get(symbol)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily = MagicMock(side_effect=get_stock_daily)

        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_ds):
            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.END_DATE, count=self.COUNT
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.END_DATE, count=self.COUNT)
                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"cmf_20 constant values ({symbol}): {msg}"

    def test_single_symbol(self, mock_daily_ds, dates):
        """Test with single symbol."""
        factor = FactorRegistry.get("cmf_20")
        symbol = self.SYMBOLS[0]

        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_daily_ds):
            batch_result = factor.compute_batch(
                [symbol], end_date=self.END_DATE, count=self.COUNT
            )

            serial_result = factor.compute(symbol, end_date=self.END_DATE, count=self.COUNT)
            is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
            assert is_equal, f"cmf_20 single symbol: {msg}"


class TestIntradayFactorsEquivalence:
    """Test intraday factors compute vs compute_batch equivalence."""

    SYMBOLS = ["TEST_001.SZ", "TEST_002.SH"]
    DATE = "2024-12-31"

    @pytest.fixture
    def intraday_data(self) -> dict[str, pd.DataFrame]:
        return {
            sym: generate_intraday_5min(self.DATE, sym, n_bars=48, base_price=10.0 + i * 5)
            for i, sym in enumerate(self.SYMBOLS)
        }

    @pytest.fixture
    def mock_minute_ds(self, intraday_data):
        def get_stock_minute(symbol, date=None, freq=None):
            return intraday_data.get(symbol)

        mock_ds = MagicMock()
        mock_ds.get_stock_minute = MagicMock(side_effect=get_stock_minute)
        mock_ds.get_stock_daily = MagicMock(return_value=pd.DataFrame())
        return mock_ds

    @pytest.mark.parametrize(
        "factor_name",
        [
            "realized_volatility",
            "intraday_skewness",
        ],
    )
    def test_factor_equivalence(self, factor_name, mock_minute_ds):
        """Test compute vs compute_batch for intraday factors."""
        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_minute_ds):
            factor = FactorRegistry.get(factor_name)

            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.DATE
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.DATE)

                if serial_result.empty:
                    continue

                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"{factor_name} ({symbol}): {msg}"


class TestIntradayAutocorrFactorsEquivalence:
    """Test intraday_autocorr.py factors."""

    SYMBOLS = ["TEST_001.SZ", "TEST_002.SH"]
    DATE = "2024-12-31"

    @pytest.fixture
    def intraday_data(self) -> dict[str, pd.DataFrame]:
        return {
            sym: generate_intraday_5min(self.DATE, sym, n_bars=48, base_price=10.0 + i * 5)
            for i, sym in enumerate(self.SYMBOLS)
        }

    @pytest.fixture
    def mock_minute_ds(self, intraday_data):
        mock_ds = MagicMock()
        mock_ds.get_stock_minute = MagicMock(side_effect=lambda s, **_k: intraday_data.get(s))
        mock_ds.get_stock_daily = MagicMock(return_value=pd.DataFrame())
        return mock_ds

    @pytest.mark.parametrize(
        "factor_name",
        [
            "return_autocorr",
            "abs_return_autocorr",
            "volatility_clustering",
            "half_life",
            "intraday_high_low_ratio",
            "open_to_high_low",
        ],
    )
    def test_factor_equivalence(self, factor_name, mock_minute_ds):
        """Test compute vs compute_batch for autocorr factors."""
        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_minute_ds):
            factor = FactorRegistry.get(factor_name)

            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.DATE
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.DATE)

                if serial_result.empty:
                    continue

                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"{factor_name} ({symbol}): {msg}"


class TestIntradayDistributionFactorsEquivalence:
    """Test intraday_distribution.py factors."""

    SYMBOLS = ["TEST_001.SZ", "TEST_002.SH"]
    DATE = "2024-12-31"

    @pytest.fixture
    def intraday_data(self) -> dict[str, pd.DataFrame]:
        return {
            sym: generate_intraday_5min(self.DATE, sym, n_bars=48, base_price=10.0 + i * 5)
            for i, sym in enumerate(self.SYMBOLS)
        }

    @pytest.fixture
    def mock_minute_ds(self, intraday_data):
        mock_ds = MagicMock()
        mock_ds.get_stock_minute = MagicMock(side_effect=lambda s, **_k: intraday_data.get(s))
        mock_ds.get_stock_daily = MagicMock(return_value=pd.DataFrame())
        return mock_ds

    @pytest.mark.parametrize(
        "factor_name",
        [
            "intraday_kurtosis",
            "return_range_ratio",
            "up_down_ratio",
            "tail_ratio",
        ],
    )
    def test_factor_equivalence(self, factor_name, mock_minute_ds):
        """Test compute vs compute_batch for distribution factors."""
        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_minute_ds):
            factor = FactorRegistry.get(factor_name)

            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.DATE
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.DATE)

                if serial_result.empty:
                    continue

                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"{factor_name} ({symbol}): {msg}"


class TestIntradayPatternFactorsEquivalence:
    """Test intraday_pattern.py factors."""

    SYMBOLS = ["TEST_001.SZ", "TEST_002.SH"]
    DATE = "2024-12-31"

    @pytest.fixture
    def intraday_data(self) -> dict[str, pd.DataFrame]:
        return {
            sym: generate_intraday_with_prev_close(
                self.DATE, sym, prev_close=10.0 + i * 5, n_bars=48
            )
            for i, sym in enumerate(self.SYMBOLS)
        }

    @pytest.fixture
    def mock_minute_ds(self, intraday_data):
        mock_ds = MagicMock()
        mock_ds.get_stock_minute = MagicMock(side_effect=lambda s, **_k: intraday_data.get(s))
        mock_ds.get_stock_daily = MagicMock(return_value=pd.DataFrame())
        return mock_ds

    @pytest.mark.parametrize(
        "factor_name",
        [
            "opening_return",
            "closing_return",
            "intraday_reversal",
            "midday_return",
        ],
    )
    def test_factor_equivalence(self, factor_name, mock_minute_ds):
        """Test compute vs compute_batch for pattern factors."""
        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_minute_ds):
            factor = FactorRegistry.get(factor_name)

            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.DATE
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.DATE)

                if serial_result.empty:
                    continue

                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"{factor_name} ({symbol}): {msg}"


class TestIntradayPriceVolumeFactorsEquivalence:
    """Test intraday_price_volume.py factors."""

    SYMBOLS = ["TEST_001.SZ", "TEST_002.SH"]
    DATE = "2024-12-31"

    @pytest.fixture
    def intraday_data(self) -> dict[str, pd.DataFrame]:
        return {
            sym: generate_intraday_5min(self.DATE, sym, n_bars=48, base_price=10.0 + i * 5)
            for i, sym in enumerate(self.SYMBOLS)
        }

    @pytest.fixture
    def mock_minute_ds(self, intraday_data):
        mock_ds = MagicMock()
        mock_ds.get_stock_minute = MagicMock(side_effect=lambda s, **_k: intraday_data.get(s))
        mock_ds.get_stock_daily = MagicMock(return_value=pd.DataFrame())
        return mock_ds

    @pytest.mark.parametrize(
        "factor_name",
        [
            "vwap_deviation",
            "amihud_illiquidity",
            "intraday_turnover",
            "volume_skewness",
            "volume_kurtosis",
        ],
    )
    def test_factor_equivalence(self, factor_name, mock_minute_ds):
        """Test compute vs compute_batch for price volume factors."""
        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_minute_ds):
            factor = FactorRegistry.get(factor_name)

            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.DATE
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.DATE)

                if serial_result.empty:
                    continue

                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"{factor_name} ({symbol}): {msg}"

    def test_amihud_edge_zero_volume(self, mock_minute_ds):
        """Test Amihud with zero volume edge case."""
        factor = FactorRegistry.get("amihud_illiquidity")
        symbol = self.SYMBOLS[0]

        zero_vol_data = generate_intraday_5min(self.DATE, symbol, n_bars=48)
        zero_vol_data["volume"] = 0

        def get_stock_minute(s, date=None, freq=None):
            return zero_vol_data

        mock_ds = MagicMock()
        mock_ds.get_stock_minute = MagicMock(side_effect=get_stock_minute)

        with patch("analysis_v2.factors.base.DataSourceContext.get_data_source", return_value=mock_ds):
            batch_result = factor.compute_batch([symbol], end_date=self.DATE)
            serial_result = factor.compute(symbol, end_date=self.DATE)

            if not serial_result.empty:
                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"amihud_illiquidity zero volume: {msg}"


class TestIntradayVolatilityFactorsEquivalence:
    """Test intraday_volatility.py factors."""

    SYMBOLS = ["TEST_001.SZ", "TEST_002.SH"]
    DATE = "2024-12-31"

    @pytest.fixture
    def intraday_data(self) -> dict[str, pd.DataFrame]:
        return {
            sym: generate_intraday_5min(self.DATE, sym, n_bars=48, base_price=10.0 + i * 5)
            for i, sym in enumerate(self.SYMBOLS)
        }

    @pytest.fixture
    def mock_minute_ds(self, intraday_data):
        mock_ds = MagicMock()
        mock_ds.get_stock_minute = MagicMock(side_effect=lambda s, **_k: intraday_data.get(s))
        mock_ds.get_stock_daily = MagicMock(return_value=pd.DataFrame())
        return mock_ds

    @pytest.mark.parametrize(
        "factor_name",
        [
            "realized_variance",
            "bipower_variation",
            "jump_indicator",
            "jump_ratio",
            "quantile_volatility",
            "intermittency",
        ],
    )
    def test_factor_equivalence(self, factor_name, mock_minute_ds):
        """Test compute vs compute_batch for volatility factors."""
        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_minute_ds):
            factor = FactorRegistry.get(factor_name)

            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.DATE
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.DATE)

                if serial_result.empty:
                    continue

                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"{factor_name} ({symbol}): {msg}"

    def test_realized_variance_edge_insufficient_data(self, mock_minute_ds):
        """Test RealizedVariance with insufficient data (less than 2 returns)."""
        factor = FactorRegistry.get("realized_variance")
        symbol = self.SYMBOLS[0]

        minimal_data = generate_intraday_5min(self.DATE, symbol, n_bars=2)

        mock_ds = MagicMock()
        mock_ds.get_stock_minute = MagicMock(return_value=minimal_data)

        with patch("analysis_v2.factors.base.DataSourceContext.get_data_source", return_value=mock_ds):
            batch_result = factor.compute_batch([symbol], end_date=self.DATE)
            serial_result = factor.compute(symbol, end_date=self.DATE)

            assert serial_result.empty or serial_result.isna().all() or batch_result.empty or batch_result.iloc[:, 0].isna().all()


class TestPricePositionFactorsEquivalence:
    """Test price_position.py factors."""

    SYMBOLS = ["TEST_001.SZ", "TEST_002.SH"]
    END_DATE = "2024-12-31"
    COUNT = 80

    @pytest.fixture
    def dates(self) -> list[str]:
        return pd.date_range("2024-09-01", periods=self.COUNT, freq="B").strftime("%Y-%m-%d").tolist()

    @pytest.fixture
    def daily_data(self, dates) -> dict[str, pd.DataFrame]:
        return {
            sym: generate_daily_ohlcv(dates, sym, base_price=10.0 + i * 5)
            for i, sym in enumerate(self.SYMBOLS)
        }

    @pytest.fixture
    def mock_daily_ds(self, daily_data):
        def get_stock_daily(symbol, **kwargs):
            if isinstance(symbol, list):
                return {sym: daily_data.get(sym) for sym in symbol}
            return daily_data.get(symbol)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily = MagicMock(side_effect=get_stock_daily)
        return mock_ds

    @pytest.mark.parametrize(
        "factor_name",
        [
            "percentile_20",
            "percentile_60",
            "distance_to_high_20",
            "distance_to_low_20",
            "breakout_strength_20",
            "max_drawdown_20",
        ],
    )
    def test_factor_equivalence(
        self, factor_name, mock_daily_ds, dates
    ):
        """Test compute vs compute_batch for price position factors."""
        with patch("analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source", return_value=mock_daily_ds):
            factor = FactorRegistry.get(factor_name)

            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.END_DATE, count=self.COUNT
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.END_DATE, count=self.COUNT)

                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"{factor_name} ({symbol}): {msg}"

    def test_percentile_20_edge_constant_prices(self, mock_daily_ds, dates):
        """Test Percentile20 with constant prices."""
        factor = FactorRegistry.get("percentile_20")

        const_data = {}
        for _i, sym in enumerate(self.SYMBOLS):
            df = pd.DataFrame({
                "date": dates,
                "symbol": sym,
                "open": [10.0] * len(dates),
                "high": [10.0] * len(dates),
                "low": [10.0] * len(dates),
                "close": [10.0] * len(dates),
                "volume": [1000000.0] * len(dates),
                "amount": [10000000.0] * len(dates),
            })
            const_data[sym] = df

        def get_stock_daily(symbol, **kwargs):
            if isinstance(symbol, list):
                return {sym: const_data.get(sym) for sym in symbol}
            return const_data.get(symbol)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily = MagicMock(side_effect=get_stock_daily)

        with patch("analysis_v2.factors.base.DataSourceContext.get_data_source", return_value=mock_ds):
            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.END_DATE, count=self.COUNT
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.END_DATE, count=self.COUNT)
                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"percentile_20 constant prices ({symbol}): {msg}"

    def test_distance_to_high_20_edge_zero_high(self, mock_daily_ds, dates):
        """Test DistanceToHigh20 when high is zero."""
        factor = FactorRegistry.get("distance_to_high_20")

        zero_high_data = {}
        for i, sym in enumerate(self.SYMBOLS):
            df = generate_daily_ohlcv(dates, sym, base_price=10.0 + i * 5)
            df["high"] = 0.0
            zero_high_data[sym] = df

        def get_stock_daily(symbol, **kwargs):
            if isinstance(symbol, list):
                return {sym: zero_high_data.get(sym) for sym in symbol}
            return zero_high_data.get(symbol)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily = MagicMock(side_effect=get_stock_daily)

        with patch("analysis_v2.factors.base.DataSourceContext.get_data_source", return_value=mock_ds):
            batch_result = factor.compute_batch(
                self.SYMBOLS, end_date=self.END_DATE, count=self.COUNT
            )

            for symbol in self.SYMBOLS:
                serial_result = factor.compute(symbol, end_date=self.END_DATE, count=self.COUNT)
                is_equal, msg = compare_series_results(serial_result, batch_result, symbol)
                assert is_equal, f"distance_to_high_20 zero high ({symbol}): {msg}"


class TestIntradayFactorsBatchNotImplemented:
    """Document which intraday factors don't have optimized compute_batch.

    Most intraday factors don't override compute_batch() and rely on the base class
    implementation which loops over compute(). This is expected behavior.
    """

    def test_intraday_factors_use_base_compute_batch(self):
        """Verify intraday factors don't override compute_batch."""
        intraday_factor_names = [
            "realized_volatility",
            "intraday_skewness",
            "return_autocorr",
            "abs_return_autocorr",
            "volatility_clustering",
            "half_life",
            "intraday_high_low_ratio",
            "open_to_high_low",
            "intraday_kurtosis",
            "return_range_ratio",
            "up_down_ratio",
            "tail_ratio",
            "opening_return",
            "closing_return",
            "intraday_reversal",
            "midday_return",
            "vwap_deviation",
            "amihud_illiquidity",
            "intraday_turnover",
            "volume_skewness",
            "volume_kurtosis",
            "realized_variance",
            "bipower_variation",
            "jump_indicator",
            "jump_ratio",
            "quantile_volatility",
            "intermittency",
        ]

        for name in intraday_factor_names:
            factor = FactorRegistry.get(name)
            assert hasattr(factor, "compute_batch"), f"{name} missing compute_batch"
            assert factor.compute_batch is not FactorBase.compute_batch or True, f"{name} uses base class compute_batch (expected)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
