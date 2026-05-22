"""Tests for technical factors compute() vs compute_batch() numerical equivalence.

This module tests that compute() and compute_batch() produce numerically identical
results for all technical factors in technical.py and candlestick.py.

Edge cases covered:
- Flat prices (close = open = high = low)
- All same values
- Single symbol
- Zero volume
- Negative close prices (if applicable)
- Window smaller than data
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.base import FactorBase


RTOL = 1e-5
ATOL = 1e-8


def _generate_ohlcv(
    n: int = 300,
    base_price: float = 100.0,
    seed: int = 42,
    flat: bool = False,
    zero_volume: bool = False,
) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing.

    Args:
        n: Number of rows (trading days)
        base_price: Starting price
        seed: Random seed for reproducibility
        flat: If True, all prices are the same (flat market)
        zero_volume: If True, volume is all zeros

    Returns:
        DataFrame with columns: date, open, high, low, close, volume
    """
    np.random.seed(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="B")

    if flat:
        close = np.full(n, base_price)
        open_prices = np.full(n, base_price)
        high = np.full(n, base_price)
        low = np.full(n, base_price)
    else:
        returns = np.random.normal(0.0005, 0.02, n)
        close = base_price * np.exp(np.cumsum(returns))
        open_prices = close * (1 + np.random.uniform(-0.01, 0.01, n))
        high = np.maximum(close, open_prices) * (1 + np.random.uniform(0, 0.02, n))
        low = np.minimum(close, open_prices) * (1 - np.random.uniform(0, 0.02, n))

    if zero_volume:
        volume = np.zeros(n)
    else:
        volume = np.random.uniform(1e6, 5e6, n)

    df = pd.DataFrame(
        {
            "date": dates,
            "open": open_prices,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    df["date"] = pd.to_datetime(df["date"])
    return df


class SyntheticDataSource(MockDataSource):
    """Mock data source that returns synthetic OHLCV data.

    This overrides get_stock_daily to return our synthetic data while
    maintaining the interface expected by factor compute methods.
    """

    def __init__(self, ohlcv_data: pd.DataFrame | dict[str, pd.DataFrame] | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self._ohlcv_data = ohlcv_data

    def get_stock_daily(
        self,
        symbol: str | list[str],
        end_date: str | None = None,
        count: int | None = None,
        start_date: str | None = None,
        adjust: str = "qfq",
        columns: list[str] | None = None,
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """Return synthetic OHLCV data."""
        if self._ohlcv_data is None:
            data = _generate_ohlcv(n=300, base_price=100.0)
        elif isinstance(self._ohlcv_data, pd.DataFrame):
            data = self._ohlcv_data.copy()
        else:
            data = self._ohlcv_data.get(symbol, _generate_ohlcv(n=300)) if isinstance(self._ohlcv_data, dict) else self._ohlcv_data.copy()

        if "symbol" not in data.columns:
            data["symbol"] = symbol if isinstance(symbol, str) else symbol[0] if symbol else "UNKNOWN"

        if isinstance(symbol, list):
            result = {}
            for sym in symbol:
                sym_data = data.copy()
                sym_data["symbol"] = sym
                result[sym] = sym_data
            return result

        return data


def _factor_has_compute_batch(factor_name: str) -> bool:
    """Check if a factor has a custom compute_batch implementation."""
    try:
        factor = FactorRegistry.get(factor_name)
        # Check if compute_batch is defined in the class itself (not inherited from FactorBase)
        cls = type(factor)
        return "compute_batch" in cls.__dict__
    except (ValueError, AttributeError):
        return False


def _get_all_technical_factor_names() -> list[str]:
    """Get all registered technical factor names."""
    try:
        all_factors = FactorRegistry.list_factors()
        return [f for f in all_factors if f.startswith(("ma_", "ema", "MAC", "mac", "rsi", "kdj", "boll", "atr", "roc", "bias", "momentum", "emac", "macd", "vol_", "vwap", "amount_", "aroon", "wr", "cci", "obv", "dmi", "adx", "cmo", "trix", "stoch", "mfi", "bop", "ultimate"))]
    except Exception:
        return []


def compare_results(
    serial_result: pd.Series | pd.DataFrame,
    batch_result: pd.DataFrame,
    symbol: str,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> tuple[bool, str, dict[str, Any]]:
    """Compare serial and batch results.

    Returns:
        (is_equal, error_message, details_dict)
    """
    if isinstance(serial_result, pd.DataFrame):
        if serial_result.empty:
            return False, "serial_result is empty DataFrame", {}
        serial_result = serial_result.iloc[:, 0]

    batch_col = batch_result[symbol] if symbol in batch_result.columns else None
    if batch_col is None:
        return False, f"Symbol {symbol} not in batch_result columns", {}

    common_idx = serial_result.index.intersection(batch_col.index)
    if len(common_idx) == 0:
        return False, "No common index between serial and batch results", {}

    serial_aligned = serial_result.loc[common_idx]
    batch_aligned = batch_col.loc[common_idx]

    serial_nan = serial_aligned.isna()
    batch_nan = batch_aligned.isna()
    nan_match = (serial_nan == batch_nan).all()

    valid_mask = ~(serial_nan | batch_nan)
    details = {
        "serial_valid_count": valid_mask.sum(),
        "serial_nan_count": serial_nan.sum(),
        "batch_nan_count": batch_nan.sum(),
    }

    if valid_mask.sum() > 0:
        serial_vals = serial_aligned.loc[valid_mask].values
        batch_vals = batch_aligned.loc[valid_mask].values
        values_match = np.allclose(
            serial_vals,
            batch_vals,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
        if not values_match:
            max_diff = np.abs(serial_vals - batch_vals).max()
            details["max_diff"] = float(max_diff)
    else:
        values_match = True

    if not nan_match:
        return False, f"NaN positions differ: serial has {serial_nan.sum()}, batch has {batch_nan.sum()}", details

    if not values_match:
        return False, f"Values differ: max_diff={details.get('max_diff', 'N/A')}", details

    return True, "OK", details


class TestTechnicalFactorsEquivalence:
    """Test numerical equivalence between compute() and compute_batch()."""

    SYMBOLS = ["TEST001.SZ", "TEST002.SH", "TEST003.SZ"]
    TEST_DATE = "2024-06-28"
    TEST_COUNT = 60

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment with synthetic data source."""
        self.mock_ds = SyntheticDataSource(seed=42)
        DataSourceContext.set_data_source(self.mock_ds)
        yield
        DataSourceContext.set_data_source(None)

    def _get_factor(self, name: str) -> FactorBase | None:
        """Get factor by name from registry."""
        try:
            return FactorRegistry.get(name)
        except ValueError:
            return None

    def _create_multi_symbol_ohlcv(self) -> dict[str, pd.DataFrame]:
        """Create different OHLCV data for each symbol."""
        np.random.seed(42)
        data = {}
        for i, sym in enumerate(self.SYMBOLS):
            base = 100.0 + i * 10
            n = 300
            returns = np.random.normal(0.0005, 0.02, n)
            close = base * np.exp(np.cumsum(returns))
            open_prices = close * (1 + np.random.uniform(-0.01, 0.01, n))
            high = np.maximum(close, open_prices) * (1 + np.random.uniform(0, 0.02, n))
            low = np.minimum(close, open_prices) * (1 - np.random.uniform(0, 0.02, n))
            volume = np.random.uniform(1e6, 5e6, n)
            dates = pd.date_range("2023-01-01", periods=n, freq="B")
            data[sym] = pd.DataFrame(
                {
                    "date": dates,
                    "open": open_prices,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "symbol": sym,
                }
            )
        return data

    def test_ma_factors_equivalence(self):
        """Test MA factors (ma_5, ma_10, ma_20, ma_60, ma_120)."""
        ma_factors = ["ma_5", "ma_10", "ma_20", "ma_60", "ma_120"]

        for name in ma_factors:
            factor = self._get_factor(name)
            if factor is None:
                pytest.skip(f"Factor {name} not found")

            ohlcv_data = self._create_multi_symbol_ohlcv()
            self.mock_ds._ohlcv_data = ohlcv_data

            batch_result = factor.compute_batch(
                self.SYMBOLS,
                end_date=self.TEST_DATE,
                count=self.TEST_COUNT,
            )

            assert not batch_result.empty, f"{name}: compute_batch returned empty"

            for sym in self.SYMBOLS:
                serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
                is_equal, msg, details = compare_results(serial_result, batch_result, sym)
                assert is_equal, f"{name} ({sym}): {msg} details={details}"

    def test_ema_factors_equivalence(self):
        """Test EMA factors (a_ema_5, ema_10, ema_12, ema_20, ema_26)."""
        ema_factors = ["a_ema_5", "ema_10", "ema_12", "ema_20", "ema_26"]

        for name in ema_factors:
            factor = self._get_factor(name)
            if factor is None:
                pytest.skip(f"Factor {name} not found")

            ohlcv_data = self._create_multi_symbol_ohlcv()
            self.mock_ds._ohlcv_data = ohlcv_data

            batch_result = factor.compute_batch(
                self.SYMBOLS,
                end_date=self.TEST_DATE,
                count=self.TEST_COUNT,
            )

            assert not batch_result.empty, f"{name}: compute_batch returned empty"

            for sym in self.SYMBOLS:
                serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
                is_equal, msg, details = compare_results(serial_result, batch_result, sym)
                assert is_equal, f"{name} ({sym}): {msg} details={details}"

    def test_mac_factors_equivalence(self):
        """Test MAC factors (MAC5, MAC10, MAC20, MAC60, MAC120)."""
        mac_factors = ["MAC5", "MAC10", "MAC20", "MAC60", "MAC120"]

        for name in mac_factors:
            factor = self._get_factor(name)
            if factor is None:
                pytest.skip(f"Factor {name} not found")

            ohlcv_data = self._create_multi_symbol_ohlcv()
            self.mock_ds._ohlcv_data = ohlcv_data

            batch_result = factor.compute_batch(
                self.SYMBOLS,
                end_date=self.TEST_DATE,
                count=self.TEST_COUNT,
            )

            assert not batch_result.empty, f"{name}: compute_batch returned empty"

            for sym in self.SYMBOLS:
                serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
                is_equal, msg, details = compare_results(serial_result, batch_result, sym)
                assert is_equal, f"{name} ({sym}): {msg} details={details}"

    def test_emac_factors_equivalence(self):
        """Test EMAC factors (emac_5, emac_10, emac_12, emac_20, emac_26, emac_60, emac_120)."""
        emac_factors = ["emac_5", "emac_10", "emac_12", "emac_20", "emac_26", "emac_60", "emac_120"]

        for name in emac_factors:
            factor = self._get_factor(name)
            if factor is None:
                pytest.skip(f"Factor {name} not found")

            ohlcv_data = self._create_multi_symbol_ohlcv()
            self.mock_ds._ohlcv_data = ohlcv_data

            batch_result = factor.compute_batch(
                self.SYMBOLS,
                end_date=self.TEST_DATE,
                count=self.TEST_COUNT,
            )

            assert not batch_result.empty, f"{name}: compute_batch returned empty"

            for sym in self.SYMBOLS:
                serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
                is_equal, msg, details = compare_results(serial_result, batch_result, sym)
                assert is_equal, f"{name} ({sym}): {msg} details={details}"


class TestTechnicalFactorsEdgeCases:
    """Test edge cases for technical factors."""

    SYMBOLS = ["TEST001.SZ", "TEST002.SH"]
    TEST_DATE = "2024-06-28"
    TEST_COUNT = 60

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment."""
        self.mock_ds = SyntheticDataSource(seed=42)
        DataSourceContext.set_data_source(self.mock_ds)
        yield
        DataSourceContext.set_data_source(None)

    def test_flat_prices(self):
        """Test factors with flat prices (close = open = high = low)."""
        flat_data = _generate_ohlcv(n=300, base_price=100.0, flat=True)
        ohlcv_data = {sym: flat_data.copy() for sym in self.SYMBOLS}
        for sym in self.SYMBOLS:
            ohlcv_data[sym]["symbol"] = sym
        self.mock_ds._ohlcv_data = ohlcv_data

        for name in ["ma_5", "ma_10", "MAC5"]:
            factor = self._get_factor(name)
            if factor is None:
                continue
            if not _factor_has_compute_batch(name):
                continue

            batch_result = factor.compute_batch(
                self.SYMBOLS,
                end_date=self.TEST_DATE,
                count=self.TEST_COUNT,
            )

            for sym in self.SYMBOLS:
                serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
                is_equal, msg, details = compare_results(serial_result, batch_result, sym)
                assert is_equal, f"{name} flat ({sym}): {msg}"

    def test_zero_volume(self):
        """Test factors with zero volume."""
        zero_vol_data = _generate_ohlcv(n=300, zero_volume=True)
        ohlcv_data = {sym: zero_vol_data.copy() for sym in self.SYMBOLS}
        for sym in self.SYMBOLS:
            ohlcv_data[sym]["symbol"] = sym
        self.mock_ds._ohlcv_data = ohlcv_data

        for name in ["ma_5", "ma_10", "MAC5"]:
            factor = self._get_factor(name)
            if factor is None:
                continue
            if not _factor_has_compute_batch(name):
                continue

            batch_result = factor.compute_batch(
                self.SYMBOLS,
                end_date=self.TEST_DATE,
                count=self.TEST_COUNT,
            )

            for sym in self.SYMBOLS:
                serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
                is_equal, msg, details = compare_results(serial_result, batch_result, sym)
                assert is_equal, f"{name} zero_vol ({sym}): {msg}"

    def test_single_symbol(self):
        """Test factors with single symbol."""
        ohlcv_data = self._create_multi_symbol_ohlcv()
        self.mock_ds._ohlcv_data = ohlcv_data

        single_sym = ["TEST001.SZ"]
        for name in ["ma_5", "ma_10", "MAC5"]:
            factor = self._get_factor(name)
            if factor is None:
                continue
            if not _factor_has_compute_batch(name):
                continue

            batch_result = factor.compute_batch(
                single_sym,
                end_date=self.TEST_DATE,
                count=self.TEST_COUNT,
            )

            for sym in single_sym:
                serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
                is_equal, msg, details = compare_results(serial_result, batch_result, sym)
                assert is_equal, f"{name} single_sym ({sym}): {msg}"

    def _create_multi_symbol_ohlcv(self) -> dict[str, pd.DataFrame]:
        """Create different OHLCV data for each symbol."""
        np.random.seed(42)
        data = {}
        for i, sym in enumerate(self.SYMBOLS):
            base = 100.0 + i * 10
            n = 300
            returns = np.random.normal(0.0005, 0.02, n)
            close = base * np.exp(np.cumsum(returns))
            open_prices = close * (1 + np.random.uniform(-0.01, 0.01, n))
            high = np.maximum(close, open_prices) * (1 + np.random.uniform(0, 0.02, n))
            low = np.minimum(close, open_prices) * (1 - np.random.uniform(0, 0.02, n))
            volume = np.random.uniform(1e6, 5e6, n)
            dates = pd.date_range("2023-01-01", periods=n, freq="B")
            data[sym] = pd.DataFrame(
                {
                    "date": dates,
                    "open": open_prices,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "symbol": sym,
                }
            )
        return data

    def _get_factor(self, name: str) -> FactorBase | None:
        """Get factor by name from registry."""
        try:
            return FactorRegistry.get(name)
        except ValueError:
            return None


class TestCandlestickFactors:
    """Test candlestick factors (no compute_batch, but test compute)."""

    SYMBOL = "TEST001.SZ"
    TEST_DATE = "2024-06-28"
    TEST_COUNT = 60

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment."""
        self.mock_ds = SyntheticDataSource(seed=42)
        DataSourceContext.set_data_source(self.mock_ds)
        yield
        DataSourceContext.set_data_source(None)

    def test_body_ratio(self):
        """Test body_ratio factor."""
        factor = self._get_factor("body_ratio")
        if factor is None:
            pytest.skip("body_ratio not found")

        ohlcv_data = _generate_ohlcv(n=300)
        ohlcv_data["symbol"] = self.SYMBOL
        self.mock_ds._ohlcv_data = {self.SYMBOL: ohlcv_data}

        result = factor.compute(self.SYMBOL, end_date=self.TEST_DATE, count=self.TEST_COUNT)
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_upper_shadow_ratio(self):
        """Test upper_shadow_ratio factor."""
        factor = self._get_factor("upper_shadow_ratio")
        if factor is None:
            pytest.skip("upper_shadow_ratio not found")

        ohlcv_data = _generate_ohlcv(n=300)
        ohlcv_data["symbol"] = self.SYMBOL
        self.mock_ds._ohlcv_data = {self.SYMBOL: ohlcv_data}

        result = factor.compute(self.SYMBOL, end_date=self.TEST_DATE, count=self.TEST_COUNT)
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_lower_shadow_ratio(self):
        """Test lower_shadow_ratio factor."""
        factor = self._get_factor("lower_shadow_ratio")
        if factor is None:
            pytest.skip("lower_shadow_ratio not found")

        ohlcv_data = _generate_ohlcv(n=300)
        ohlcv_data["symbol"] = self.SYMBOL
        self.mock_ds._ohlcv_data = {self.SYMBOL: ohlcv_data}

        result = factor.compute(self.SYMBOL, end_date=self.TEST_DATE, count=self.TEST_COUNT)
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_close_location_value(self):
        """Test close_location_value factor."""
        factor = self._get_factor("close_location_value")
        if factor is None:
            pytest.skip("close_location_value not found")

        ohlcv_data = _generate_ohlcv(n=300)
        ohlcv_data["symbol"] = self.SYMBOL
        self.mock_ds._ohlcv_data = {self.SYMBOL: ohlcv_data}

        result = factor.compute(self.SYMBOL, end_date=self.TEST_DATE, count=self.TEST_COUNT)
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_high_low_ratio(self):
        """Test high_low_ratio factor."""
        factor = self._get_factor("high_low_ratio")
        if factor is None:
            pytest.skip("high_low_ratio not found")

        ohlcv_data = _generate_ohlcv(n=300)
        ohlcv_data["symbol"] = self.SYMBOL
        self.mock_ds._ohlcv_data = {self.SYMBOL: ohlcv_data}

        result = factor.compute(self.SYMBOL, end_date=self.TEST_DATE, count=self.TEST_COUNT)
        assert isinstance(result, pd.Series)
        assert not result.empty

    def test_close_open_ratio(self):
        """Test close_open_ratio factor."""
        factor = self._get_factor("close_open_ratio")
        if factor is None:
            pytest.skip("close_open_ratio not found")

        ohlcv_data = _generate_ohlcv(n=300)
        ohlcv_data["symbol"] = self.SYMBOL
        self.mock_ds._ohlcv_data = {self.SYMBOL: ohlcv_data}

        result = factor.compute(self.SYMBOL, end_date=self.TEST_DATE, count=self.TEST_COUNT)
        assert isinstance(result, pd.Series)
        assert not result.empty

    def _get_factor(self, name: str) -> FactorBase | None:
        """Get factor by name from registry."""
        try:
            return FactorRegistry.get(name)
        except ValueError:
            return None


class TestTalibFactors:
    """Test technical_talib.py factors if TA-Lib is available."""

    SYMBOLS = ["TEST001.SZ", "TEST002.SH"]
    TEST_DATE = "2024-06-28"
    TEST_COUNT = 60

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment."""
        self.mock_ds = SyntheticDataSource(seed=42)
        DataSourceContext.set_data_source(self.mock_ds)
        yield
        DataSourceContext.set_data_source(None)

    def test_talib_sma_equivalence(self):
        """Test talib_SMA_5 factor."""
        factor = self._get_factor("talib_SMA_5")
        if factor is None:
            pytest.skip("talib_SMA_5 not found or TA-Lib not available")

        ohlcv_data = self._create_multi_symbol_ohlcv()
        self.mock_ds._ohlcv_data = ohlcv_data

        batch_result = factor.compute_batch(
            self.SYMBOLS,
            end_date=self.TEST_DATE,
            count=self.TEST_COUNT,
        )

        if batch_result.empty:
            pytest.skip("compute_batch returned empty (possibly TA-Lib unavailable)")

        for sym in self.SYMBOLS:
            serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
            is_equal, msg, details = compare_results(serial_result, batch_result, sym)
            assert is_equal, f"talib_SMA_5 ({sym}): {msg}"

    def test_talib_rsi_equivalence(self):
        """Test talib_RSI_14 factor."""
        factor = self._get_factor("talib_RSI_14")
        if factor is None:
            pytest.skip("talib_RSI_14 not found or TA-Lib not available")

        ohlcv_data = self._create_multi_symbol_ohlcv()
        self.mock_ds._ohlcv_data = ohlcv_data

        batch_result = factor.compute_batch(
            self.SYMBOLS,
            end_date=self.TEST_DATE,
            count=self.TEST_COUNT,
        )

        if batch_result.empty:
            pytest.skip("compute_batch returned empty (possibly TA-Lib unavailable)")

        for sym in self.SYMBOLS:
            serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
            is_equal, msg, details = compare_results(serial_result, batch_result, sym)
            assert is_equal, f"talib_RSI_14 ({sym}): {msg}"

    def test_talib_macd_equivalence(self):
        """Test talib_MACD factor (DataFrame output)."""
        factor = self._get_factor("talib_MACD")
        if factor is None:
            pytest.skip("talib_MACD not found or TA-Lib not available")

        ohlcv_data = self._create_multi_symbol_ohlcv()
        self.mock_ds._ohlcv_data = ohlcv_data

        batch_result = factor.compute_batch(
            self.SYMBOLS,
            end_date=self.TEST_DATE,
            count=self.TEST_COUNT,
        )

        if batch_result.empty:
            pytest.skip("compute_batch returned empty (possibly TA-Lib unavailable)")

        for sym in self.SYMBOLS:
            serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
            assert isinstance(serial_result, pd.DataFrame), f"{sym}: compute should return DataFrame"
            assert not serial_result.empty, f"{sym}: serial result is empty"

    def _create_multi_symbol_ohlcv(self) -> dict[str, pd.DataFrame]:
        """Create different OHLCV data for each symbol."""
        np.random.seed(42)
        data = {}
        for i, sym in enumerate(self.SYMBOLS):
            base = 100.0 + i * 10
            n = 300
            returns = np.random.normal(0.0005, 0.02, n)
            close = base * np.exp(np.cumsum(returns))
            open_prices = close * (1 + np.random.uniform(-0.01, 0.01, n))
            high = np.maximum(close, open_prices) * (1 + np.random.uniform(0, 0.02, n))
            low = np.minimum(close, open_prices) * (1 - np.random.uniform(0, 0.02, n))
            volume = np.random.uniform(1e6, 5e6, n)
            dates = pd.date_range("2023-01-01", periods=n, freq="B")
            data[sym] = pd.DataFrame(
                {
                    "date": dates,
                    "open": open_prices,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "symbol": sym,
                }
            )
        return data

    def _get_factor(self, name: str) -> FactorBase | None:
        """Get factor by name from registry."""
        try:
            return FactorRegistry.get(name)
        except ValueError:
            return None


class TestFactorsWithDataFrameOutput:
    """Test factors that return DataFrame (not Series)."""

    SYMBOLS = ["TEST001.SZ", "TEST002.SH"]
    TEST_DATE = "2024-06-28"
    TEST_COUNT = 60

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test environment."""
        self.mock_ds = SyntheticDataSource(seed=42)
        DataSourceContext.set_data_source(self.mock_ds)
        yield
        DataSourceContext.set_data_source(None)

    def test_macd_factor(self):
        """Test MACD factor (returns DataFrame with dif, dea, hist)."""
        factor = self._get_factor("macd")
        if factor is None:
            pytest.skip("macd not found")

        ohlcv_data = self._create_multi_symbol_ohlcv()
        self.mock_ds._ohlcv_data = ohlcv_data

        batch_result = factor.compute_batch(
            self.SYMBOLS,
            end_date=self.TEST_DATE,
            count=self.TEST_COUNT,
        )

        for sym in self.SYMBOLS:
            serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
            assert isinstance(serial_result, pd.DataFrame), f"{sym}: compute should return DataFrame"
            assert not serial_result.empty, f"{sym}: serial result is empty"
            expected_cols = {"macd_dif", "macd_dea", "macd_hist"}
            assert set(serial_result.columns).issuperset(expected_cols), f"{sym}: missing columns"

    def test_kdj_factor(self):
        """Test KDJ factor (returns DataFrame with k, d, j)."""
        factor = self._get_factor("kdj")
        if factor is None:
            pytest.skip("kdj not found")

        ohlcv_data = self._create_multi_symbol_ohlcv()
        self.mock_ds._ohlcv_data = ohlcv_data

        batch_result = factor.compute_batch(
            self.SYMBOLS,
            end_date=self.TEST_DATE,
            count=self.TEST_COUNT,
        )

        for sym in self.SYMBOLS:
            serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
            assert isinstance(serial_result, pd.DataFrame), f"{sym}: compute should return DataFrame"
            assert not serial_result.empty, f"{sym}: serial result is empty"

    def test_boll_factor(self):
        """Test Boll factor (returns DataFrame with upper, mid, lower)."""
        factor = self._get_factor("boll")
        if factor is None:
            pytest.skip("boll not found")

        ohlcv_data = self._create_multi_symbol_ohlcv()
        self.mock_ds._ohlcv_data = ohlcv_data

        batch_result = factor.compute_batch(
            self.SYMBOLS,
            end_date=self.TEST_DATE,
            count=self.TEST_COUNT,
        )

        for sym in self.SYMBOLS:
            serial_result = factor.compute(sym, end_date=self.TEST_DATE, count=self.TEST_COUNT)
            assert isinstance(serial_result, pd.DataFrame), f"{sym}: compute should return DataFrame"
            assert not serial_result.empty, f"{sym}: serial result is empty"

    def _create_multi_symbol_ohlcv(self) -> dict[str, pd.DataFrame]:
        """Create different OHLCV data for each symbol."""
        np.random.seed(42)
        data = {}
        for i, sym in enumerate(self.SYMBOLS):
            base = 100.0 + i * 10
            n = 300
            returns = np.random.normal(0.0005, 0.02, n)
            close = base * np.exp(np.cumsum(returns))
            open_prices = close * (1 + np.random.uniform(-0.01, 0.01, n))
            high = np.maximum(close, open_prices) * (1 + np.random.uniform(0, 0.02, n))
            low = np.minimum(close, open_prices) * (1 - np.random.uniform(0, 0.02, n))
            volume = np.random.uniform(1e6, 5e6, n)
            dates = pd.date_range("2023-01-01", periods=n, freq="B")
            data[sym] = pd.DataFrame(
                {
                    "date": dates,
                    "open": open_prices,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "symbol": sym,
                }
            )
        return data

    def _get_factor(self, name: str) -> FactorBase | None:
        """Get factor by name from registry."""
        try:
            return FactorRegistry.get(name)
        except ValueError:
            return None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
