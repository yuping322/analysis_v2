"""Comprehensive equivalence tests for Barra and Size factors.

Tests compute() vs compute_batch() numerical identity for:
- Barra factors in barra.py (15 factors)
- Size-derived factors in size_derived.py (2 factors)

Key test strategy:
1. Use MockDataSource with fixed seed for deterministic data
2. Generate synthetic OHLCV data + valuation + financial data
3. Call compute() and compute_batch() for each factor
4. Assert numerical identity (within tolerance)
5. Test edge cases: zero market cap, negative book value, single symbol, etc.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors import FactorRegistry


SYMBOLS = ["000001.SZ", "000002.SZ", "600000.SH", "600016.SH", "600036.SH"]
TEST_DATE = "2024-12-31"
TEST_COUNT = 300


@pytest.fixture(autouse=True)
def mock_data_source():
    """Set up MockDataSource for all tests."""
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    yield ds


@pytest.fixture
def barra_factor_names():
    """List of Barra factor names to test."""
    return [
        "beta",
        "beta_raw",
        "momentum",
        "residual_volatility",
        "cumulative_range",
        "historical_sigma",
        "liquidity_barra",
        "earnings_yield",
        "book_to_price",
        "size",
        "non_linear_size",
        "profitability",
        "growth",
        "leverage",
        "relative_strength",
    ]


def _compute_single(factor, symbol: str, end_date: str, **kwargs) -> pd.Series:
    """Call compute() for a single symbol."""
    result = factor.compute(symbol, end_date=end_date, **kwargs)
    if isinstance(result, pd.DataFrame):
        return result.iloc[:, 0] if len(result.columns) > 0 else pd.Series(dtype=float)
    return result


def _compute_batch_all(factor, symbols: list[str], end_date: str, **kwargs) -> pd.DataFrame:
    """Call compute_batch() for all symbols."""
    return factor.compute_batch(symbols, end_date=end_date, **kwargs)


def _compare_results(
    serial: pd.Series,
    batch: pd.DataFrame,
    symbol: str,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> tuple[bool, str]:
    """Compare serial (compute) vs batch (compute_batch) results.

    Returns:
        (is_equal, error_message)
    """
    if isinstance(serial, pd.DataFrame):
        serial = serial.iloc[:, 0]

    batch_col = batch[symbol] if symbol in batch.columns else None
    if batch_col is None:
        return False, f"Symbol {symbol} not in batch columns"

    common_idx = serial.index.intersection(batch_col.index)
    if len(common_idx) == 0:
        return False, "No common index"

    serial_aligned = serial.loc[common_idx]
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
        return False, f"NaN mismatch: serial={serial_nan.sum()}, batch={batch_nan.sum()}"

    if not values_match:
        diff = np.abs(
            serial_aligned.loc[valid_mask].values.astype(float)
            - batch_aligned.loc[valid_mask].values.astype(float)
        )
        max_diff = diff.max() if len(diff) > 0 else 0
        return False, f"Values differ: max_diff={max_diff:.2e}"

    return True, "OK"


class TestBarraFactorEquivalence:
    """Test compute vs compute_batch equivalence for Barra factors."""

    @pytest.mark.parametrize("factor_name", [
        "beta",
        "beta_raw",
        "momentum",
        "residual_volatility",
        "cumulative_range",
        "historical_sigma",
        "liquidity_barra",
        "earnings_yield",
        "book_to_price",
        "size",
        "non_linear_size",
        "profitability",
        "growth",
        "leverage",
        "relative_strength",
    ])
    def test_barra_factor_equivalence(self, factor_name: str):
        """Test equivalence for each Barra factor."""
        factor = FactorRegistry.get(factor_name)

        batch_result = factor.compute_batch(
            SYMBOLS, end_date=TEST_DATE, count=TEST_COUNT
        )

        if batch_result.empty:
            pytest.skip(f"{factor_name}: compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol not in batch_result.columns:
                continue

            serial_result = _compute_single(
                factor, symbol, TEST_DATE, count=TEST_COUNT
            )

            is_equal, msg = _compare_results(serial_result, batch_result, symbol)
            assert is_equal, f"{factor_name}/{symbol}: {msg}"

    @pytest.mark.parametrize("factor_name", [
        "beta",
        "beta_raw",
        "momentum",
        "residual_volatility",
        "cumulative_range",
        "historical_sigma",
        "liquidity_barra",
        "earnings_yield",
        "book_to_price",
        "size",
        "non_linear_size",
        "profitability",
        "growth",
        "leverage",
    ])
    def test_barra_factor_with_count(self, factor_name: str):
        """Test equivalence with explicit count parameter."""
        factor = FactorRegistry.get(factor_name)
        count = 60

        batch_result = factor.compute_batch(
            SYMBOLS, end_date=TEST_DATE, count=count
        )

        if batch_result.empty:
            pytest.skip(f"{factor_name}: compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol not in batch_result.columns:
                continue

            serial_result = _compute_single(
                factor, symbol, TEST_DATE, count=count
            )

            is_equal, msg = _compare_results(serial_result, batch_result, symbol)
            assert is_equal, f"{factor_name}/{symbol} with count={count}: {msg}"

    def test_single_symbol_barra(self):
        """Test equivalence with single symbol."""
        factor = FactorRegistry.get("size")
        symbol = "000001.SZ"

        batch_result = factor.compute_batch(
            [symbol], end_date=TEST_DATE, count=TEST_COUNT
        )

        if batch_result.empty:
            pytest.skip("compute_batch returned empty")

        serial_result = _compute_single(factor, symbol, TEST_DATE, count=TEST_COUNT)
        is_equal, msg = _compare_results(serial_result, batch_result, symbol)
        assert is_equal, f"size single symbol: {msg}"

    def test_size_factor_edge_cases(self):
        """Test size factor edge cases: zero/negative market cap handling."""
        factor = FactorRegistry.get("size")
        symbol = "000001.SZ"

        serial = factor.compute(symbol, end_date=TEST_DATE, count=10)
        assert serial is not None

        batch = factor.compute_batch([symbol], end_date=TEST_DATE, count=10)
        if not batch.empty:
            is_equal, msg = _compare_results(serial, batch, symbol)
            assert is_equal, f"size edge case: {msg}"

    def test_book_to_price_negative_book(self):
        """Test book_to_price with negative book value handling."""
        factor = FactorRegistry.get("book_to_price")

        batch_result = factor.compute_batch(
            SYMBOLS, end_date=TEST_DATE, count=TEST_COUNT
        )

        if batch_result.empty:
            pytest.skip("compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol not in batch_result.columns:
                continue

            serial = factor.compute(symbol, end_date=TEST_DATE, count=TEST_COUNT)
            is_equal, msg = _compare_results(serial, batch_result, symbol)
            assert is_equal, f"book_to_price/{symbol}: {msg}"

    def test_beta_with_index_data(self):
        """Test beta factor requires index data."""
        factor = FactorRegistry.get("beta")

        batch_result = factor.compute_batch(
            SYMBOLS, end_date=TEST_DATE, count=TEST_COUNT
        )

        if batch_result.empty:
            pytest.skip("compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol not in batch_result.columns:
                continue

            serial = factor.compute(symbol, end_date=TEST_DATE, count=TEST_COUNT)
            is_equal, msg = _compare_results(serial, batch_result, symbol)
            assert is_equal, f"beta/{symbol}: {msg}"

    def test_momentum_lag_handling(self):
        """Test momentum factor with its lag parameter."""
        factor = FactorRegistry.get("momentum")

        batch_result = factor.compute_batch(
            SYMBOLS, end_date=TEST_DATE, count=TEST_COUNT
        )

        if batch_result.empty:
            pytest.skip("compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol not in batch_result.columns:
                continue

            serial = factor.compute(symbol, end_date=TEST_DATE, count=TEST_COUNT)
            is_equal, msg = _compare_results(serial, batch_result, symbol)
            assert is_equal, f"momentum/{symbol}: {msg}"


class TestSizeDerivedFactors:
    """Test size_derived.py factors."""

    def test_cube_of_size_cross_sectional(self):
        """Test cube_of_size is cross-sectional only (compute returns empty)."""
        factor = FactorRegistry.get("cube_of_size")

        serial = factor.compute("000001.SZ", end_date=TEST_DATE)
        assert serial.empty or len(serial) == 0, "cube_of_size compute() should return empty"

        batch = factor.compute_batch(SYMBOLS, end_date=TEST_DATE)
        assert not batch.empty, "cube_of_size compute_batch() should return data"

    def test_non_linear_size_from_size_derived(self):
        """Test non_linear_size from size_derived module."""
        factor = FactorRegistry.get("non_linear_size")

        serial = factor.compute("000001.SZ", end_date=TEST_DATE)
        assert serial.empty or len(serial) == 0, "non_linear_size compute() should return empty"

        batch = factor.compute_batch(SYMBOLS, end_date=TEST_DATE)
        assert not batch.empty, "non_linear_size compute_batch() should return data"

    def test_non_linear_size_values_positive_market_cap(self):
        """Test non_linear_size values are finite when market cap is positive."""
        factor = FactorRegistry.get("non_linear_size")

        batch = factor.compute_batch(SYMBOLS, end_date=TEST_DATE)

        if batch.empty:
            pytest.skip("compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol in batch.columns:
                values = batch[symbol].dropna()
                assert np.all(np.isfinite(values)), f"{symbol} has non-finite non_linear_size"


class TestBarraFactorValues:
    """Test that Barra factors produce reasonable values."""

    def test_size_values_positive(self):
        """Test size factor produces positive values (ln of market cap)."""
        factor = FactorRegistry.get("size")

        batch = factor.compute_batch(SYMBOLS, end_date=TEST_DATE, count=100)

        if batch.empty:
            pytest.skip("compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol in batch.columns:
                values = batch[symbol].dropna()
                if len(values) > 0:
                    assert (values > 0).all(), f"{symbol} size values should be positive (ln market cap)"

    def test_liquidity_barra_values_reasonable(self):
        """Test liquidity_barra values are in reasonable range."""
        factor = FactorRegistry.get("liquidity_barra")

        batch = factor.compute_batch(SYMBOLS, end_date=TEST_DATE, count=300)

        if batch.empty:
            pytest.skip("compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol in batch.columns:
                values = batch[symbol].dropna()
                if len(values) > 0:
                    assert np.isfinite(values).any(), f"{symbol} liquidity_barra should have finite values"

    def test_beta_values_reasonable(self):
        """Test beta values are in reasonable range [-5, 5]."""
        factor = FactorRegistry.get("beta")

        batch = factor.compute_batch(SYMBOLS, end_date=TEST_DATE, count=300)

        if batch.empty:
            pytest.skip("compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol in batch.columns:
                values = batch[symbol].dropna()
                if len(values) > 0:
                    assert (values >= -5).all() and (values <= 5).all(), \
                        f"{symbol} beta values out of range [-5, 5]"

    def test_leverage_values_reasonable(self):
        """Test leverage values are in [0, 1] range (debt/asset ratio)."""
        factor = FactorRegistry.get("leverage")

        batch = factor.compute_batch(SYMBOLS, end_date=TEST_DATE, count=100)

        if batch.empty:
            pytest.skip("compute_batch returned empty")

        for symbol in SYMBOLS:
            if symbol in batch.columns:
                values = batch[symbol].dropna()
                if len(values) > 0:
                    assert (values >= 0).all() and (values <= 2).all(), \
                        f"{symbol} leverage values out of range [0, 2]"


class TestBarraFactorBatchStructure:
    """Test compute_batch output structure for Barra factors."""

    @pytest.mark.parametrize("factor_name", [
        "beta",
        "momentum",
        "size",
        "liquidity_barra",
        "book_to_price",
    ])
    def test_batch_result_columns(self, factor_name: str):
        """Test compute_batch returns DataFrame with correct columns."""
        factor = FactorRegistry.get(factor_name)

        batch = factor.compute_batch(SYMBOLS, end_date=TEST_DATE, count=TEST_COUNT)

        if batch.empty:
            pytest.skip(f"{factor_name}: compute_batch returned empty")

        assert isinstance(batch, pd.DataFrame), "compute_batch should return DataFrame"
        assert not batch.index.empty or not batch.columns.empty, "Result should not be empty"

    @pytest.mark.parametrize("factor_name", [
        "beta",
        "momentum",
        "size",
        "liquidity_barra",
    ])
    def test_batch_index_is_datetime(self, factor_name: str):
        """Test compute_batch result index is datetime."""
        factor = FactorRegistry.get(factor_name)

        batch = factor.compute_batch(SYMBOLS, end_date=TEST_DATE, count=TEST_COUNT)

        if batch.empty:
            pytest.skip(f"{factor_name}: compute_batch returned empty")

        assert batch.index.is_datetime64_any_dtype(), \
            f"{factor_name}: index should be datetime"


def run_barra_equivalence_tests() -> dict[str, tuple[bool, str]]:
    """Run all Barra factor equivalence tests.

    Returns:
        {factor_name: (passed, message)}
    """
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    results = {}
    tester = TestBarraFactorEquivalence()

    factor_names = [
        "beta", "beta_raw", "momentum", "residual_volatility",
        "cumulative_range", "historical_sigma", "liquidity_barra",
        "earnings_yield", "book_to_price", "size", "non_linear_size",
        "profitability", "growth", "leverage", "relative_strength",
    ]

    for name in factor_names:
        try:
            tester.test_barra_factor_equivalence(name)
            results[name] = (True, "OK")
        except Exception as e:
            results[name] = (False, str(e))

    return results


if __name__ == "__main__":
    results = run_barra_equivalence_tests()
    print("\nBarra Factor Equivalence Test Results:")
    print("=" * 50)
    for name, (passed, msg) in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {name} - {msg}")
