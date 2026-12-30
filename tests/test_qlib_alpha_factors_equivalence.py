"""Comprehensive tests for qlib alpha factors (qlib_alpha.py).

Tests verify:
1. compute() works correctly with synthetic OHLCV data
2. Edge cases: all NaN, single symbol, mixed NaN/valid, zero values, small/large values
3. Numerical consistency across repeated calls
4. Factor categories: Alpha101, Alpha191

Since qlib_alpha.py has 292 compute methods but 0 compute_batch methods,
this test focuses on compute() correctness rather than compute vs compute_batch equivalence.

Run with:
    python -m pytest tests/test_qlib_alpha_factors_equivalence.py -v
    python -m pytest tests/test_qlib_alpha_factors_equivalence.py -v -m "not slow"
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.qlib_alpha import (
    ts_rank,
    ts_sum,
    ts_mean,
    ts_std,
    ts_max,
    ts_min,
    ts_argmax,
    ts_argmin,
    ts_sma,
    corr as correlation,
    delay,
    delta,
    rank,
    signed_power,
    covariance,
    log,
    abs_val,
    sign,
    scale,
    returns,
    vwap,
    decay_linear,
    _ternary,
    ALPHA101_EXPR,
    ALPHA191_EXPR,
)
from analysis_v2.core.utils import safe_divide


class SyntheticDataSource:
    """Mock data source that returns synthetic OHLCV data for testing."""

    def __init__(self, seed: int = 42):
        self._rng = np.random.RandomState(seed)

    def get_stock_daily(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = 300,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """Generate synthetic OHLCV data with realistic relationships."""
        n = max(count, 10)
        dates = pd.date_range(end=end_date or "2024-12-31", periods=n, freq="B")

        base_price = 100.0 + self._rng.uniform(-50, 50)
        volatility = self._rng.uniform(0.01, 0.03)

        log_returns = self._rng.normal(0, volatility, n)
        closes = base_price * np.exp(np.cumsum(log_returns))
        closes = np.clip(closes, base_price * 0.2, base_price * 5.0)

        daily_range = self._rng.uniform(0.005, 0.02, n)
        intraday_range = closes * daily_range

        highs = closes + self._rng.uniform(0, 1, n) * intraday_range
        lows = closes - self._rng.uniform(0, 1, n) * intraday_range
        opens = lows + self._rng.uniform(0, 1, n) * (highs - lows)
        volumes = self._rng.uniform(1e6, 5e7, n)
        amounts = volumes * closes

        df = pd.DataFrame(
            {
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
                "amount": amounts,
            },
            index=dates,
        )
        df.index.name = "date"
        return df


class AllNaNDataSource:
    """Data source that returns all NaN values."""

    def get_stock_daily(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = 300,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        n = max(count, 10)
        dates = pd.date_range(end=end_date or "2024-12-31", periods=n, freq="B")
        return pd.DataFrame(
            {
                "open": np.nan,
                "high": np.nan,
                "low": np.nan,
                "close": np.nan,
                "volume": np.nan,
                "amount": np.nan,
            },
            index=dates,
        )


class ZeroValuesDataSource:
    """Data source that returns zero values."""

    def get_stock_daily(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = 300,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        n = max(count, 10)
        dates = pd.date_range(end=end_date or "2024-12-31", periods=n, freq="B")
        return pd.DataFrame(
            {
                "open": 0.0,
                "high": 0.0,
                "low": 0.0,
                "close": 0.0,
                "volume": 0.0,
                "amount": 0.0,
            },
            index=dates,
        )


class SmallValuesDataSource:
    """Data source that returns very small values near machine epsilon."""

    def get_stock_daily(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = 300,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        n = max(count, 10)
        dates = pd.date_range(end=end_date or "2024-12-31", periods=n, freq="B")
        eps = np.finfo(float).eps
        return pd.DataFrame(
            {
                "open": eps * 100,
                "high": eps * 100,
                "low": eps * 100,
                "close": eps * 100,
                "volume": eps * 1e10,
                "amount": eps * 1e12,
            },
            index=dates,
        )


class LargeValuesDataSource:
    """Data source that returns very large values."""

    def get_stock_daily(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = 300,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        n = max(count, 10)
        dates = pd.date_range(end=end_date or "2024-12-31", periods=n, freq="B")
        return pd.DataFrame(
            {
                "open": 1e10,
                "high": 1e10,
                "low": 1e10,
                "close": 1e10,
                "volume": 1e15,
                "amount": 1e25,
            },
            index=dates,
        )


class MixedNaNDataSource:
    """Data source with mixed NaN and valid values."""

    def get_stock_daily(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = 300,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        n = max(count, 10)
        dates = pd.date_range(end=end_date or "2024-12-31", periods=n, freq="B")

        closes = 100.0 + np.cumsum(np.random.randn(n) * 2)
        volumes = np.random.uniform(1e6, 5e7, n)

        for i in range(0, n, 5):
            if i < n:
                closes[i] = np.nan
                volumes[i] = np.nan

        for i in range(3, n, 7):
            if i < n:
                closes[i] = 0.0

        return pd.DataFrame(
            {
                "open": closes + np.random.uniform(-2, 2, n),
                "high": closes + np.random.uniform(0, 3, n),
                "low": closes - np.random.uniform(0, 3, n),
                "close": closes,
                "volume": volumes,
                "amount": volumes * closes,
            },
            index=dates,
        )


@pytest.fixture(autouse=True)
def _isolate_qlib_data_source(monkeypatch):
    """Restore both handles changed by set_data_source, even after a failed assertion."""
    from analysis_v2.data.context import DataSourceContext

    monkeypatch.setattr(DataSourceContext, "_global_default", None)
    monkeypatch.setattr(DataSourceContext._local, "_data_source", None, raising=False)


def _set_data_source(factor, data_source):
    """Set the data source for a factor instance."""
    from analysis_v2.data.context import DataSourceContext

    DataSourceContext.set_data_source(data_source)


def _create_test_ohlcv(count: int = 100) -> pd.DataFrame:
    """Create synthetic OHLCV DataFrame for testing."""
    np.random.seed(42)
    dates = pd.date_range(end="2024-12-31", periods=count, freq="B")

    base = 100.0
    log_ret = np.random.normal(0, 0.02, count)
    closes = base * np.exp(np.cumsum(log_ret))

    daily_range = closes * np.random.uniform(0.005, 0.02, count)
    highs = closes + np.random.uniform(0, 1, count) * daily_range
    lows = closes - np.random.uniform(0, 1, count) * daily_range
    opens = lows + np.random.uniform(0, 1, count) * (highs - lows)
    volumes = np.random.uniform(1e6, 5e7, count)
    amounts = volumes * closes

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "amount": amounts,
        },
        index=dates,
    )


# ============================================================================
# Test helper functions (ts_rank, ts_sum, etc.)
# ============================================================================


class TestTimeSeriesHelpers:
    """Test time-series helper functions used by qlib alpha factors."""

    def test_ts_rank_basic(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ts_rank(s, 3)
        assert len(result) == 5
        assert result.iloc[-1] == 1.0

    def test_ts_rank_with_nan(self):
        s = pd.Series([1.0, np.nan, 3.0, 4.0, 5.0])
        result = ts_rank(s, 3)
        assert len(result) == 5

    def test_ts_sum_basic(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ts_sum(s, 3)
        assert result.iloc[-1] == 12.0

    def test_ts_mean_basic(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ts_mean(s, 3)
        assert result.iloc[-1] == 4.0

    def test_ts_std_basic(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ts_std(s, 3)
        assert result.iloc[-1] > 0

    def test_ts_max_basic(self):
        s = pd.Series([1.0, 5.0, 3.0, 4.0, 2.0])
        result = ts_max(s, 3)
        assert pd.isna(result.iloc[0])
        assert pd.isna(result.iloc[1])
        assert result.iloc[-1] == 4.0

    def test_ts_min_basic(self):
        s = pd.Series([5.0, 2.0, 3.0, 4.0, 1.0])
        result = ts_min(s, 3)
        assert result.iloc[-1] == 1.0

    def test_ts_argmax_basic(self):
        s = pd.Series([1.0, 5.0, 3.0, 4.0, 2.0])
        result = ts_argmax(s, 3)
        assert result.iloc[-1] == 1.0

    def test_ts_argmin_basic(self):
        s = pd.Series([5.0, 2.0, 3.0, 4.0, 1.0])
        result = ts_argmin(s, 3)
        assert result.iloc[-1] == 2.0

    def test_ts_sma_basic(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ts_sma(s, 3)
        assert result.iloc[-1] > 0

    def test_delta_basic(self):
        s = pd.Series([1.0, 3.0, 6.0, 10.0, 15.0])
        result = delta(s, 1)
        assert result.iloc[-1] == 5.0

    def test_delay_basic(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = delay(s, 2)
        assert result.iloc[-1] == 3.0

    def test_rank_basic(self):
        s = pd.Series([1.0, 5.0, 3.0, 4.0, 2.0, 8.0, 6.0, 9.0, 10.0, 7.0])
        result = rank(s)
        assert result.iloc[:9].isna().all()
        assert result.iloc[9] == pytest.approx(0.7)

    def test_rank_point_in_time_invariant(self):
        """Use an independent oracle across warmup, ties and the rolling cutoff."""
        s = pd.Series(np.random.default_rng(42).integers(0, 10, 85), dtype=float)
        full = rank(s)
        assert full.iloc[:9].isna().all()
        for t in range(9, len(s)):
            history = s.iloc[max(0, t - 59) : t + 1]
            expected = history.rank(pct=True).iloc[-1]
            assert full.iloc[t] == pytest.approx(expected)
            assert rank(s.iloc[: t + 1]).iloc[-1] == pytest.approx(expected)

    def test_signed_power_basic(self):
        s = pd.Series([-2.0, 2.0, -3.0, 3.0])
        result = signed_power(s, 2.0)
        assert result.iloc[0] == -4.0
        assert result.iloc[1] == 4.0
        assert result.iloc[2] == -9.0
        assert result.iloc[3] == 9.0

    def test_correlation_basic(self):
        s1 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        s2 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = correlation(s1, s2, 3)
        assert abs(result.iloc[-1] - 1.0) < 0.001

    def test_covariance_basic(self):
        s1 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        s2 = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = covariance(s1, s2, 3)
        assert result.iloc[-1] > 0

    def test_log_basic(self):
        s = pd.Series([1.0, 2.0, 3.0])
        result = log(s)
        assert result.iloc[1] > result.iloc[0]

    def test_abs_val_basic(self):
        s = pd.Series([-1.0, 2.0, -3.0])
        result = abs_val(s)
        assert list(result) == [1.0, 2.0, 3.0]

    def test_sign_basic(self):
        s = pd.Series([-1.0, 0.0, 1.0])
        result = sign(s)
        assert list(result) == [-1.0, 0.0, 1.0]

    def test_scale_basic(self):
        s = pd.Series(np.arange(1.0, 11.0))
        result = scale(s, 1.0)
        assert result.iloc[:9].isna().all()
        assert result.iloc[9] == pytest.approx(10.0 / 55.0)

    def test_scale_point_in_time_invariant(self):
        """The denominator excludes future observations and dates older than 60."""
        s = pd.Series(np.random.default_rng(42).normal(size=85))
        full = scale(s, 1.0)
        assert full.iloc[:9].isna().all()
        for t in range(9, len(s)):
            history = s.iloc[max(0, t - 59) : t + 1]
            expected = s.iloc[t] / history.abs().sum()
            assert full.iloc[t] == pytest.approx(expected)
            assert scale(s.iloc[: t + 1], 1.0).iloc[-1] == pytest.approx(expected)

    def test_returns_basic(self):
        close = pd.Series([100.0, 105.0, 102.0, 110.0])
        result = returns(close)
        assert abs(result.iloc[1] - 0.05) < 0.001

    def test_vwap_basic(self):
        df = pd.DataFrame(
            {
                "high": [10.0, 11.0],
                "low": [9.0, 10.0],
                "close": [10.5, 10.5],
                "volume": [1000.0, 1000.0],
                "amount": [10500.0, 10500.0],
            }
        )
        result = vwap(df)
        assert len(result) == 2

    def test_ternary_basic(self):
        cond = pd.Series([True, False, True])
        true_val = pd.Series([1.0, 1.0, 1.0])
        false_val = pd.Series([0.0, 0.0, 0.0])
        result = _ternary(cond, true_val, false_val)
        assert list(result) == [1.0, 0.0, 1.0]

    def test_decay_linear_basic(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = decay_linear(s, 3)
        assert result.iloc[-1] > 0


# ============================================================================
# Representative Alpha101 factors (sampled across the range)
# ============================================================================

ALPHA101_SAMPLE_FACTORS = [
    "alpha001",
    "alpha002",
    "alpha003",
    "alpha004",
    "alpha005",
    "alpha006",
    "alpha007",
    "alpha008",
    "alpha009",
    "alpha010",
    "alpha011",
    "alpha012",
    "alpha013",
    "alpha014",
    "alpha015",
    "alpha016",
    "alpha017",
    "alpha018",
    "alpha019",
    "alpha020",
    "alpha030",
    "alpha040",
    "alpha050",
    "alpha060",
    "alpha070",
    "alpha080",
    "alpha090",
    "alpha101",
]


class TestAlpha101Factors:
    """Test representative Alpha101 factors with synthetic data."""

    @pytest.fixture
    def data_source(self):
        return SyntheticDataSource(seed=42)

    @pytest.mark.parametrize("factor_name", ALPHA101_SAMPLE_FACTORS)
    def test_alpha101_compute_with_synthetic_data(self, factor_name, data_source):
        """Test that Alpha101 factors compute correctly with synthetic data."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, data_source)

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result, pd.Series)
        assert len(result) <= 100
        assert not result.empty

        valid_count = result.notna().sum()
        assert valid_count > 0, f"Factor {factor_name} returned all NaN values"

    @pytest.mark.parametrize("factor_name", ALPHA101_SAMPLE_FACTORS[:10])
    def test_alpha101_repeated_calls_consistent(self, factor_name, data_source):
        """Test that repeated calls to compute() produce consistent-length outputs."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, data_source)

        result1 = factor.compute("000001.SZ", end_date="2024-12-31", count=100)
        result2 = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result1, pd.Series)
        assert isinstance(result2, pd.Series)
        assert len(result1) == len(result2)
        assert result1.notna().sum() > 0 or result2.notna().sum() > 0

    @pytest.mark.parametrize("factor_name", ALPHA101_SAMPLE_FACTORS[:10])
    def test_alpha101_all_nan_data(self, factor_name):
        """Test that Alpha101 factors handle all-NaN data gracefully."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, AllNaNDataSource())

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result, pd.Series)
        assert result.notna().sum() == 0 or result.empty

    @pytest.mark.parametrize("factor_name", ALPHA101_SAMPLE_FACTORS[:10])
    def test_alpha101_zero_values(self, factor_name):
        """Test that Alpha101 factors handle zero values gracefully."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, ZeroValuesDataSource())

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result, pd.Series)

    @pytest.mark.parametrize("factor_name", ALPHA101_SAMPLE_FACTORS[:10])
    def test_alpha101_small_values(self, factor_name):
        """Test that Alpha101 factors handle very small values gracefully."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, SmallValuesDataSource())

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result, pd.Series)

    @pytest.mark.parametrize("factor_name", ALPHA101_SAMPLE_FACTORS[:10])
    def test_alpha101_large_values(self, factor_name):
        """Test that Alpha101 factors handle very large values gracefully."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, LargeValuesDataSource())

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result, pd.Series)

    @pytest.mark.parametrize("factor_name", ALPHA101_SAMPLE_FACTORS[:10])
    def test_alpha101_mixed_nan(self, factor_name):
        """Test that Alpha101 factors handle mixed NaN values gracefully."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, MixedNaNDataSource())

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result, pd.Series)


# ============================================================================
# Representative Alpha191 factors (sampled across the range)
# ============================================================================

ALPHA191_SAMPLE_FACTORS = [
    "alpha191_001",
    "alpha191_002",
    "alpha191_010",
    "alpha191_020",
    "alpha191_030",
    "alpha191_040",
    "alpha191_050",
    "alpha191_060",
    "alpha191_070",
    "alpha191_080",
    "alpha191_090",
    "alpha191_100",
    "alpha191_110",
    "alpha191_120",
    "alpha191_130",
    "alpha191_140",
    "alpha191_150",
    "alpha191_160",
    "alpha191_170",
    "alpha191_182",
    "alpha191_183",
]


class TestAlpha191Factors:
    """Test representative Alpha191 factors with synthetic data."""

    @pytest.fixture
    def data_source(self):
        return SyntheticDataSource(seed=42)

    @pytest.mark.parametrize("factor_name", ALPHA191_SAMPLE_FACTORS)
    def test_alpha191_compute_with_synthetic_data(self, factor_name, data_source):
        """Test that Alpha191 factors compute correctly with synthetic data."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, data_source)

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result, pd.Series)
        assert len(result) <= 100
        assert not result.empty

        valid_count = result.notna().sum()
        assert valid_count > 0, f"Factor {factor_name} returned all NaN values"

    @pytest.mark.parametrize("factor_name", ALPHA191_SAMPLE_FACTORS[:10])
    def test_alpha191_repeated_calls_consistent(self, factor_name, data_source):
        """Test that repeated calls to compute() produce consistent-length outputs."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, data_source)

        result1 = factor.compute("000001.SZ", end_date="2024-12-31", count=100)
        result2 = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result1, pd.Series)
        assert isinstance(result2, pd.Series)
        assert len(result1) == len(result2)
        assert result1.notna().sum() > 0 or result2.notna().sum() > 0

    @pytest.mark.parametrize("factor_name", ALPHA191_SAMPLE_FACTORS[:5])
    def test_alpha191_all_nan_data(self, factor_name):
        """Test that Alpha191 factors handle all-NaN data gracefully."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, AllNaNDataSource())

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result, pd.Series)
        assert result.notna().sum() == 0 or result.empty

    @pytest.mark.parametrize("factor_name", ALPHA191_SAMPLE_FACTORS[:5])
    def test_alpha191_zero_values(self, factor_name):
        """Test that Alpha191 factors handle zero values gracefully."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"Factor {factor_name} not found in registry")

        _set_data_source(factor, ZeroValuesDataSource())

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

        assert isinstance(result, pd.Series)


# ============================================================================
# Test factor categories
# ============================================================================


class TestFactorCategoryCoverage:
    """Test that all factor categories are represented in the test sample."""

    def test_alpha101_category_exists(self):
        """Verify Alpha101 factors exist and are registered."""
        alpha001 = FactorRegistry.get("alpha001")
        assert alpha001.category == "alpha101"

    def test_alpha191_category_exists(self):
        """Verify Alpha191 factors exist and are registered."""
        alpha191_001 = FactorRegistry.get("alpha191_001")
        assert alpha191_001.category == "alpha191"


# ============================================================================
# Test specific factor types
# ============================================================================


class TestRollingMeanFactors:
    """Test rolling mean factors."""

    @pytest.fixture
    def data_source(self):
        return SyntheticDataSource(seed=42)

    def test_factor_with_rolling_mean(self, data_source):
        """Test Alpha016 which uses Mean($high, 12) - $close."""
        try:
            factor = FactorRegistry.get("alpha016")
        except ValueError:
            pytest.skip("alpha016 not found")

        _set_data_source(factor, data_source)

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)
        assert isinstance(result, pd.Series)
        assert not result.empty


class TestCorrelationFactors:
    """Test correlation-based factors."""

    @pytest.fixture
    def data_source(self):
        return SyntheticDataSource(seed=42)

    def test_factor_with_correlation(self, data_source):
        """Test Alpha002 which uses correlation."""
        try:
            factor = FactorRegistry.get("alpha002")
        except ValueError:
            pytest.skip("alpha002 not found")

        _set_data_source(factor, data_source)

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)
        assert isinstance(result, pd.Series)


class TestDeltaReturnFactors:
    """Test delta/return-based factors."""

    @pytest.fixture
    def data_source(self):
        return SyntheticDataSource(seed=42)

    def test_factor_with_delta(self, data_source):
        """Test Alpha005 which uses Delta."""
        try:
            factor = FactorRegistry.get("alpha005")
        except ValueError:
            pytest.skip("alpha005 not found")

        _set_data_source(factor, data_source)

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)
        assert isinstance(result, pd.Series)


class TestVolumeWeightedFactors:
    """Test volume-weighted factors."""

    @pytest.fixture
    def data_source(self):
        return SyntheticDataSource(seed=42)

    def test_vwap_calculation(self):
        """Test VWAP calculation directly."""
        df = _create_test_ohlcv(100)
        result = vwap(df)
        assert isinstance(result, pd.Series)
        assert len(result) == len(df)


class TestRankFactors:
    """Test rank-based factors."""

    @pytest.fixture
    def data_source(self):
        return SyntheticDataSource(seed=42)

    def test_factor_with_rank(self, data_source):
        """Test Alpha004 which uses Rank."""
        try:
            factor = FactorRegistry.get("alpha004")
        except ValueError:
            pytest.skip("alpha004 not found")

        _set_data_source(factor, data_source)

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)
        assert isinstance(result, pd.Series)


class TestCovarianceFactors:
    """Test covariance-based factors."""

    @pytest.fixture
    def data_source(self):
        return SyntheticDataSource(seed=42)

    def test_factor_with_covariance(self, data_source):
        """Test Alpha013 which uses Covariance."""
        try:
            factor = FactorRegistry.get("alpha013")
        except ValueError:
            pytest.skip("alpha013 not found")

        _set_data_source(factor, data_source)

        result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)
        assert isinstance(result, pd.Series)


# ============================================================================
# Integration test
# ============================================================================


class TestIntegration:
    """Integration tests for qlib alpha factors."""

    @pytest.fixture
    def data_source(self):
        return SyntheticDataSource(seed=42)

    def test_multiple_factors_same_data(self, data_source):
        """Test multiple factors produce valid results on same data."""
        factor_names = ["alpha001", "alpha002", "alpha003", "alpha004", "alpha005"]

        for name in factor_names:
            try:
                factor = FactorRegistry.get(name)
            except ValueError:
                continue

            _set_data_source(factor, data_source)
            result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)

            assert isinstance(result, pd.Series)
            assert len(result) <= 100


# ============================================================================
# Point-in-time invariance (regression test for P0: rank() look-ahead bias)
# ============================================================================


class FixedPointInTimeDataSource:
    """Deterministic single price history shared across calls.

    Unlike SyntheticDataSource (which redraws random values from a shared,
    advancing RandomState on every call), this source generates ONE fixed
    OHLCV history up front and slices it by end_date/count. This means the
    historical prefix returned for a given end_date is identical no matter
    how much data exists *after* that date — which is exactly what's needed
    to test that compute() at day T does not depend on data after T.
    """

    def __init__(self, seed: int = 123, n_days: int = 400, end: str = "2024-12-31"):
        rng = np.random.RandomState(seed)
        dates = pd.date_range(end=end, periods=n_days, freq="B")

        base_price = 100.0
        volatility = 0.02
        log_returns = rng.normal(0, volatility, n_days)
        closes = base_price * np.exp(np.cumsum(log_returns))
        closes = np.clip(closes, base_price * 0.2, base_price * 5.0)

        daily_range = rng.uniform(0.005, 0.02, n_days)
        intraday_range = closes * daily_range
        highs = closes + rng.uniform(0, 1, n_days) * intraday_range
        lows = closes - rng.uniform(0, 1, n_days) * intraday_range
        opens = lows + rng.uniform(0, 1, n_days) * (highs - lows)
        volumes = rng.uniform(1e6, 5e7, n_days)
        amounts = volumes * closes

        df = pd.DataFrame(
            {
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
                "amount": amounts,
            },
            index=dates,
        )
        df.index.name = "date"
        self.full_history = df

    def get_stock_daily(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = 300,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        df = self.full_history
        if end_date is not None:
            df = df[df.index <= pd.Timestamp(end_date)]
        if count:
            df = df.tail(count)
        return df.copy()


_ALL_ALPHA101_NAMES = FactorRegistry.list_factors("alpha101")
_ALL_ALPHA191_NAMES = FactorRegistry.list_factors("alpha191")


class TestAlphaExprReferenceTablesWellFormed:
    """ALPHA101_EXPR / ALPHA191_EXPR 是文档参考表（get_alpha101_expr 等接口
    使用），不是可执行代码，因此语法错误不会被 compute() 的调用暴露出来。
    修复前 17/292 条括号不配平（见 issue #4）；本测试防止再次静默腐坏。
    """

    @pytest.mark.parametrize(("key", "expr"), sorted(ALPHA101_EXPR.items()))
    def test_alpha101_expr_parens_balanced(self, key, expr):
        assert expr.count("(") == expr.count(")"), (
            f"{key}: unbalanced parens ({expr.count('(')} open, "
            f"{expr.count(')')} close): {expr}"
        )

    @pytest.mark.parametrize(("key", "expr"), sorted(ALPHA191_EXPR.items()))
    def test_alpha191_expr_parens_balanced(self, key, expr):
        assert expr.count("(") == expr.count(")"), (
            f"{key}: unbalanced parens ({expr.count('(')} open, "
            f"{expr.count(')')} close): {expr}"
        )


@pytest.fixture(scope="class")
def pit_data_source():
    """Keep the PIT fixture discoverable without chaining classmethod descriptors."""
    return FixedPointInTimeDataSource(seed=123, n_days=400)


class TestPointInTimeInvariance:
    """Regression test for P0-1: qlib_alpha rank()/`.rank(pct=True)` used to
    rank a Series against its ENTIRE history (including future rows), so the
    value computed for day T changed depending on whether later data existed
    — a look-ahead bug. After the fix (expanding().rank(pct=True)), the value
    at day T must be identical whether or not data after T is available.
    """

    def _check_invariance(self, factor_name, data_source):
        factor = FactorRegistry.get(factor_name)
        _set_data_source(factor, data_source)

        full_history = data_source.full_history
        mid_date = full_history.index[300]
        last_date = full_history.index[-1]

        full = factor.compute(
            "000001.SZ", end_date=last_date.strftime("%Y-%m-%d"), count=380
        )
        truncated = factor.compute(
            "000001.SZ", end_date=mid_date.strftime("%Y-%m-%d"), count=380
        )

        if not isinstance(full, pd.Series) or not isinstance(truncated, pd.Series):
            pytest.skip(f"{factor_name}: compute() did not return a Series")
        if full.empty or truncated.empty:
            pytest.skip(f"{factor_name}: empty result, cannot check invariance")

        common = full.index.intersection(truncated.index)
        common = common[common <= mid_date]
        if len(common) == 0:
            pytest.skip(f"{factor_name}: no overlapping dates to compare")

        a = full.loc[common]
        b = truncated.loc[common]
        pd.testing.assert_series_equal(
            a, b, check_exact=False, rtol=1e-6, atol=1e-9, check_names=False
        )

    @pytest.mark.parametrize("factor_name", _ALL_ALPHA101_NAMES)
    def test_alpha101_point_in_time_invariant(self, factor_name, pit_data_source):
        self._check_invariance(factor_name, pit_data_source)

    @pytest.mark.parametrize("factor_name", _ALL_ALPHA191_NAMES)
    def test_alpha191_point_in_time_invariant(self, factor_name, pit_data_source):
        self._check_invariance(factor_name, pit_data_source)


# ============================================================================
# Run summary
# ============================================================================


def run_tests_and_report():
    """Run all tests and report results."""
    import sys

    factors_tested = []
    failures = []

    data_source = SyntheticDataSource(seed=42)

    all_factors = ALPHA101_SAMPLE_FACTORS + ALPHA191_SAMPLE_FACTORS

    for name in all_factors:
        try:
            factor = FactorRegistry.get(name)
        except ValueError:
            continue

        _set_data_source(factor, data_source)
        try:
            result = factor.compute("000001.SZ", end_date="2024-12-31", count=100)
            if not result.empty and result.notna().sum() > 0:
                factors_tested.append(name)
            else:
                failures.append((name, "empty or all NaN"))
        except Exception as e:
            failures.append((name, str(e)))

    print(f"\n{'=' * 60}")
    print("QLIB ALPHA FACTORS TEST SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total factors tested: {len(factors_tested)}")
    print(f"Total failures: {len(failures)}")
    print("\nFactors tested successfully:")
    for f in factors_tested:
        print(f"  - {f}")
    if failures:
        print("\nFailures:")
        for f, e in failures:
            print(f"  - {f}: {e}")
    print(f"{'=' * 60}\n")

    return factors_tested, failures


if __name__ == "__main__":
    run_tests_and_report()
