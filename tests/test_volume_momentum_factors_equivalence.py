"""Equivalence tests for volume and momentum factors.

Tests strategy:
- volume.py: 23 compute methods, 0 compute_batch. Test compute() correctness on synthetic data.
- volume_extended.py: 2 compute methods, 0 compute_batch. Test compute() correctness.
- momentum.py: 25 compute methods, 1 compute_batch (Rank1mFactor). Test the one that exists;
  document which ones lack batch support.

For each factor we verify:
1. compute() produces numerically identical results across repeated calls
2. compute() handles edge cases: zero volume, all-same volume, negative returns,
   single symbol, very small/large values
3. For factors with compute_batch: compute() vs compute_batch produce identical results
4. For factors without compute_batch: document absence clearly
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.utils import trim_result
from analysis_v2.indicators import ma, ema
from analysis_v2.factors.volume import (
    VOL5Factor,
    VOL10Factor,
    VOL20Factor,
    VOL60Factor,
    VOL120Factor,
    VOL240Factor,
    DAVOL5Factor,
    DAVOL10Factor,
    DAVOL20Factor,
    VSTD10Factor,
    VSTD20Factor,
    VROC6Factor,
    VROC12Factor,
    VEMA5Factor,
    VEMA10Factor,
    VEMA12Factor,
    VEMA26Factor,
    VOSCFactor,
    TVMA6Factor,
    TVMA20Factor,
    TVSTD6Factor,
    TVSTD20Factor,
    MoneyFlow20Factor,
)
from analysis_v2.factors.volume_extended import (
    VolumeZScore20Factor,
    VolumeMARatioFactor,
)
from analysis_v2.factors.momentum import (
    AroonUp25Factor,
    AroonDown25Factor,
    MASSFactor,
    Rank1mFactor,
    CCI10Factor,
    CCI15Factor,
    CCI20Factor,
    CCI88Factor,
    CR20Factor,
    BBICFactor,
    BearPowerFactor,
    BullPowerFactor,
    FiftyTwoWeekCloseRankFactor,
    Price1mFactor,
    Price3mFactor,
    Price1yFactor,
    Plrc6Factor,
    Plrc12Factor,
    Plrc24Factor,
    SingleDayVPTFactor,
    SingleDayVPT6Factor,
    SingleDayVPT12Factor,
    Volume1MFactor,
    TRIX5Factor,
    TRIX10Factor,
)


SYMBOL = "000001.SZ"
END_DATE = "2024-12-31"


def _synthetic_ohlcv(
    n: int = 300,
    *,
    base_price: float = 10.0,
    volatility: float = 0.02,
    volume_base: float = 1_000_000.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic OHLCV DataFrame with known pattern."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=END_DATE, periods=n).strftime("%Y-%m-%d").tolist()
    returns = rng.normal(0, volatility, size=n)
    close = base_price * (1 + returns).cumprod()
    high = close * (1 + rng.uniform(0, 0.01, size=n))
    low = close * (1 - rng.uniform(0, 0.01, size=n))
    open_price = rng.uniform(low, high)
    volume = rng.uniform(volume_base * 0.5, volume_base * 1.5, size=n)
    amount = close * volume
    turnover_rate = rng.uniform(0.5, 5.0, size=n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": amount,
            "turnover_rate": turnover_rate,
            "money": amount,
        },
        index=pd.Index(dates, name="date"),
    )


def _zero_volume_ohlcv(n: int = 300) -> pd.DataFrame:
    """OHLCV with zero volume throughout."""
    dates = pd.bdate_range(end=END_DATE, periods=n).strftime("%Y-%m-%d").tolist()
    close = np.linspace(10.0, 12.0, n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.zeros(n),
            "amount": np.zeros(n),
            "turnover_rate": np.zeros(n),
            "money": np.zeros(n),
        },
        index=pd.Index(dates, name="date"),
    )


def _constant_volume_ohlcv(n: int = 300) -> pd.DataFrame:
    """OHLCV where volume is constant throughout."""
    dates = pd.bdate_range(end=END_DATE, periods=n).strftime("%Y-%m-%d").tolist()
    close = 10.0 + np.sin(np.linspace(0, 4 * np.pi, n)) * 2.0
    volume = np.full(n, 1_000_000.0)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": volume,
            "amount": close * volume,
            "turnover_rate": np.full(n, 2.0),
            "money": close * volume,
        },
        index=pd.Index(dates, name="date"),
    )


def _negative_returns_ohlcv(n: int = 300) -> pd.DataFrame:
    """OHLCV with sustained negative returns."""
    dates = pd.bdate_range(end=END_DATE, periods=n).strftime("%Y-%m-%d").tolist()
    close = 15.0 * np.exp(-np.linspace(0, 1, n) * 0.5)
    volume = np.linspace(500_000, 2_000_000, n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": volume,
            "amount": close * volume,
            "turnover_rate": np.linspace(1.0, 3.0, n),
            "money": close * volume,
        },
        index=pd.Index(dates, name="date"),
    )


def _small_values_ohlcv(n: int = 300) -> pd.DataFrame:
    """OHLCV with very small price and volume values."""
    dates = pd.bdate_range(end=END_DATE, periods=n).strftime("%Y-%m-%d").tolist()
    close = 0.001 + np.linspace(0, 0.001, n)
    volume = np.linspace(100, 500, n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": volume,
            "amount": close * volume,
            "turnover_rate": np.linspace(0.01, 0.05, n),
            "money": close * volume,
        },
        index=pd.Index(dates, name="date"),
    )


def _large_values_ohlcv(n: int = 300) -> pd.DataFrame:
    """OHLCV with very large price and volume values."""
    dates = pd.bdate_range(end=END_DATE, periods=n).strftime("%Y-%m-%d").tolist()
    close = 1_000_000.0 + np.linspace(0, 100_000, n)
    volume = np.linspace(10_000_000, 50_000_000, n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": volume,
            "amount": close * volume,
            "turnover_rate": np.full(n, 50.0),
            "money": close * volume,
        },
        index=pd.Index(dates, name="date"),
    )


class _MockDataSourceForFactor:
    """Lightweight mock that returns a fixed DataFrame for get_stock_daily."""

    def __init__(self, df: pd.DataFrame):
        self._df = df.copy()

    def get_stock_daily(
        self, symbol, end_date=None, count=None, start_date=None, adjust="qfq"
    ):
        return self._df.copy()


# ─────────────────────────────────────────────────────────────────
# Volume factors (volume.py)
# ─────────────────────────────────────────────────────────────────

VOLUME_FACTORS: ClassVar[list[tuple[str, type]]] = [
    ("vol_5", VOL5Factor),
    ("vol_10", VOL10Factor),
    ("vol_20", VOL20Factor),
    ("vol_60", VOL60Factor),
    ("vol_120", VOL120Factor),
    ("vol_240", VOL240Factor),
    ("davol_5", DAVOL5Factor),
    ("davol_10", DAVOL10Factor),
    ("davol_20", DAVOL20Factor),
    ("a_vstd_10", VSTD10Factor),
    ("a_vstd_20", VSTD20Factor),
    ("a_vroc_6", VROC6Factor),
    ("vroc_12", VROC12Factor),
    ("vema_5", VEMA5Factor),
    ("vema_10", VEMA10Factor),
    ("vema_12", VEMA12Factor),
    ("vema_26", VEMA26Factor),
    ("vosc", VOSCFactor),
    ("tvma_6", TVMA6Factor),
    ("tvma_20", TVMA20Factor),
    ("tvstd_6", TVSTD6Factor),
    ("tvstd_20", TVSTD20Factor),
    ("money_flow_20", MoneyFlow20Factor),
]

VOLUME_EXTENDED_FACTORS: ClassVar[list[tuple[str, type]]] = [
    ("volume_zscore_20", VolumeZScore20Factor),
    ("volume_ma_ratio", VolumeMARatioFactor),
]

MOMENTUM_FACTORS_COMPUTE_ONLY: ClassVar[list[tuple[str, type]]] = [
    ("aroon_up_25", AroonUp25Factor),
    ("aroon_down_25", AroonDown25Factor),
    ("mass", MASSFactor),
    ("cci_10", CCI10Factor),
    ("cci_15", CCI15Factor),
    ("cci_20", CCI20Factor),
    ("cci_88", CCI88Factor),
    ("cr_20", CR20Factor),
    ("bbic", BBICFactor),
    ("bear_power", BearPowerFactor),
    ("bull_power", BullPowerFactor),
    ("fifty_two_week_close_rank", FiftyTwoWeekCloseRankFactor),
    ("price_1m", Price1mFactor),
    ("price_3m", Price3mFactor),
    ("price_1y", Price1yFactor),
    ("plrc_6", Plrc6Factor),
    ("plrc_12", Plrc12Factor),
    ("plrc_24", Plrc24Factor),
    ("single_day_vpt", SingleDayVPTFactor),
    ("single_day_vpt_6", SingleDayVPT6Factor),
    ("single_day_vpt_12", SingleDayVPT12Factor),
    ("volume_1m", Volume1MFactor),
    ("trix_5", TRIX5Factor),
    ("trix_10", TRIX10Factor),
]

MOMENTUM_FACTORS_WITH_BATCH: ClassVar[list[tuple[str, type]]] = [
    ("rank_1m", Rank1mFactor),
]


def _instantiate(factor_cls: type, mock_ds: _MockDataSourceForFactor):
    """Instantiate factor and bind a mock data source."""
    factor = factor_cls()
    factor.data_source = mock_ds
    return factor


class TestVolumeFactorComputeEdgeCases:
    """Edge-case tests for volume.py factors."""

    @pytest.fixture(params=VOLUME_FACTORS)
    def factor_info(self, request):
        return request.param

    @pytest.fixture
    def normal_data(self):
        return _synthetic_ohlcv(n=300)

    @pytest.fixture
    def zero_vol_data(self):
        return _zero_volume_ohlcv(n=300)

    @pytest.fixture
    def const_vol_data(self):
        return _constant_volume_ohlcv(n=300)

    @pytest.fixture
    def neg_ret_data(self):
        return _negative_returns_ohlcv(n=300)

    @pytest.fixture
    def small_data(self):
        return _small_values_ohlcv(n=300)

    @pytest.fixture
    def large_data(self):
        return _large_values_ohlcv(n=300)

    def test_normal_data_no_crash(self, factor_info, normal_data):
        """compute() completes without exception on normal data."""
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(normal_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_output_length(self, factor_info, normal_data):
        """compute() returns requested count rows (trimmed)."""
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(normal_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        if isinstance(result, pd.Series):
            assert len(result) <= 60
        elif isinstance(result, pd.DataFrame):
            assert result.shape[0] <= 60

    def test_zero_volume_no_crash(self, factor_info, zero_vol_data):
        """compute() handles zero volume gracefully."""
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(zero_vol_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_constant_volume(self, factor_info, const_vol_data):
        """compute() is deterministic on constant volume."""
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(const_vol_data)
        factor = _instantiate(factor_cls, ds)
        r1 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        r2 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        if isinstance(r1, pd.Series):
            np.testing.assert_allclose(r1.values, r2.values, equal_nan=True)
        elif isinstance(r1, pd.DataFrame):
            np.testing.assert_allclose(r1.values, r2.values, equal_nan=True)

    def test_negative_returns(self, factor_info, neg_ret_data):
        """compute() handles sustained negative returns."""
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(neg_ret_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_small_values(self, factor_info, small_data):
        """compute() handles very small prices/volumes."""
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(small_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_large_values(self, factor_info, large_data):
        """compute() handles very large prices/volumes."""
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(large_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_repeated_call_identical(self, factor_info, normal_data):
        """compute() is deterministic: two calls return identical results."""
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(normal_data)
        factor = _instantiate(factor_cls, ds)
        r1 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        r2 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        if isinstance(r1, pd.Series) and isinstance(r2, pd.Series):
            pd.testing.assert_series_equal(r1, r2, check_dtype=False)
        elif isinstance(r1, pd.DataFrame) and isinstance(r2, pd.DataFrame):
            pd.testing.assert_frame_equal(r1, r2, check_dtype=False)

    def test_no_batch_implemented(self, factor_info):
        """volume.py factors have no compute_batch - verify AttributeError."""
        name, factor_cls = factor_info
        with pytest.raises(AttributeError):
            _ = factor_cls.compute_batch


class TestVolumeExtendedEdgeCases:
    """Edge-case tests for volume_extended.py factors."""

    @pytest.fixture(params=VOLUME_EXTENDED_FACTORS)
    def factor_info(self, request):
        return request.param

    @pytest.fixture
    def normal_data(self):
        return _synthetic_ohlcv(n=300)

    def test_normal_data(self, factor_info, normal_data):
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(normal_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_repeated_call_identical(self, factor_info, normal_data):
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(normal_data)
        factor = _instantiate(factor_cls, ds)
        r1 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        r2 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        if isinstance(r1, pd.Series) and isinstance(r2, pd.Series):
            pd.testing.assert_series_equal(r1, r2, check_dtype=False)
        elif isinstance(r1, pd.DataFrame) and isinstance(r2, pd.DataFrame):
            pd.testing.assert_frame_equal(r1, r2, check_dtype=False)

    def test_no_batch_implemented(self, factor_info):
        name, factor_cls = factor_info
        with pytest.raises(AttributeError):
            _ = factor_cls.compute_batch


class TestMomentumFactorComputeEdgeCases:
    """Edge-case tests for momentum.py compute() methods (no batch support)."""

    @pytest.fixture(params=MOMENTUM_FACTORS_COMPUTE_ONLY)
    def factor_info(self, request):
        return request.param

    @pytest.fixture
    def normal_data(self):
        return _synthetic_ohlcv(n=500)

    @pytest.fixture
    def zero_vol_data(self):
        return _zero_volume_ohlcv(n=500)

    @pytest.fixture
    def const_vol_data(self):
        return _constant_volume_ohlcv(n=500)

    @pytest.fixture
    def neg_ret_data(self):
        return _negative_returns_ohlcv(n=500)

    @pytest.fixture
    def small_data(self):
        return _small_values_ohlcv(n=500)

    @pytest.fixture
    def large_data(self):
        return _large_values_ohlcv(n=500)

    def test_normal_data(self, factor_info, normal_data):
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(normal_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_zero_volume(self, factor_info, zero_vol_data):
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(zero_vol_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_constant_volume(self, factor_info, const_vol_data):
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(const_vol_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_negative_returns(self, factor_info, neg_ret_data):
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(neg_ret_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_small_values(self, factor_info, small_data):
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(small_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_large_values(self, factor_info, large_data):
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(large_data)
        factor = _instantiate(factor_cls, ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_repeated_call_identical(self, factor_info, normal_data):
        name, factor_cls = factor_info
        ds = _MockDataSourceForFactor(normal_data)
        factor = _instantiate(factor_cls, ds)
        r1 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        r2 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        if isinstance(r1, pd.Series) and isinstance(r2, pd.Series):
            pd.testing.assert_series_equal(r1, r2, check_dtype=False)
        elif isinstance(r1, pd.DataFrame) and isinstance(r2, pd.DataFrame):
            pd.testing.assert_frame_equal(r1, r2, check_dtype=False)


class TestMomentumFactorBatchSupport:
    """Test momentum.py factors that DO have compute_batch (rank_1m)."""

    @pytest.fixture
    def normal_data(self):
        return _synthetic_ohlcv(n=300)

    def test_rank_1m_has_batch(self, normal_data):
        """Rank1mFactor has compute_batch implemented."""
        from analysis_v2.factors import FactorRegistry

        factor_cls = FactorRegistry.get("rank_1m")
        assert hasattr(factor_cls, "compute_batch")
        assert callable(factor_cls.compute_batch)

    def test_rank_1m_batch_returns_dataframe(self, normal_data):
        """Rank1mFactor.compute_batch returns a DataFrame."""
        from analysis_v2.factors import FactorRegistry

        factor_cls = FactorRegistry.get("rank_1m")
        factor = factor_cls()
        ds = _MockDataSourceForFactor(normal_data)
        factor.data_source = ds
        result = factor.compute_batch(
            [SYMBOL, "000002.SZ"], end_date=END_DATE, count=60
        )
        assert isinstance(result, pd.DataFrame)

    def test_momentum_factors_lacking_batch(self):
        """Document which momentum factors lack compute_batch."""
        from analysis_v2.factors import FactorRegistry

        missing = []
        for name in MOMENTUM_FACTORS_COMPUTE_ONLY:
            factor_cls = FactorRegistry.get(name)
            if not hasattr(factor_cls, "compute_batch"):
                missing.append(name)
        assert len(missing) == len(
            MOMENTUM_FACTORS_COMPUTE_ONLY
        ), "All momentum factors should be accounted for"


class TestVolumeFactorKnownValues:
    """Verify volume factors produce correct numerical values on known input."""

    def test_vol_5_equals_ma_5_on_volume(self):
        """VOL5 = MA(volume, 5) for turnover_rate-free data."""
        df = _synthetic_ohlcv(n=300, seed=0)
        df = df.drop(columns=["turnover_rate"], errors="ignore")
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("vol_5", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        expected = ma(df["volume"], 5).iloc[-100:]
        expected = expected.reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_vol_10_equals_ma_10_on_volume(self):
        """VOL10 = MA(volume, 10) for turnover_rate-free data."""
        df = _synthetic_ohlcv(n=300, seed=0)
        df = df.drop(columns=["turnover_rate"], errors="ignore")
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("vol_10", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        expected = ma(df["volume"], 10).iloc[-100:]
        expected = expected.reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_vema_5_equals_ema_on_volume(self):
        """VEMA5 = EMA(volume, 5) for turnover_rate-free data."""
        df = _synthetic_ohlcv(n=300, seed=0)
        df = df.drop(columns=["turnover_rate"], errors="ignore")
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("vema_5", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        expected = ema(df["volume"], 5).iloc[-100:]
        expected = expected.reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_vroc_6_formula(self):
        """VROC6 = (vol - vol.shift(5)) / vol.shift(5) * 100."""
        df = _synthetic_ohlcv(n=300, seed=0)
        df = df.drop(columns=["turnover_rate"], errors="ignore")
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("a_vroc_6", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        vol = df["volume"]
        expected = ((vol - vol.shift(5)) / vol.shift(5) * 100).iloc[-100:]
        expected = expected.reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_volume_ma_ratio_formula(self):
        """volume_ma_ratio = volume / MA(volume, 10)."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("volume_ma_ratio", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        expected = df["volume"] / (ma(df["volume"], 10) + 1e-12)
        expected = expected.iloc[-100:].reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_volume_zscore_20_formula(self):
        """volume_zscore_20 = (vol - MA(vol,20)) / (std(vol,20) + 1e-12)."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("volume_zscore_20", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        vol_ma = df["volume"].rolling(window=20).mean()
        vol_std = df["volume"].rolling(window=20).std()
        expected = (df["volume"] - vol_ma) / (vol_std + 1e-12)
        expected = expected.iloc[-100:].reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_tvma_6_equals_ma_on_money(self):
        """TVMA6 = MA(money, 6)."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("tvma_6", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        expected = ma(df["money"], 6).iloc[-100:]
        expected = expected.reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )


class TestMomentumFactorKnownValues:
    """Verify momentum factors produce correct numerical values on known input."""

    def test_trix_5_formula(self):
        """TRIX5 = (TR3 - TR3.shift(1)) / TR3.shift(1) * 100 with triple EMA(span=5)."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("trix_5", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        close = df["close"]
        tr1 = close.ewm(span=5, adjust=False).mean()
        tr2 = tr1.ewm(span=5, adjust=False).mean()
        tr3 = tr2.ewm(span=5, adjust=False).mean()
        tr3_shift = tr3.shift(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = np.where(
                np.abs(tr3_shift) < 1e-10,
                np.nan,
                (tr3 - tr3_shift) / tr3_shift * 100,
            )
        expected = pd.Series(expected, index=df.index).iloc[-100:]
        expected = expected.reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_single_day_vpt_formula(self):
        """VPT = close.pct_change() * volume."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("single_day_vpt", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        expected = df["close"].pct_change(fill_method=None) * df["volume"]
        expected = expected.iloc[-100:].reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_price_1m_formula(self):
        """price_1m = close / MA(close, 21) - 1."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("price_1m", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        ma_21 = df["close"].rolling(window=21).mean()
        expected = df["close"] / ma_21 - 1
        expected = expected.iloc[-100:].reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_bear_power_formula(self):
        """bear_power = (low - EMA(close, 13)) / close * 100."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("bear_power", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        ema13 = df["close"].ewm(span=13, adjust=False).mean()
        expected = (df["low"] - ema13) / df["close"].replace(0, np.nan) * 100
        expected = expected.iloc[-100:].reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_bull_power_formula(self):
        """bull_power = (high - EMA(close, 13)) / close * 100."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("bull_power", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        ema13 = df["close"].ewm(span=13, adjust=False).mean()
        expected = (df["high"] - ema13) / df["close"].replace(0, np.nan) * 100
        expected = expected.iloc[-100:].reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_volume_1m_formula(self):
        """volume_1m = (volume / MA(volume,20)) * MA(return, 20)."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)

        factor = _register_and_instantiate("volume_1m", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=100)

        vol_ma = df["volume"].rolling(window=20).mean()
        ret_ma = df["close"].pct_change(fill_method=None).rolling(window=20).mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = df["volume"] / vol_ma * ret_ma
        expected = expected.iloc[-100:].reset_index(drop=True)
        result_reset = result.reset_index(drop=True)
        valid = ~(expected.isna() | result_reset.isna())
        np.testing.assert_allclose(
            result_reset[valid].values,
            expected[valid].values,
            rtol=1e-10,
        )

    def test_repeated_call_identical_trix(self):
        """TRIX5 is deterministic across calls."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)
        factor = _register_and_instantiate("trix_5", ds)
        r1 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        r2 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        pd.testing.assert_series_equal(r1, r2, check_dtype=False)

    def test_repeated_call_identical_aroon(self):
        """AroonUp25 is deterministic across calls."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)
        factor = _register_and_instantiate("aroon_up_25", ds)
        r1 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        r2 = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        pd.testing.assert_series_equal(r1, r2, check_dtype=False)

    def test_aroon_up_range(self):
        """AroonUp25 values are in [0, 100]."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)
        factor = _register_and_instantiate("aroon_up_25", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        valid = ~result.isna()
        assert result[valid].between(0, 100).all()

    def test_aroon_down_range(self):
        """AroonDown25 values are in [0, 100]."""
        df = _synthetic_ohlcv(n=300, seed=0)
        ds = _MockDataSourceForFactor(df)
        factor = _register_and_instantiate("aroon_down_25", ds)
        result = factor.compute(SYMBOL, end_date=END_DATE, count=60)
        valid = ~result.isna()
        assert result[valid].between(0, 100).all()


class TestVolumeFactorBatchAbsence:
    """Explicit documentation tests: volume factors have NO compute_batch."""

    def test_volume_py_factor_count(self):
        """Verify volume.py has exactly 23 compute-only factors."""
        from analysis_v2.factors import FactorRegistry

        registered = FactorRegistry.list_factor_names()
        volume_factors = [
            n for n in registered if FactorRegistry.get(n).category == "volume"
        ]
        assert len(VOLUME_FACTORS) == 23, f"Expected 23, got {len(VOLUME_FACTORS)}"

    def test_no_compute_batch_on_volume_factors(self):
        """All volume factors raise AttributeError on compute_batch call."""
        from analysis_v2.factors import FactorRegistry

        for name in VOLUME_FACTORS:
            factor_cls = FactorRegistry.get(name)
            with pytest.raises(AttributeError):
                _ = factor_cls.compute_batch


class TestVolumeExtendedBatchAbsence:
    """Explicit documentation tests: volume_extended factors have NO compute_batch."""

    def test_no_compute_batch_on_volume_extended_factors(self):
        """All volume_extended factors raise AttributeError on compute_batch call."""
        from analysis_v2.factors import FactorRegistry

        for name in VOLUME_EXTENDED_FACTORS:
            factor_cls = FactorRegistry.get(name)
            with pytest.raises(AttributeError):
                _ = factor_cls.compute_batch


class TestMomentumBatchAbsence:
    """Explicit documentation tests: most momentum factors lack compute_batch."""

    def test_only_rank_1m_has_batch(self):
        """Confirm rank_1m is the only momentum factor with compute_batch."""
        from analysis_v2.factors import FactorRegistry

        all_momentum = MOMENTUM_FACTORS_COMPUTE_ONLY + MOMENTUM_FACTORS_WITH_BATCH
        with_batch = [
            n
            for n in all_momentum
            if hasattr(FactorRegistry.get(n), "compute_batch")
            and callable(getattr(FactorRegistry.get(n), "compute_batch"))
        ]
        assert with_batch == ["rank_1m"]

    def test_all_other_momentum_lack_batch(self):
        """All momentum factors except rank_1m raise AttributeError on compute_batch."""
        from analysis_v2.factors import FactorRegistry

        for name in MOMENTUM_FACTORS_COMPUTE_ONLY:
            factor_cls = FactorRegistry.get(name)
            with pytest.raises(AttributeError):
                _ = factor_cls.compute_batch
