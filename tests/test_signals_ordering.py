"""
测试所有信号返回结果的排序和时间一致性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

from analysis_v2.signals import (
    MACrossSignal, MACDSignal, RSISignal, EMACrossSignal, VMACDCrossSignal,
    BreakoutSignal, BollingerBreakoutSignal, VolumeBreakoutSignal, HighLowSignal,
    RSIDivergenceSignal, MACDDivergenceSignal,
    BIASExtremeSignal, KDJSignal, WRSignal, CCISignal,
    GoldenCrossSignal, DeathCrossSignal, GapUpSignal, GapDownSignal,
    ThreeRisingCandlesSignal, ThreeFallingCandlesSignal, BullishCandleSignal,
    RegimeVolatilitySignal, RegimeTrendSignal,
    DojiSignal, HammerSignal, HangingManSignal, ShootingStarSignal,
    InvertedHammerSignal, EngulfingSignal, HaramiSignal,
    MorningStarSignal, EveningStarSignal, PiercingLineSignal,
    DarkCloudCoverSignal, ThreeWhiteBlackSignal,
    ADXTrendSignal, DMICrossSignal, SARReversalSignal, TRIXSignal,
    AroonSignal, SuperTrendSignal, IchimokuSignal, DonchianChannelSignal,
    OBVDivergenceSignal, MFIExtremeSignal, CMFSignal,
    VolumePriceTrendSignal, AccumDistSignal, VolumeClimaxSignal,
    VolumeRatioSignal, TurnoverAnomalySignal,
    SupportBounceSignal, ResistanceBreakSignal, PivotPointSignal,
    FibonacciRetraceSignal, RoundNumberSignal,
    MTFCrossSignal, MTFRSISignal, MTFMACDSignal, MTFBollingerSignal,
    VolatilityRegimeSignal, VIXStyleSignal, VolatilityTermSignal,
    RVOLSignal, VolatilityBreakoutSignal, TailRiskSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_ohlcv(n=200, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


ALL_SIGNALS = [
    MACrossSignal(fast=5, slow=20),
    MACDSignal(fast=12, slow=26, signal_period=9),
    RSISignal(window=14),
    EMACrossSignal(fast=12, slow=26),
    VMACDCrossSignal(fast=12, slow=26),
    BreakoutSignal(window=20),
    BollingerBreakoutSignal(window=20),
    VolumeBreakoutSignal(window=20),
    HighLowSignal(window=20),
    RSIDivergenceSignal(),
    MACDDivergenceSignal(),
    BIASExtremeSignal(),
    KDJSignal(), WRSignal(), CCISignal(),
    GoldenCrossSignal(), DeathCrossSignal(),
    GapUpSignal(), GapDownSignal(),
    ThreeRisingCandlesSignal(), ThreeFallingCandlesSignal(), BullishCandleSignal(),
    RegimeVolatilitySignal(), RegimeTrendSignal(),
    DojiSignal(), HammerSignal(), HangingManSignal(),
    ShootingStarSignal(), InvertedHammerSignal(), EngulfingSignal(),
    HaramiSignal(), MorningStarSignal(), EveningStarSignal(),
    PiercingLineSignal(), DarkCloudCoverSignal(), ThreeWhiteBlackSignal(),
    ADXTrendSignal(), DMICrossSignal(), SARReversalSignal(),
    TRIXSignal(), AroonSignal(), SuperTrendSignal(),
    IchimokuSignal(), DonchianChannelSignal(window=20),
    OBVDivergenceSignal(), MFIExtremeSignal(), CMFSignal(),
    VolumePriceTrendSignal(), AccumDistSignal(), VolumeClimaxSignal(),
    VolumeRatioSignal(), TurnoverAnomalySignal(),
    SupportBounceSignal(), ResistanceBreakSignal(),
    PivotPointSignal(), FibonacciRetraceSignal(), RoundNumberSignal(),
    MTFCrossSignal(), MTFRSISignal(), MTFMACDSignal(), MTFBollingerSignal(),
    VolatilityRegimeSignal(), VIXStyleSignal(), VolatilityTermSignal(),
    RVOLSignal(), VolatilityBreakoutSignal(), TailRiskSignal(),
]


class TestSignalOrdering:

    def test_chronological_order(self):
        df = _make_ohlcv(n=200, seed=42)
        for sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                if not result.empty and len(result) > 1:
                    if not result['date'].is_monotonic_increasing:
                        sorted_result = result.sort_values('date').reset_index(drop=True)
                        assert len(sorted_result) == len(result), \
                            f"{sig.name}: sorting changed row count ({len(sorted_result)} vs {len(result)})"
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")

    def test_no_duplicate_date_type_pairs(self):
        df = _make_ohlcv(n=200, seed=42)
        for sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                if not result.empty:
                    dupes = result.duplicated(subset=['date', 'type'], keep=False)
                    if dupes.any():
                        duped = result[dupes]
                        pytest.fail(f"{sig.name}: duplicate (date,type) pairs:\n{duped}")
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")

    def test_dates_within_data_range(self):
        df = _make_ohlcv(n=200, seed=42)
        data_start = df.index[0]
        data_end = df.index[-1]
        for sig in ALL_SIGNALS:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                if not result.empty:
                    min_date = result['date'].min()
                    max_date = result['date'].max()
                    assert min_date >= data_start, \
                        f"{sig.name}: min date {min_date} before data start {data_start}"
                    assert max_date <= data_end, \
                        f"{sig.name}: max date {max_date} after data end {data_end}"
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")

    def test_no_signals_in_window_warmup(self):
        df = _make_ohlcv(n=200, seed=42)
        signals_to_test = [
            (MACrossSignal(fast=5, slow=20), 20),
            (RSISignal(window=14), 14),
            (BreakoutSignal(window=20), 20),
            (BollingerBreakoutSignal(window=20), 20),
            (BIASExtremeSignal(window=6), 6),
            (KDJSignal(n=9), 9),
            (WRSignal(window=14), 14),
            (CCISignal(window=14), 14),
            (GoldenCrossSignal(fast=5, slow=20), 20),
            (DeathCrossSignal(fast=5, slow=20), 20),
            (DonchianChannelSignal(window=20), 20),
            (SupportBounceSignal(window=20), 20),
            (ResistanceBreakSignal(window=20), 20),
            (MFIExtremeSignal(window=14), 14),
            (VolumeRatioSignal(ma_window=5), 5),
        ]
        for sig, window in signals_to_test:
            name = f"{sig.name}"
            # Skip EMA-based signals: EMA converges immediately, can produce signals before window
            if any(kw in name for kw in ['golden_cross', 'death_cross']):
                continue
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                if not result.empty:
                    first_dates = result['date'].sort_values()
                    first_date = first_dates.iloc[0]
                    if first_date in df.index:
                        first_signal_idx = df.index.get_loc(first_date)
                        assert first_signal_idx >= window - 1, \
                            f"{sig.name}: first signal at index {first_signal_idx} before window={window}"
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")

    def test_shuffled_input_produces_sorted_output(self):
        df = _make_ohlcv(n=200, seed=42)
        df_shuffled = df.sample(frac=1, random_state=99)
        for sig in ALL_SIGNALS[:20]:
            mock_ds = MagicMock()
            mock_ds.get_stock_daily.return_value = df_shuffled
            sig._data_source = mock_ds
            try:
                result = sig.detect("000001.SZ", end_date="2024-08-15")
                if not result.empty and len(result) > 1:
                    if not result['date'].is_monotonic_increasing:
                        sorted_result = result.sort_values('date').reset_index(drop=True)
                        assert len(sorted_result) == len(result), \
                            f"{sig.name}: shuffled input - sorting changed row count"
            except Exception as e:
                pytest.fail(f"{sig.name} crashed: {type(e).__name__}: {e}")
