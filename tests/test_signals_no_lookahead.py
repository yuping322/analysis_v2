"""
测试信号无前瞻偏差。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
from pandas.testing import assert_frame_equal

from analysis_v2.signals import (
    MACrossSignal, RSISignal, BreakoutSignal,
    BollingerBreakoutSignal, VolumeBreakoutSignal,
    GoldenCrossSignal, KDJSignal, WRSignal, CCISignal,
    DojiSignal, ThreeWhiteBlackSignal, EngulfingSignal,
    ADXTrendSignal, DMICrossSignal, SuperTrendSignal,
    BIASExtremeSignal, MFIExtremeSignal, CMFSignal,
    SupportBounceSignal, ResistanceBreakSignal,
    VolatilityBreakoutSignal, RVOLSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_data_up_to(n, seed=42):
    """Generate n rows of OHLCV data.
    Uses independent RandomState for each column so that the first n rows
    are identical regardless of the total n requested."""
    base_rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    # Use independent seeds for each operation to avoid sequence-position coupling
    returns = np.random.RandomState(seed + 1).randn(n) * 0.02
    close = 100 * np.exp(np.cumsum(returns))
    high = close * (1 + np.random.RandomState(seed + 2).rand(n) * 0.03)
    low = close * (1 - np.random.RandomState(seed + 3).rand(n) * 0.03)
    open_p = close * (1 + np.random.RandomState(seed + 4).randn(n) * 0.01)
    volume = np.random.RandomState(seed + 5).randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


ALL_SIGNALS = [
    ("MACross(5,20)", MACrossSignal(fast=5, slow=20)),
    ("RSI(14)", RSISignal(window=14)),
    ("Breakout(20)", BreakoutSignal(window=20)),
    ("Bollinger(20)", BollingerBreakoutSignal(window=20)),
    ("VolBreakout(20)", VolumeBreakoutSignal(window=20)),
    ("GoldenCross(5,20)", GoldenCrossSignal(fast=5, slow=20)),
    ("KDJ(9,3,3)", KDJSignal(n=9)),
    ("WR(14)", WRSignal(window=14)),
    ("CCI(14)", CCISignal(window=14)),
    ("Doji", DojiSignal()),
    ("ADX(14)", ADXTrendSignal(window=14)),
    ("DMI(14)", DMICrossSignal(window=14)),
    ("SuperTrend", SuperTrendSignal(atr_window=10)),
    ("BIAS(6)", BIASExtremeSignal(window=6)),
    ("MFI(14)", MFIExtremeSignal(window=14)),
    ("CMF(20)", CMFSignal(window=20)),
    ("SupportBounce(20)", SupportBounceSignal(window=20)),
    ("ResistanceBreak(20)", ResistanceBreakSignal(window=20)),
    ("VolBreakoutSig", VolatilityBreakoutSignal(bb_window=20)),
    ("RVOL(20)", RVOLSignal(window=20)),
]


class TestNoLookAheadBias:

    def test_incremental_data_no_lookahead(self):
        df100 = _make_data_up_to(100, seed=42)
        df200 = _make_data_up_to(200, seed=42)
        last_date_100 = df100.index[-1]
        for name, sig in ALL_SIGNALS:
            mock100 = MagicMock()
            mock100.get_stock_daily.return_value = df100
            sig._data_source = mock100
            r100 = sig.detect("000001.SZ", end_date="2024-05-15")
            mock200 = MagicMock()
            mock200.get_stock_daily.return_value = df200
            sig._data_source = mock200
            r200 = sig.detect("000001.SZ", end_date="2024-09-15")
            if not r200.empty and not r100.empty:
                r200_early = r200[r200['date'] <= last_date_100].copy()
                if not r200_early.empty:
                    try:
                        r100_reset = r100.reset_index(drop=True)
                        r200_early_reset = r200_early.reset_index(drop=True)
                        assert_frame_equal(r100_reset, r200_early_reset, check_dtype=False)
                    except AssertionError as e:
                        pytest.fail(f"{name}: look-ahead bias detected!\n{e}")

    def test_cumulative_signals_not_invalidated(self):
        for name, sig in ALL_SIGNALS[:10]:
            prev_dates = set()
            for n in [50, 100, 150, 200]:
                df = _make_data_up_to(n, seed=42)
                mock_ds = MagicMock()
                mock_ds.get_stock_daily.return_value = df
                sig._data_source = mock_ds
                end = str(df.index[-1].date())
                result = sig.detect("000001.SZ", end_date=end)
                if not result.empty:
                    current_dates = set(result['date'].astype(str))
                    if prev_dates:
                        missing = prev_dates - current_dates
                        if len(missing) > 2:
                            pytest.fail(
                                f"{name}: {len(missing)} signals disappeared "
                                f"when adding data (n={n}). Missing: {list(missing)[:3]}"
                            )
                    prev_dates = current_dates

    def test_same_seed_same_data_first_n_rows_match(self):
        df100 = _make_data_up_to(100, seed=42)
        df200 = _make_data_up_to(200, seed=42)
        pd.testing.assert_frame_equal(
            df100, df200.iloc[:100], check_dtype=False
        ), "Data generation has inconsistent seed: first 100 rows don't match!"

    def test_empty_result_no_crash(self):
        for name, sig in ALL_SIGNALS[:5]:
            for n in [10, 20, 30, 40]:
                df = _make_data_up_to(n, seed=42)
                mock_ds = MagicMock()
                mock_ds.get_stock_daily.return_value = df
                sig._data_source = mock_ds
                try:
                    result = sig.detect("000001.SZ", end_date="2024-03-15")
                    assert isinstance(result, pd.DataFrame)
                except Exception as e:
                    pytest.fail(f"{name} crashed with n={n}: {type(e).__name__}: {e}")
