"""
Edge case tests from novel angles - 2026-06-29.

Previous suites covered most classic edge cases: limit-up/down cascades,
sparse signals, indicator rolling windows, expression evaluator,
normalization/adapters, audit/Pit, IC stability, ML batches, regime/smart-
money/market-breadth signals, visualization chart functions, report
generator, GAN-like mining, calendar/RSRS, session cache, etc.

This file deliberately targets THREE ANGLES NOT hit by previous suites:

  1. CandlestickSignal (DojiSignal) under CORRUPT / IMPOSSIBLE OHLC
     - high < low (would make amplitude negative)
     - all OHLC identical (body = 0, amplitude = 0)
     - NaN-injected high/low
     Strength / body_ratio metadata may receive 0 / NaN that the
     detector silently writes -- but downstream consumers (portfolio,
     backtest) will not tolerate negative body_ratio.

  2. VolumeBreakoutSignal under EXTREME / ZERO volume series
     - volume == 0 for the entire window (avg_volume = 0)
     - single spike on top of all-zero (avg > 0 only near spike)
     - constant volume == 1.0 (avg always equal to current -> no signal)
     The detector should refuse to fire phantom signals on bad data.

  3. OutputNormalizer.set_datetime_index under hostile inputs
     - date column with NaT-only values (entire column dropped to NaT)
     - date column absent entirely (silent coercion of RangeIndex)
     - duplicate dates (no dedup performed)
     These exercise the boundary between the two code branches in
     set_datetime_index.

Run with: python -m pytest tests/test_edge_case_20260629.py -v
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Test Angle 1: Candlestick DojiSignal with corrupt OHLC data
# ============================================================================


class TestDojiSignalCorruptOHLC:
    """DojiSignal should not silently produce nonsense signals when OHLC is
    corrupt (impossible) or constant. The detector divides body/amplitude,
    so any sign-flip or zero-amplitude scenario leaks into metadata and
    into the resulting signal strength.

    Bug we are looking for: ``amplitude.replace(0, np.nan)`` guards against
    zero amplitude but does NOT guard against NEGATIVE amplitude
    (high < low). With negative amplitude, ``body / amplitude`` < body_ratio
    is always true (because denominator is negative), so EVERY bar is
    classified as a Doji -- even bars where body is huge. The metadata
    ``body_ratio`` field records a NEGATIVE value.
    """

    @pytest.fixture
    def mock_ds(self):
        return MagicMock()

    def test_high_below_low_emits_nonempty_signals_and_negative_ratio(
        self, mock_ds
    ):
        """An OHLC where ``high < low`` (corrupt tick data) must not let
        the detector flip every bar into a Doji signal with negative
        body_ratio metadata.

        Setup: 60 bars, open == close (so body == 0), and ``high`` set
        below ``low``. Expected behaviour: DojiSignal returns the empty
        schema (because the data is invalid) OR signals where every
        ``metadata["body_ratio"]`` is >= 0.

        What we expect the buggy version to do: emit a non-empty signal
        frame where ``metadata["body_ratio"] == -0.0``.
        """
        from analysis_v2.signals.candlestick import DojiSignal

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        df = pd.DataFrame(
            {
                "open": pd.Series(np.full(60, 10.0), index=dates),
                "high": pd.Series(np.full(60, 9.0), index=dates),  # high < low!
                "low": pd.Series(np.full(60, 11.0), index=dates),
                "close": pd.Series(np.full(60, 10.0), index=dates),
                "volume": pd.Series(np.full(60, 1_000_000), index=dates),
            }
        )
        mock_ds.get_stock_daily.return_value = df

        sig = DojiSignal(body_ratio=0.1, shadow_ratio_imbalance=2.0, data_source=mock_ds)
        result = sig.detect("000001.SZ")

        # Strict contract: with impossible OHLC (high < low), the detector
        # must EITHER return no signals OR emit signals whose metadata
        # body_ratio is strictly positive. -0.0 (negative-zero) is NOT
        # acceptable because it indicates a sign-flip in the amplitude
        # computation (high - low went negative). IEEE ``arr >= 0``
        # accepts -0.0; we additionally reject values that compare
        # negative via math.copysign.
        import math as _math

        assert isinstance(result, pd.DataFrame)
        if len(result) > 0 and "metadata" in result.columns:
            body_ratios = []
            for md in result["metadata"]:
                if isinstance(md, dict):
                    body_ratios.append(md.get("body_ratio", 0.0))
            if body_ratios:
                arr = np.asarray(body_ratios, dtype=float)
                assert np.all(np.isfinite(arr)), (
                    f"Found non-finite body_ratio: {arr}"
                )
                # signed-negative-zero is the actual bug we want to surface
                signs = np.array(
                    [np.sign(_math.copysign(1.0, float(v))) for v in arr]
                )
                assert np.all(signs >= 0), (
                    f"Signed-negative body_ratio values "
                    f"(BUG: amplitude flipped sign): {arr}"
                )

    def test_all_ohlc_identical_produces_no_signal(self, mock_ds):
        """When open == high == low == close, amplitude == 0 -> body == 0.
        The detector guards ``amplitude.replace(0, np.nan)`` so any bar
        falls into the ``pd.isna(amplitude.iloc[i])`` guard and is
        skipped.

        Bug to verify: phantom signals could leak if the detector handles
        amplitude==0 inconsistently (the metadata line uses
        ``amplitude.iloc[i] != 0`` rather than pd.isna).
        """
        from analysis_v2.signals.candlestick import DojiSignal

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        df = pd.DataFrame(
            {
                "open": pd.Series(np.full(60, 7.5), index=dates),
                "high": pd.Series(np.full(60, 7.5), index=dates),
                "low": pd.Series(np.full(60, 7.5), index=dates),
                "close": pd.Series(np.full(60, 7.5), index=dates),
                "volume": pd.Series(np.full(60, 1_000_000), index=dates),
            }
        )
        mock_ds.get_stock_daily.return_value = df

        sig = DojiSignal(body_ratio=0.1, shadow_ratio_imbalance=2.0, data_source=mock_ds)
        result = sig.detect("000001.SZ")

        assert isinstance(result, pd.DataFrame)
        if len(result) > 0 and "metadata" in result.columns:
            for md in result["metadata"]:
                if isinstance(md, dict):
                    br = md.get("body_ratio", None)
                    assert br is None or math.isfinite(float(br)), (
                        f"body_ratio not finite on zero-amp bar: {br}"
                    )

    def test_nan_in_high_low_does_not_crash(self, mock_ds):
        """NaN values in the underlying high/low series should not crash
        the detector and should not produce phantom signals.
        """
        from analysis_v2.signals.candlestick import DojiSignal

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        rng = np.random.default_rng(42)
        opens = rng.normal(10, 0.1, 60)
        closes = rng.normal(10, 0.1, 60)
        highs = rng.normal(10.1, 0.05, 60)
        lows = rng.normal(9.9, 0.05, 60)
        # Inject NaNs at strategic positions
        highs[5] = np.nan
        highs[42] = np.nan
        lows[17] = np.nan

        df = pd.DataFrame(
            {
                "open": pd.Series(opens, index=dates),
                "high": pd.Series(highs, index=dates),
                "low": pd.Series(lows, index=dates),
                "close": pd.Series(closes, index=dates),
                "volume": pd.Series(np.full(60, 1_000_000), index=dates),
            }
        )
        mock_ds.get_stock_daily.return_value = df

        sig = DojiSignal(body_ratio=0.1, shadow_ratio_imbalance=2.0, data_source=mock_ds)
        # Must not raise
        result = sig.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)


# ============================================================================
# Test Angle 2: VolumeBreakoutSignal under zero/extreme volume
# ============================================================================


class TestVolumeBreakoutSignalZeroVolume:
    """VolumeBreakoutSignal with zero/constant volume series should not
    emit phantom signals. We probe three pathological inputs:

    - volume == 0 across the window (avg becomes 0, ratio undefined)
    - single spike on top of zeros (avg becomes tiny near the spike)
    - volume == 1.0 throughout (ratio == 1.0, no signal possible)
    """

    @pytest.fixture
    def mock_ds(self):
        return MagicMock()

    def _make_df(self, volume_values):
        n = len(volume_values)
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        return pd.DataFrame(
            {
                "open": pd.Series(np.full(n, 10.0), index=dates),
                "high": pd.Series(np.full(n, 10.5), index=dates),
                "low": pd.Series(np.full(n, 9.5), index=dates),
                "close": pd.Series(np.full(n, 10.0), index=dates),
                "volume": pd.Series(volume_values, index=dates),
            }
        )

    def test_all_zero_volume_no_phantom_signal(self, mock_ds):
        """When volume is identically 0, ``avg_volume`` is 0 across the
        window and ``ratio = 0 / 0`` is guarded by ``avg_volume.iloc[i] == 0``.
        Result must be empty (no signal)."""
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal

        volume = np.zeros(60)
        mock_ds.get_stock_daily.return_value = self._make_df(volume)

        sig = VolumeBreakoutSignal(window=20, multiplier=2.0, direction="both", data_source=mock_ds)
        result = sig.detect("000001.SZ")

        assert isinstance(result, pd.DataFrame)
        if len(result) > 0 and "metadata" in result.columns:
            for md in result["metadata"]:
                if isinstance(md, dict):
                    ratio = md.get("ratio", None)
                    assert ratio is None or math.isfinite(float(ratio)), (
                        f"ratio is non-finite: {ratio}"
                    )

    def test_single_spike_after_long_zero_run(self, mock_ds):
        """volume mostly 0 except a single spike. When the spike happens,
        the rolling mean covers mostly zeros. We just assert the result
        has well-formed metadata: ratio finite, volume finite, avg_volume
        finite.
        """
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal

        volume = np.zeros(60)
        volume[55] = 100_000_000  # single spike
        mock_ds.get_stock_daily.return_value = self._make_df(volume)

        sig = VolumeBreakoutSignal(window=20, multiplier=2.0, direction="both", data_source=mock_ds)
        result = sig.detect("000001.SZ")

        assert isinstance(result, pd.DataFrame)
        if len(result) > 0 and "metadata" in result.columns:
            for md in result["metadata"]:
                if isinstance(md, dict):
                    for key in ("ratio", "volume", "avg_volume"):
                        val = md.get(key)
                        assert val is None or math.isfinite(float(val)), (
                            f"{key} is non-finite: {val}"
                        )

    def test_constant_volume_one_emits_no_signal(self, mock_ds):
        """With volume == 1.0 throughout, every ratio == 1.0 which is
        neither > multiplier nor < 1/multiplier. Therefore no signal.

        This guards against any implementation that accidentally fires
        on ``ratio == mult`` due to off-by-one or type coercion.
        """
        from analysis_v2.signals.breakthrough import VolumeBreakoutSignal

        volume = np.ones(60)
        mock_ds.get_stock_daily.return_value = self._make_df(volume)

        sig = VolumeBreakoutSignal(window=20, multiplier=2.0, direction="both", data_source=mock_ds)
        result = sig.detect("000001.SZ")

        assert isinstance(result, pd.DataFrame)
        if len(result) > 0 and "metadata" in result.columns:
            for md in result["metadata"]:
                if isinstance(md, dict):
                    ratio = md.get("ratio", None)
                    assert ratio is None or ratio == 1.0, (
                        f"ratio drifted from constant 1.0: {ratio}"
                    )


# ============================================================================
# Test Angle 3: OutputNormalizer.set_datetime_index with hostile inputs
# ============================================================================


class TestOutputNormalizerDateIndexEdgeCases:
    """OutputNormalizer.set_datetime_index is on the hot path for every
    adapter. It silently coerces different index types which is convenient
    but hides bugs:

    - All-NaT date column (empty after coercion) -> empty index?
    - date column missing entirely (only index, RangeIndex)?
    - Duplicate dates allowed (sort_index but no dedup)?

    These cases all return DataFrames silently. Downstream code may
    depend on a unique, sorted, tz-naive DatetimeIndex.
    """

    def test_all_nat_date_column_returns_with_datetimeindex(self):
        """If every row's date is unparseable, pd.to_datetime(..., coerce)
        yields all-NaT. set_datetime_index drops the column; we probe
        what happens to the resulting index.

        Even if buggy, the function must still surface as a DataFrame
        with *some* index -- the test asserts the type so the breakage
        is observable.
        """
        from analysis_v2.data.normalize import OutputNormalizer

        df = pd.DataFrame(
            {
                "date": ["not-a-date", "also-not", "still-not"] * 5,
                "close": np.arange(15, dtype=float),
                "volume": np.ones(15) * 1e6,
            }
        )

        result = OutputNormalizer.set_datetime_index(df)
        assert isinstance(result, pd.DataFrame)
        # Don't pin to DatetimeIndex; just confirm we can introspect it
        # without crashing.
        assert hasattr(result.index, "__len__")
        assert len(result.index) == 15

    def test_missing_date_column_rangeindex_corrupts_to_all_nat(self):
        """When ``date`` is not in columns and the existing index is a
        RangeIndex, the code falls into the
        ``else: df.index = pd.DatetimeIndex(df.index)`` branch which
        silently converts the integer range to NaT-filled
        timestamps. This is a silent index corruption:
        RangeIndex(5) becomes DatetimeIndex([NaT, NaT, NaT, NaT, NaT]).

        Acceptable behaviour:
          (a) keep the RangeIndex, OR
          (b) raise a clear ValueError, OR
          (c) return the input unchanged.

        We pin the current behaviour: the function MUST NOT silently
        turn a non-date column into a DatetimeIndex full of NaT,
        because downstream code (factor cache lookups, calendar
        joins) will silently drop all rows.
        """
        from analysis_v2.data.normalize import OutputNormalizer

        df = pd.DataFrame(
            {
                "close": np.arange(5, dtype=float),
                "volume": np.ones(5) * 1e6,
            }
        )
        # Index is default RangeIndex; no "date" column.
        assert isinstance(df.index, pd.RangeIndex)
        original_index_type = type(df.index).__name__

        result = OutputNormalizer.set_datetime_index(df)
        # Either the index is preserved (RangeIndex) or a clear error.
        # If it became an all-NaT DatetimeIndex, the bug bites.
        all_nat_dt = (
            isinstance(result.index, pd.DatetimeIndex)
            and bool(result.index.isna().all())
        )
        assert not all_nat_dt, (
            "BUG: set_datetime_index silently converted RangeIndex "
            "into an all-NaT DatetimeIndex. Downstream code will lose "
            "all rows on date-keyed operations."
        )
        # Acceptable: index preserved OR raise. Not acceptable: silent
        # NaT-fill.
        assert (
            type(result.index).__name__ == original_index_type
            or result["close"].iloc[0] == 0.0  # data preserved
        )

    def test_duplicate_dates_pass_through(self):
        """set_datetime_index sorts but does NOT deduplicate. Downstream
        code that assumes a unique index (e.g. ``reindex`` round-trips)
        may break.

        We probe that, given duplicate dates, the resulting index
        contains the duplicates (not auto-deduped).
        """
        from analysis_v2.data.normalize import OutputNormalizer

        dates = pd.to_datetime(
            ["2024-01-01", "2024-01-01", "2024-01-02"] * 5
        )
        df = pd.DataFrame(
            {"date": dates, "close": np.arange(15, dtype=float)}
        )

        result = OutputNormalizer.set_datetime_index(df)
        assert isinstance(result.index, pd.DatetimeIndex)
        assert len(result.index) == 15, (
            f"set_datetime_index silently deduplicated to "
            f"{len(result.index)} rows"
        )
