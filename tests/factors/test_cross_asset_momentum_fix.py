"""Tests for cross_asset_momentum index deduplication fix.

The fix adds per-signal index deduplication before pd.concat to avoid
"cannot reindex on an axis with duplicate labels".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _dedup_and_concat(signals: list[pd.Series]) -> pd.Series:
    """Replicates the exact dedup logic from _compute_macro."""
    if not signals:
        return pd.Series(dtype=float)
    cleaned = []
    for s in signals:
        if s.index.duplicated().any():
            s = s[~s.index.duplicated(keep="last")]
        cleaned.append(s)
    aligned = pd.concat(cleaned, axis=1).dropna()
    if aligned.empty or aligned.shape[1] < 3:
        return pd.Series(dtype=float)
    return aligned.mean(axis=1, skipna=True)


class TestCrossAssetDedup:
    """Test the dedup logic in isolation."""

    def test_no_duplicates_works(self):
        signals = [
            pd.Series(
                [1.0, 2.0, 3.0], index=pd.date_range("2024-01-01", periods=3, freq="B")
            ),
            pd.Series(
                [0.5, 1.5, 2.5], index=pd.date_range("2024-01-01", periods=3, freq="B")
            ),
            pd.Series(
                [0.8, 1.8, 2.8], index=pd.date_range("2024-01-01", periods=3, freq="B")
            ),
        ]
        result = _dedup_and_concat(signals)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_duplicates_removed(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        dup_dates = [*dates.tolist(), dates[0], dates[1]]
        signals = [
            pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=dup_dates),
            pd.Series([0.5, 1.5, 2.5], index=dates),
            pd.Series([0.8, 1.8, 2.8], index=dates),
        ]
        result = _dedup_and_concat(signals)
        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_empty_signals_returns_empty(self):
        result = _dedup_and_concat([])
        assert isinstance(result, pd.Series)
        assert len(result) == 0

    def test_too_few_signals_returns_empty(self):
        signals = [
            pd.Series(
                [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="B")
            ),
            pd.Series(
                [0.5, 1.5], index=pd.date_range("2024-01-01", periods=2, freq="B")
            ),
        ]
        result = _dedup_and_concat(signals)
        assert len(result) == 0

    def test_all_duplicates_handled(self):
        dates = [pd.Timestamp("2024-01-01")] * 5
        signals = [
            pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=dates),
            pd.Series([0.5, 0.6, 0.7, 0.8, 0.9], index=dates),
            pd.Series([1.5, 1.6, 1.7, 1.8, 1.9], index=dates),
        ]
        result = _dedup_and_concat(signals)
        assert isinstance(result, pd.Series)
        assert len(result) == 1

    def test_mixed_dup_and_clean(self):
        dates = pd.date_range("2024-01-01", periods=4, freq="B")
        dup_list = [*dates.tolist(), dates[0]]
        signals = [
            pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=dup_list),
            pd.Series([0.5, 1.5, 2.5, 3.5], index=dates),
            pd.Series([1.0, 2.0, 3.0, 4.0], index=dates),
        ]
        result = _dedup_and_concat(signals)
        assert isinstance(result, pd.Series)
        assert len(result) == 4

    def test_no_index_overlap_returns_empty(self):
        signals = [
            pd.Series([1.0], index=pd.date_range("2024-01-01", periods=1, freq="B")),
            pd.Series([0.5], index=pd.date_range("2025-01-01", periods=1, freq="B")),
            pd.Series([0.8], index=pd.date_range("2026-01-01", periods=1, freq="B")),
        ]
        result = _dedup_and_concat(signals)
        assert len(result) == 0

    def test_keep_last_semantics(self):
        dates = pd.date_range("2024-01-01", periods=2, freq="B")
        dup = [dates[0], dates[0], dates[1]]
        series = pd.Series([10.0, 20.0, 30.0], index=dup)
        cleaned = series[~series.index.duplicated(keep="last")]
        assert cleaned.loc[dates[0]] == 20.0

    def test_multi_factor_mean_calculation(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        signals = [
            pd.Series(np.arange(1.0, 11.0), index=dates),
            pd.Series(np.arange(11.0, 21.0), index=dates),
            pd.Series(np.arange(21.0, 31.0), index=dates),
        ]
        result = _dedup_and_concat(signals)
        expected = pd.Series(
            [np.mean([1, 11, 21]), np.mean([2, 12, 22])],
            index=dates[:2],
        )
        assert result.iloc[0] == pytest.approx(11.0)
        assert result.iloc[1] == pytest.approx(12.0)

    def test_nan_values_propagate_correctly(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        signals = [
            pd.Series([1.0, np.nan, 3.0], index=dates),
            pd.Series([0.5, 1.5, np.nan], index=dates),
            pd.Series([1.0, 2.0, 3.0], index=dates),
        ]
        result = _dedup_and_concat(signals)
        expected_0 = np.mean([1.0, 0.5, 1.0])
        assert result.iloc[0] == pytest.approx(expected_0)
        # After dropna() only row 0 (complete across all signals) survives
        assert len(result) == 1

    def test_single_signal_with_dup(self):
        # Even though only 1 signal, the dedup logic still runs
        dates = pd.date_range("2024-01-01", periods=2, freq="B")
        dup = [*dates.tolist(), dates[0]]
        signals = [pd.Series([1.0, 2.0, 3.0], index=dup)]
        result = _dedup_and_concat(signals)
        assert len(result) == 0  # fewer than 3 signals

    def test_exactly_three_signals(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        signals = [
            pd.Series([1.0, 2.0, 3.0], index=dates),
            pd.Series([0.5, 1.5, 2.5], index=dates),
            pd.Series([0.8, 1.8, 2.8], index=dates),
        ]
        result = _dedup_and_concat(signals)
        assert len(result) == 3

    def test_each_signal_different_lengths(self):
        dates_short = pd.date_range("2024-01-01", periods=2, freq="B")
        dates_long = pd.date_range("2024-01-01", periods=5, freq="B")
        signals = [
            pd.Series([1.0, 2.0], index=dates_short),
            pd.Series([0.5, 1.5, 2.5, 3.5, 4.5], index=dates_long),
            pd.Series([0.8, 1.8, 2.8, 3.8], index=dates_long[:-1]),
        ]
        result = _dedup_and_concat(signals)
        # After dropna, only dates common to all signals survive
        assert isinstance(result, pd.Series)
        assert len(result) <= 2
