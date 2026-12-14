"""Tests for CashAllocator + apply_cash_to_weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.risk.cash_allocator import (
    ContinuousCashAllocator,
    ThresholdCashAllocator,
    apply_cash_to_weights,
)


def _panel(n_dates: int = 5, n_symbols: int = 10) -> tuple[pd.DataFrame, pd.Series]:
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    cols = [f"S{i}" for i in range(n_symbols)]
    weights = pd.DataFrame(1.0 / n_symbols, index=dates, columns=cols)
    # Synthetic regime signal: bear on first 2 dates, bull on last 3.
    regime = pd.Series([0.1, 0.2, 0.6, 0.8, 1.0], index=dates, name="regime")
    return weights, regime


# ─── ContinuousCashAllocator ──────────────────────────────────────────


def test_continuous_linear_default():
    a = ContinuousCashAllocator()
    assert a.exposure(0.0) == 0.0
    assert a.exposure(0.5) == 0.5
    assert a.exposure(1.0) == 1.0


def test_continuous_with_cash_floor():
    a = ContinuousCashAllocator(min_cash_ratio=0.3)
    assert a.exposure(0.0) == 0.0  # bear regime -> 0% exposure (100% cash)
    assert a.exposure(0.2) == 0.2
    assert a.exposure(0.5) == 0.5  # unchanged below cap (1 - 0.3 = 0.7)
    assert a.exposure(1.0) == pytest.approx(0.7)  # capped by min_cash_ratio=0.3


# ─── ThresholdCashAllocator ───────────────────────────────────────────


def test_threshold_bear_full_cash():
    a = ThresholdCashAllocator(
        low_threshold=0.3,
        high_threshold=0.7,
        cash_ratio_low=1.0,
        cash_ratio_mid=0.5,
        cash_ratio_high=0.0,
    )
    assert a.exposure(0.2) == 0.0  # 1.0 - 1.0 cash = 0 exposure
    assert a.exposure(0.5) == 0.5  # mid → 1.0 - 0.5 = 0.5
    assert a.exposure(0.8) == 1.0  # high → 1.0 - 0.0 = 1.0


def test_threshold_edges_inclusive():
    a = ThresholdCashAllocator(
        low_threshold=0.3, high_threshold=0.7, cash_ratio_low=0.8
    )
    # Both inclusive: r <= low → bear; r >= high → bull.
    assert a.exposure(0.3) == 1.0 - 0.8
    assert a.exposure(0.7) == 1.0


# ─── apply_cash_to_weights ───────────────────────────────────────────


def test_apply_cash_full_bull_unchanged():
    weights, regime = _panel()
    regime = pd.Series(1.0, index=weights.index)
    out = apply_cash_to_weights(weights, ContinuousCashAllocator(), regime)
    pd.testing.assert_frame_equal(out, weights)


def test_apply_cash_bear_reduces_row_sum():
    weights, _ = _panel()
    bear = pd.Series(0.1, index=weights.index)  # exposure=0.1
    out = apply_cash_to_weights(weights, ContinuousCashAllocator(), bear)
    row_sum_per_date = out.sum(axis=1)
    assert (row_sum_per_date < 1.0).all()
    # pytest.approx isn't element-wise on pd.Series; use np.allclose.
    assert np.allclose(row_sum_per_date.values, 0.1, atol=1e-9)


def test_apply_cash_preserves_relative_weights():
    """Within a row, bear exposure scales every symbol by the same factor."""
    weights, _ = _panel()
    bear = pd.Series(0.5, index=weights.index)
    out = apply_cash_to_weights(weights, ContinuousCashAllocator(), bear)
    # Each cell should be 0.5 * (1/10) = 0.05.
    expected = pd.DataFrame(
        np.full_like(weights.values, 0.05),
        index=weights.index,
        columns=weights.columns,
    )
    pd.testing.assert_frame_equal(out, expected)


def test_apply_cash_handles_misaligned_index():
    weights, _ = _panel()
    # Only some dates provided.
    partial_regime = pd.Series([0.8, 1.0], index=weights.index[:2])
    out = apply_cash_to_weights(weights, ContinuousCashAllocator(), partial_regime)
    # Missing dates get neutral (0.5).
    assert float(out.loc[weights.index[2]].sum()) == pytest.approx(0.5, abs=1e-9)


def test_apply_cash_no_overlap_raises():
    weights, _ = _panel()
    wrong = pd.Series([0.5], index=pd.bdate_range("2030-01-01", periods=1))
    with pytest.raises(ValueError, match="no overlapping dates"):
        apply_cash_to_weights(weights, ContinuousCashAllocator(), wrong)


def test_apply_cash_rejects_non_dataframe():
    _weights, regime = _panel()
    with pytest.raises(TypeError):
        apply_cash_to_weights(np.zeros((5, 10)), ContinuousCashAllocator(), regime)


def test_apply_cash_with_threshold_allocator():
    """End-to-end: bull date keeps row sum = 1, bear date drops to 0."""
    weights, _ = _panel()
    regime = pd.Series(
        [0.1, 0.1, 0.5, 0.9, 0.9],
        index=weights.index,
    )
    alloc = ThresholdCashAllocator(
        low_threshold=0.3,
        high_threshold=0.7,
        cash_ratio_low=1.0,
        cash_ratio_mid=0.5,
        cash_ratio_high=0.0,
    )
    out = apply_cash_to_weights(weights, alloc, regime)
    assert float(out.iloc[0].sum()) == pytest.approx(0.0, abs=1e-9)
    assert float(out.iloc[1].sum()) == pytest.approx(0.0, abs=1e-9)
    assert float(out.iloc[2].sum()) == pytest.approx(0.5, abs=1e-9)
    assert float(out.iloc[3].sum()) == pytest.approx(1.0, abs=1e-9)
    assert float(out.iloc[4].sum()) == pytest.approx(1.0, abs=1e-9)
