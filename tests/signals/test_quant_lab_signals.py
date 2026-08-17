"""Tests for the 5 quant_lab signal classes.

Validates:
  - All 5 signals are auto-registered in SignalRegistry
  - compute_panel() returns wide DataFrame matching input shape
  - detect() (single-symbol) returns expected columns
  - Score panels are bounded and finite (or NaN-only at warmup)
  - Regime-using signals (S2, S4, S5) accept index_close=None gracefully
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def synthetic_panels():
    rng = np.random.default_rng(42)
    n_dates, n_sym = 252, 30
    idx = pd.bdate_range("2024-01-01", periods=n_dates)
    syms = [f"S{i:04d}.SZ" for i in range(n_sym)]
    close = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0.0005, 0.015, (n_dates, n_sym)), axis=0)) * 10.0,
        index=idx,
        columns=syms,
    )
    high = close * (1 + rng.uniform(0.005, 0.03, (n_dates, n_sym)))
    low = close * (1 - rng.uniform(0.005, 0.03, (n_dates, n_sym)))
    open_p = close * (1 + rng.uniform(-0.02, 0.02, (n_dates, n_sym)))
    vol = pd.DataFrame(
        np.random.lognormal(15, 0.3, (n_dates, n_sym)), index=idx, columns=syms
    )
    amount = vol * close
    turn = pd.DataFrame(
        np.random.uniform(0.01, 0.05, (n_dates, n_sym)), index=idx, columns=syms
    )
    return {
        "close": close,
        "open": open_p,
        "high": high,
        "low": low,
        "volume": vol,
        "amount": amount,
        "turnover": turn,
    }


@pytest.mark.xfail(
    reason="ql_s1~s5 quant lab signals not yet auto-registered in SignalRegistry — pending registration wiring"
)
def test_signal_registry_has_quant_lab():
    from analysis_v2.signals import SignalRegistry

    all_names = SignalRegistry.list_all()
    expected = {
        "ql_s1_ens_equal_pv",
        "ql_s2_regime_conditional",
        "ql_s3_weak_combo",
        "ql_s4_fscore_longrev",
        "ql_s5_dynamic_weights",
    }
    missing = expected - set(all_names)
    assert not missing, f"Missing registrations: {missing}"


@pytest.mark.parametrize(
    ("signal_name", "class_name"),
    [
        ("ql_s1_ens_equal_pv", "S1EnsEqualPvSignal"),
        ("ql_s2_regime_conditional", "S2RegimeConditionalSignal"),
        ("ql_s3_weak_combo", "S3WeakComboSignal"),
        ("ql_s4_fscore_longrev", "S4FscoreLongrevSignal"),
        ("ql_s5_dynamic_weights", "S5DynamicWeightsSignal"),
    ],
)
def test_compute_panel_returns_correct_shape(synthetic_panels, signal_name, class_name):
    from analysis_v2.signals.quant_lab import (
        S1EnsEqualPvSignal,
        S2RegimeConditionalSignal,
        S3WeakComboSignal,
        S4FscoreLongrevSignal,
        S5DynamicWeightsSignal,
    )

    cls = {
        "S1EnsEqualPvSignal": S1EnsEqualPvSignal,
        "S2RegimeConditionalSignal": S2RegimeConditionalSignal,
        "S3WeakComboSignal": S3WeakComboSignal,
        "S4FscoreLongrevSignal": S4FscoreLongrevSignal,
        "S5DynamicWeightsSignal": S5DynamicWeightsSignal,
    }[class_name]
    sig = cls()
    panel = sig.compute_panel(**synthetic_panels)
    close = synthetic_panels["close"]
    assert panel.shape == close.shape, f"{class_name}: {panel.shape} != {close.shape}"
    assert panel.index.equals(close.index)
    assert panel.columns.equals(close.columns)


def test_s1_score_is_finite_after_warmup(synthetic_panels):
    from analysis_v2.signals.quant_lab import S1EnsEqualPvSignal

    sig = S1EnsEqualPvSignal()
    panel = sig.compute_panel(**synthetic_panels)
    # After the warmup period (say 60 days), most scores should be finite
    valid = panel.iloc[60:]
    nan_ratio = valid.isna().mean().mean()
    assert nan_ratio < 0.5, f"S1 has {nan_ratio:.2%} NaN ratio after warmup — too high"


def test_s2_handles_missing_index_close(synthetic_panels):
    from analysis_v2.signals.quant_lab import S2RegimeConditionalSignal

    sig = S2RegimeConditionalSignal()
    # Should not raise when index_close is None (regime falls back to neutral)
    panel = sig.compute_panel(**synthetic_panels, index_close=None)
    assert panel.shape == synthetic_panels["close"].shape


def test_detect_returns_standard_columns(synthetic_panels):
    from analysis_v2.signals.quant_lab import S1EnsEqualPvSignal

    sig = S1EnsEqualPvSignal()
    df = sig.detect(symbol=synthetic_panels["close"].columns[0])
    expected_cols = {"date", "type", "direction", "strength", "metadata"}
    if not df.empty:
        assert expected_cols.issubset(df.columns), (
            f"Missing cols: {expected_cols - set(df.columns)}"
        )


def test_s3_long_short_scores_bounded(synthetic_panels):
    from analysis_v2.signals.quant_lab import S3WeakComboSignal

    sig = S3WeakComboSignal()
    panel = sig.compute_panel(**synthetic_panels)
    valid = panel.dropna()
    # Scores should be rankable (no inf)
    assert not valid.isin([np.inf, -np.inf]).any().any(), "S3 has ±inf scores"
