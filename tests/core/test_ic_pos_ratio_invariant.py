"""Regression test for Bug 4: IC pos_ratio must be < 1.0 when ic_mean < 0."""
import numpy as np
import pandas as pd
import pytest
from analysis_v2.core.ic_core import ic_summary


def test_pos_ratio_lt_one_when_mean_negative():
    """ic_mean < 0 时，pos_ratio 必然 < 1.0（除非所有 IC 同号且非零）。"""
    ic = pd.Series(
        [-0.1, -0.05, 0.02, -0.08, 0.01, -0.03, -0.06, 0.04, -0.07, -0.02]
    )
    summary = ic_summary(ic)
    assert summary["ic_mean"] < 0, "Test fixture should have negative mean"
    assert summary["ic_positive_ratio"] < 1.0, (
        f"pos_ratio={summary['ic_positive_ratio']:.4f} with ic_mean={summary['ic_mean']:.4f} is wrong"
    )


def test_pos_ratio_zero_when_all_negative():
    """All IC values negative → pos_ratio == 0.0."""
    ic = pd.Series([-0.1, -0.2, -0.05, -0.3])
    summary = ic_summary(ic)
    assert summary["ic_positive_ratio"] == 0.0


def test_pos_ratio_one_when_all_positive():
    """All IC values positive → pos_ratio == 1.0."""
    ic = pd.Series([0.1, 0.2, 0.05, 0.3])
    summary = ic_summary(ic)
    assert summary["ic_positive_ratio"] == 1.0


def test_pos_ratio_with_nan():
    """NaN values are dropped before ratio computation."""
    ic = pd.Series([0.1, np.nan, -0.2, 0.05, np.nan, 0.3])
    summary = ic_summary(ic)
    # 3 positive / 4 valid = 0.75
    assert 0.7 < summary["ic_positive_ratio"] < 0.8


def test_all_nan_returns_zero():
    """All NaN → pos_ratio defaults to 0.0."""
    ic = pd.Series([np.nan, np.nan, np.nan])
    summary = ic_summary(ic)
    assert summary["ic_positive_ratio"] == 0.0
    assert summary["n_dates"] == 0
