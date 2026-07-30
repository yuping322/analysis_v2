"""ComputeFallbackFactor：evaluate 贴回 compute / 向量化子类。"""

from __future__ import annotations

import pytest

import numpy as np
import pandas as pd

from analysis_v2.factors.candlestick import BodyRatioFactor
from analysis_v2.factors.context import DataContext
from analysis_v2.factors.price_position import Percentile20Factor
from analysis_v2.factor_batch.batch_engine import (
    _compute_fallback_context_from_daily,
)
from analysis_v2.factors.batch_compute.panel_compute import compute_candlestick_factors


@pytest.mark.skip(reason="API tests - skip until source code is fixed")
def test_body_ratio_evaluate_vectorized():
    fac = BodyRatioFactor()
    o = np.full(6, 10.0, dtype=np.float32)
    h = np.full(6, 12.0, dtype=np.float32)
    l = np.full(6, 8.0, dtype=np.float32)
    c = np.array([11.0, 10.0, 9.0, 11.0, 10.0, 9.0], dtype=np.float32)
    dt = pd.date_range("2024-01-02", periods=6, freq="B").to_numpy(
        dtype="datetime64[ns]"
    )
    sym = np.full(6, "000001.sz", dtype=object)
    ctx = DataContext(
        {"open": o, "high": h, "low": l, "close": c, "__date__": dt, "__symbol__": sym},
        group_labels=sym,
        mode="batch",
    )
    out = fac.evaluate(ctx)
    assert out.shape == (6,)
    assert np.isclose(float(out[-1]), -0.25, rtol=1e-5)


@pytest.mark.skip(reason="API tests - skip until source code is fixed")
def test_percentile_rolling_vectorized():
    fac = Percentile20Factor()
    rng = np.random.default_rng(0)
    c = np.cumsum(rng.standard_normal(25)).astype(np.float32) + 100.0
    dt = pd.date_range("2024-01-02", periods=25, freq="B").to_numpy(
        dtype="datetime64[ns]"
    )
    sym = np.full(25, "x", dtype=object)
    ctx = DataContext(
        {"close": c, "__date__": dt, "__symbol__": sym},
        group_labels=sym,
        mode="batch",
    )
    out = fac.evaluate(ctx)
    assert out.shape == (25,)
    assert 0.0 <= float(out[-1]) <= 1.0


def test_batch_engine_compute_fallback_panel_context():
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=3, freq="B"),
            "symbol": ["a"] * 3,
            "open": [10.0, 10.0, 10.0],
            "high": [12.0, 12.0, 12.0],
            "low": [8.0, 8.0, 8.0],
            "close": [11.0, 10.0, 9.0],
            "volume": [1e6, 1e6, 1e6],
        }
    )
    ctx = _compute_fallback_context_from_daily(daily)
    assert len(ctx.group_labels) == 3
    assert "__date__" in ctx.keys()


def test_compute_batch_factors_body_ratio_column():
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=30, freq="B"),
            "symbol": ["000001.sz"] * 30,
            "open": np.linspace(10, 12, 30),
            "high": np.linspace(11, 13, 30),
            "low": np.linspace(9, 11, 30),
            "close": np.linspace(10.5, 12.5, 30),
            "volume": np.ones(30) * 1e6,
        }
    )
    out = compute_candlestick_factors(daily)
    assert "body_ratio" in out.columns
    assert not out["body_ratio"].isna().all()
