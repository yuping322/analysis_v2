"""Factor 基类：evaluate / compute / compute_batch 一致"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.context import DataContext
from analysis_v2.factors.technical import MA5Factor


def test_ma5_evaluate_direct():
    fac = MA5Factor()
    close = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], dtype=np.float32)
    ctx = DataContext(
        {"close": close},
        group_labels=np.full(6, "000001.sz", dtype=object),
        mode="single",
    )
    out = fac.evaluate(ctx)
    assert out.shape == (6,)
    assert not np.isnan(out[-1])


def test_ma5_compute_uses_evaluate():
    fac = MA5Factor()
    dates = pd.date_range("2024-01-02", periods=40, freq="B")
    close = np.linspace(10.0, 20.0, len(dates))
    df = pd.DataFrame({"close": close}, index=dates)
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = df

    with patch.object(DataSourceContext, "get_data_source", return_value=mock_ds):
        s = fac.compute("000001.sz", end_date="2024-03-15", count=20)
    assert isinstance(s, pd.Series)
    assert len(s) <= 20
    assert not s.dropna().empty


def test_ma5_single_batch_same_last_value():
    fac = MA5Factor()
    dates = pd.date_range("2024-01-02", periods=30, freq="B")
    rng = np.random.default_rng(0)
    close = 10.0 + np.cumsum(rng.standard_normal(len(dates)))
    df = pd.DataFrame({"close": close}, index=dates)
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = df

    end_date = str(dates[-1].date())
    with patch.object(DataSourceContext, "get_data_source", return_value=mock_ds):
        single = fac.compute("000001.sz", end_date=end_date, count=10)
        batch = fac.compute_batch(["000001.sz"], end_date=end_date, count=30)
    assert "000001.sz" in batch.columns
    bvals = batch["000001.sz"].dropna()
    assert np.isclose(single.iloc[-1], bvals.iloc[-1], rtol=1e-5)
