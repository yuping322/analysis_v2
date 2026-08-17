"""Tests for factors/expression/cross_sectional_ops.py."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.expression.cross_sectional_ops import (
    _ensure_panel,
    cs_mean,
    cs_quantile,
    cs_rank,
    cs_std,
    cs_sum,
    cs_zscore,
)


@pytest.fixture
def panel():
    np.random.seed(42)
    dates = pd.date_range("2026-01-01", periods=5)
    symbols = ["A", "B", "C", "D"]
    return pd.DataFrame(
        np.array(
            [
                [10, 20, 30, 40],
                [15, 25, 35, 45],
                [5, 15, 25, 35],
                [100, 200, 300, 400],
                [1, 2, 3, 4],
            ]
        ),
        index=dates,
        columns=symbols,
    )


# ── cs_rank ─────────────────────────────────────────────────────


def test_cs_rank_basic(panel):
    ranked = cs_rank(panel)
    assert ranked.shape == panel.shape
    assert ranked.min().min() >= 0.0
    assert ranked.max().max() <= 1.0
    assert ranked.loc[panel.index[0], "A"] == pytest.approx(0.25)


def test_cs_rank_series():
    series = pd.Series([10, 20, 30, 40], name="x")
    result = cs_rank(series)
    assert isinstance(result, pd.DataFrame)
    assert result.shape == (4, 1)


# ── cs_zscore ───────────────────────────────────────────────────


def test_cs_zscore_basic(panel):
    z = cs_zscore(panel)
    assert z.shape == panel.shape
    row_means = z.mean(axis=1)
    assert np.allclose(row_means.values, 0, atol=1e-12)


def test_cs_zscore_constant_row():
    dates = pd.date_range("2026-01-01", periods=2)
    df = pd.DataFrame({"A": [5, 5], "B": [5, 5], "C": [5, 5]}, index=dates)
    z = cs_zscore(df)
    assert z.isna().all().all()


# ── cs_sum ──────────────────────────────────────────────────────


def test_cs_sum_basic(panel):
    s = cs_sum(panel)
    assert s.shape == panel.shape
    row_sums = panel.sum(axis=1)
    # cs_sum returns value + row_sum for each cell
    expected = panel.add(row_sums, axis=0)
    for col in panel.columns:
        assert np.allclose(s[col], expected[col])


# ── cs_mean ─────────────────────────────────────────────────────


def test_cs_mean_basic(panel):
    m = cs_mean(panel)
    assert m.shape == panel.shape
    row_means = panel.mean(axis=1)
    # cs_mean returns value + row_mean for each cell
    expected = panel.add(row_means, axis=0)
    for col in panel.columns:
        assert np.allclose(m[col], expected[col])


# ── cs_std ──────────────────────────────────────────────────────


def test_cs_std_basic(panel):
    s = cs_std(panel)
    assert s.shape == panel.shape
    row_stds = panel.std(axis=1)
    # cs_std returns value + row_std for each cell
    expected = panel.add(row_stds, axis=0)
    for col in panel.columns:
        assert np.allclose(s[col], expected[col])


def test_cs_std_constant():
    df = pd.DataFrame(
        {"A": [1, 2], "B": [1, 2], "C": [1, 2]},
        index=pd.date_range("2026-01-01", periods=2),
    )
    s = cs_std(df)
    assert s.isna().all().all()


# ── cs_quantile ─────────────────────────────────────────────────


def test_cs_quantile_basic(panel):
    q = cs_quantile(panel, n_quantiles=4)
    assert q.shape == panel.shape
    assert q.min().min() >= 0
    assert q.max().max() <= 3
    assert q.loc[panel.index[0], "A"] == 0.0
    assert q.loc[panel.index[0], "D"] == 3.0


def test_cs_quantile_few_columns():
    df = pd.DataFrame(
        {"A": [1, 2], "B": [10, 20]}, index=pd.date_range("2026-01-01", periods=2)
    )
    q = cs_quantile(df, n_quantiles=5)
    assert q.shape == df.shape
    # duplicates="drop" reduces 5→2 quantiles; returns 0 and 4 (last bucket)
    assert q.loc[df.index[0], "A"] == 0.0
    assert q.loc[df.index[0], "B"] == 4.0
    assert not q.isna().all().all()


# ── _ensure_panel ────────────────────────────────────────────────


def test_ensure_panel_series():
    s = pd.Series([1, 2, 3], name="x")
    df = _ensure_panel(s)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["x"]


def test_ensure_panel_dataframe():
    df_in = pd.DataFrame({"A": [1]})
    df_out = _ensure_panel(df_in)
    assert df_out is df_in
