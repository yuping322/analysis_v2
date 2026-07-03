"""Test P1-2: Streaming backfill produces correct results."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch.backfill import _ffill_bfill_file_group


def _make_date_dir(tmpdir, date, file_name, df):
    """Helper: create date directory with parquet."""
    date_dir = os.path.join(tmpdir, date[:4], date)
    os.makedirs(date_dir, exist_ok=True)
    path = os.path.join(date_dir, file_name)
    df.to_parquet(path, index=False)
    return path


def _make_df(date: str, data: dict) -> pd.DataFrame:
    """Add date column to the data dict."""
    symbols = data["symbol"]
    n = len(symbols)
    data["date"] = [date] * n
    return pd.DataFrame(data)

def test_backfill_ffill_forward():
    """Forward-fill propagates values across dates per symbol."""
    with tempfile.TemporaryDirectory() as tmpdir:
        file_name = "factors_test.parquet"

        # Symbol A: value on d1, NaN on d2, NaN on d3 → ffill should fill d2,d3
        # Symbol B: NaN on d1,d2, value on d3 → ffill cannot fill prior NaN
        _make_date_dir(tmpdir, "2026-01-03", file_name, _make_df("2026-01-03", {
            "symbol": ["A", "B"],
            "factor1": [100.0, np.nan],
        }))
        _make_date_dir(tmpdir, "2026-01-04", file_name, _make_df("2026-01-04", {
            "symbol": ["A", "B"],
            "factor1": [np.nan, np.nan],
        }))
        _make_date_dir(tmpdir, "2026-01-05", file_name, _make_df("2026-01-05", {
            "symbol": ["A", "B"],
            "factor1": [np.nan, 200.0],
        }))

        _ffill_bfill_file_group(
            ["2026-01-03", "2026-01-04", "2026-01-05"],
            tmpdir,
            "test",
        )

        df1 = pd.read_parquet(os.path.join(tmpdir, "2026", "2026-01-03", file_name))
        df2 = pd.read_parquet(os.path.join(tmpdir, "2026", "2026-01-04", file_name))
        df3 = pd.read_parquet(os.path.join(tmpdir, "2026", "2026-01-05", file_name))

        # A: 100 propagates forward
        assert df1[df1["symbol"] == "A"]["factor1"].iloc[0] == 100.0
        assert df2[df2["symbol"] == "A"]["factor1"].iloc[0] == 100.0
        assert df3[df3["symbol"] == "A"]["factor1"].iloc[0] == 100.0

        # B: NaN on d1/d2 stays NaN, d3 value preserved
        assert np.isnan(df1[df1["symbol"] == "B"]["factor1"].iloc[0])
        assert np.isnan(df2[df2["symbol"] == "B"]["factor1"].iloc[0])
        assert df3[df3["symbol"] == "B"]["factor1"].iloc[0] == 200.0


def test_backfill_no_future_leak():
    """Values from later dates must NOT leak into earlier dates."""
    with tempfile.TemporaryDirectory() as tmpdir:
        file_name = "factors_no_leak.parquet"

        _make_date_dir(tmpdir, "2026-01-03", file_name, _make_df("2026-01-03", {
            "symbol": ["X"],
            "f": [np.nan],
        }))
        _make_date_dir(tmpdir, "2026-01-04", file_name, _make_df("2026-01-04", {
            "symbol": ["X"],
            "f": [np.nan],
        }))
        _make_date_dir(tmpdir, "2026-01-05", file_name, _make_df("2026-01-05", {
            "symbol": ["X"],
            "f": [42.0],
        }))

        _ffill_bfill_file_group(["2026-01-03", "2026-01-04", "2026-01-05"], tmpdir, "no_leak")

        df1 = pd.read_parquet(os.path.join(tmpdir, "2026", "2026-01-03", file_name))
        df2 = pd.read_parquet(os.path.join(tmpdir, "2026", "2026-01-04", file_name))

        assert np.isnan(df1[df1["symbol"] == "X"]["f"].iloc[0])
        assert np.isnan(df2[df2["symbol"] == "X"]["f"].iloc[0])


def test_backfill_single_date_noop():
    """Single date produces no change (nothing to forward from)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        file_name = "factors_single.parquet"
        _make_date_dir(tmpdir, "2026-01-03", file_name, _make_df("2026-01-03", {
            "symbol": ["X"],
            "f": [np.nan],
        }))

        _ffill_bfill_file_group(["2026-01-03"], tmpdir, "single")

        df = pd.read_parquet(os.path.join(tmpdir, "2026", "2026-01-03", file_name))
        assert np.isnan(df["f"].iloc[0])


def test_backfill_multiple_factors():
    """All factor columns are independently forward-filled."""
    with tempfile.TemporaryDirectory() as tmpdir:
        file_name = "factors_multi.parquet"

        _make_date_dir(tmpdir, "2026-01-03", file_name, _make_df("2026-01-03", {
            "symbol": ["A"],
            "f1": [10.0],
            "f2": [100.0],
        }))
        _make_date_dir(tmpdir, "2026-01-04", file_name, _make_df("2026-01-04", {
            "symbol": ["A"],
            "f1": [np.nan],
            "f2": [np.nan],
        }))

        _ffill_bfill_file_group(["2026-01-03", "2026-01-04"], tmpdir, "multi")

        df2 = pd.read_parquet(os.path.join(tmpdir, "2026", "2026-01-04", file_name))
        assert df2[df2["symbol"] == "A"]["f1"].iloc[0] == 10.0
        assert df2[df2["symbol"] == "A"]["f2"].iloc[0] == 100.0


def test_backfill_disjoint_symbols():
    """Symbols appearing only in some dates are handled correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        file_name = "factors_disjoint.parquet"

        _make_date_dir(tmpdir, "2026-01-03", file_name, _make_df("2026-01-03", {
            "symbol": ["A"],
            "f": [10.0],
        }))
        _make_date_dir(tmpdir, "2026-01-04", file_name, _make_df("2026-01-04", {
            "symbol": ["B"],
            "f": [np.nan],
        }))

        _ffill_bfill_file_group(["2026-01-03", "2026-01-04"], tmpdir, "disjoint")

        df1 = pd.read_parquet(os.path.join(tmpdir, "2026", "2026-01-03", file_name))
        df2 = pd.read_parquet(os.path.join(tmpdir, "2026", "2026-01-04", file_name))

        # A exists on d1 only, unchanged
        assert df1[df1["symbol"] == "A"]["f"].iloc[0] == 10.0
        # B exists on d2 only, NaN stays NaN
        assert np.isnan(df2[df2["symbol"] == "B"]["f"].iloc[0])
