"""Test P1-1: Batch valuation loading consistency with per-symbol loading."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.session_cache import SessionDataSource


def test_get_valuation_batch_exists():
    """get_valuation_batch method should exist on SessionDataSource."""
    from analysis_v2.data.session_cache import SessionDataSource

    # Verify the method exists via hasattr on a mock-like check
    # Actually just check source code for the method definition
    import inspect

    source = inspect.getsource(SessionDataSource.get_valuation_batch)
    assert source is not None, "get_valuation_batch method not found"
    assert "batch_load" in source, (
        "get_valuation_batch should use batch_load internally"
    )


def test_get_valuation_batch_uses_cache():
    """get_valuation_batch should check _valuation cache first, only load missing."""
    ds = SessionDataSource.__new__(SessionDataSource)
    ds._valuation = {"000001.sz": pd.DataFrame(), "000002.sz": pd.DataFrame()}
    ds._engine = MagicMock()

    # All symbols cached → engine.batch_load NOT called
    result = ds.get_valuation_batch(["000001.SZ", "000002.SZ"], "2026-01-01")
    ds._engine.batch_load.assert_not_called()


def test_get_valuation_batch_missing_triggers_load():
    """Missing symbols should trigger batch_load."""
    mock_engine = MagicMock()
    mock_engine.batch_load.return_value = pd.DataFrame()

    ds = SessionDataSource.__new__(SessionDataSource)
    ds._valuation = {}
    ds._engine = mock_engine
    ds._symbols = ["000001.SZ", "000002.SZ"]
    ds._end_date = "2026-01-01"

    result = ds.get_valuation_batch(["000001.SZ", "000002.SZ"], "2026-01-01")
    mock_engine.batch_load.assert_called_once()
    # Verify it passed symbols
    args, _kwargs = mock_engine.batch_load.call_args
    assert "stock_valuation" in args, "Should load stock_valuation table"


def test_load_valuation_columns_batch_path():
    """load_valuation_columns should use batch path when SessionDataSource."""
    from analysis_v2.factors._data_loaders import load_valuation_columns

    ds = SessionDataSource.__new__(SessionDataSource)
    ds._valuation = {}
    ds._engine = MagicMock()
    ds._symbols = ["000001.SZ"]
    ds._end_date = "2026-01-01"
    # Mock get_valuation_batch to return known data
    ds.get_valuation_batch = MagicMock(
        return_value={
            "000001.sz": pd.DataFrame(
                {
                    "pe_ratio": [15.0, 16.0],
                    "pb_ratio": [1.5, 1.6],
                },
                index=pd.DatetimeIndex(["2026-01-01", "2026-01-02"]),
            )
        }
    )

    daily_ref = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "symbol": ["000001.SZ", "000001.SZ"],
        }
    )

    result = load_valuation_columns(
        ["000001.SZ"],
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-02"),
        ds,
        daily_ref,
    )

    assert "pe_ratio" in result, "pe_ratio should be returned"
    assert "pb_ratio" in result, "pb_ratio should be returned"
