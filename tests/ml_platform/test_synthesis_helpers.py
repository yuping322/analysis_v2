"""Tests for synthesis module helper functions.

Covers _to_flat_v2 and _ensure_stock_id_col in
ml/platform/components/synthesis/__init__.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.synthesis import (
    _ensure_stock_id_col,
    _to_flat_v2,
)


class TestToFlatV2:
    """Test _to_flat_v2 helper."""

    def test_multiindex_converts_to_flat(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        df = pd.DataFrame({"val": range(6)}, index=idx)
        result = _to_flat_v2(df)
        assert isinstance(result.index, pd.RangeIndex)
        assert "date" in result.columns
        assert "stock_id" in result.columns
        assert "symbol" not in result.columns

    def test_flat_dataframe_unchanged(self):
        df = pd.DataFrame({"x": [1, 2]}, index=pd.RangeIndex(2))
        result = _to_flat_v2(df)
        assert isinstance(result.index, pd.RangeIndex)
        assert list(result.columns) == ["x"]

    def test_empty_multiindex(self):
        idx = pd.MultiIndex.from_product(
            [pd.DatetimeIndex([]), pd.Index([])], names=["date", "symbol"]
        )
        df = pd.DataFrame(index=idx)
        result = _to_flat_v2(df)
        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert "stock_id" in result.columns

    def test_symbol_column_renamed(self):
        df = pd.DataFrame({"symbol": ["a", "b"], "val": [1, 2]})
        result = _to_flat_v2(df)
        assert "stock_id" in result.columns
        assert "symbol" not in result.columns

    def test_non_multiindex_without_symbol_unchanged(self):
        df = pd.DataFrame({"x": [1, 2]})
        result = _to_flat_v2(df)
        assert list(result.columns) == ["x"]

    def test_multiindex_with_extra_levels(self):
        dates = pd.date_range("2024-01-01", periods=2, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product(
            [dates, symbols, ["p", "q"]], names=["date", "symbol", "extra"]
        )
        df = pd.DataFrame({"val": range(8)}, index=idx)
        result = _to_flat_v2(df)
        assert "date" in result.columns
        assert "stock_id" in result.columns
        assert "extra" in result.columns

    def test_preserves_data_values(self):
        dates = pd.date_range("2024-01-01", periods=2, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        df = pd.DataFrame({"val": [10, 20, 30, 40]}, index=idx)
        result = _to_flat_v2(df)
        assert list(result["val"]) == [10, 20, 30, 40]
        assert list(result["stock_id"]) == ["a", "b", "a", "b"]


class TestEnsureStockIdCol:
    """Test _ensure_stock_id_col helper."""

    def test_already_has_stock_id(self):
        df = pd.DataFrame({"stock_id": ["a", "b"], "val": [1, 2]})
        result = _ensure_stock_id_col(df)
        assert list(result.columns) == ["stock_id", "val"]

    def test_renames_symbol_to_stock_id(self):
        df = pd.DataFrame({"symbol": ["a", "b"], "val": [1, 2]})
        result = _ensure_stock_id_col(df)
        assert "stock_id" in result.columns
        assert "symbol" not in result.columns
        assert list(result["stock_id"]) == ["a", "b"]

    def test_no_change_when_neither_present(self):
        df = pd.DataFrame({"val": [1, 2]})
        result = _ensure_stock_id_col(df)
        assert list(result.columns) == ["val"]

    def test_multiindex_with_symbol_level(self):
        dates = pd.date_range("2024-01-01", periods=2, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        df = pd.DataFrame({"val": range(4)}, index=idx)
        result = _ensure_stock_id_col(df)
        assert isinstance(result.index, pd.MultiIndex)
        assert "symbol" in result.index.names

    def test_multiindex_with_stock_id_already(self):
        dates = pd.date_range("2024-01-01", periods=2, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "stock_id"])
        df = pd.DataFrame({"val": range(4)}, index=idx)
        result = _ensure_stock_id_col(df)
        assert "stock_id" in result.index.names
        assert "symbol" not in result.columns

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        result = _ensure_stock_id_col(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 0

    def test_both_symbol_and_stock_id(self):
        df = pd.DataFrame({"symbol": ["a", "b"], "stock_id": ["x", "y"]})
        result = _ensure_stock_id_col(df)
        assert "stock_id" in result.columns
        assert "symbol" in result.columns  # already present, no need to rename

    def test_preserves_other_columns(self):
        df = pd.DataFrame({"symbol": ["a", "b"], "val": [1, 2], "extra": [3, 4]})
        result = _ensure_stock_id_col(df)
        assert list(result.columns) == ["stock_id", "val", "extra"]
        assert list(result["stock_id"]) == ["a", "b"]
        assert list(result["val"]) == [1, 2]
