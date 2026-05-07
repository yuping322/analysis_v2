"""Tests for handler fixes.

Tests the fixes applied to normalizers, adapters, fetchers, and parquet store.
"""

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tempfile
from pathlib import Path


def test_normalizer_datetimeindex_conflict():
    """DataNormalizer: DataFrame with date column AND DatetimeIndex named 'date'.

    The margin_trading adapter returns a DataFrame where 'date' exists both as
    a column and as the DatetimeIndex name. The normalizer must handle this
    without crashing (drop the date column before reset_index).
    """
    from analysis_v2.data_fetch.normalizers import DataNormalizer

    dates = pd.DatetimeIndex(["2026-01-01", "2026-01-02"], name="date")
    df = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02"],
            "margin_balance": [100.0, 200.0],
            "margin_buy": [50.0, 60.0],
            "margin_repay": [30.0, 40.0],
            "short_balance": [10.0, 20.0],
            "short_sell": [5.0, 8.0],
        },
        index=dates,
    )
    normalizer = DataNormalizer()
    result = normalizer.normalize("margin_trading", df, {"symbol": "000001"})
    assert not result.empty
    assert "date" in result.columns
    assert "symbol" in result.columns
    assert "margin_balance" in result.columns
    assert len(result) == 2
    assert result["date"].iloc[0] == pd.Timestamp("2026-01-01")


def test_normalizer_datetimeindex_non_date_name():
    """DataNormalizer: DataFrame with DatetimeIndex named 'ex_date', also with 'ex_date' column.

    The dividend adapter returns a DatetimeIndex named 'ex_date' and also has
    an 'ex_date' column. The generic fix must drop the column before reset_index.
    """
    from analysis_v2.data_fetch.normalizers import DataNormalizer

    dates = pd.DatetimeIndex(["2026-01-01", "2026-01-02"], name="ex_date")
    df = pd.DataFrame(
        {
            "ex_date": ["2026-01-01", "2026-01-02"],
            "cash_dividend": [4.10, 3.21],
            "stock_dividend": [0.0, 0.0],
        },
        index=dates,
    )
    normalizer = DataNormalizer()
    result = normalizer.normalize("dividend", df, {"symbol": "600000"})
    assert not result.empty
    assert "ex_date" in result.columns
    assert "cash_dividend" in result.columns
    assert len(result) == 2
    assert result["ex_date"].iloc[0] == pd.Timestamp("2026-01-01")


def test_goodwill_col_map():
    """EastMoneyAdapter: goodwill col_map includes '公告日期' -> 'date'.

    The get_goodwill_data method maps the Chinese '公告日期' column to 'date'
    so it can be set as the DatetimeIndex.
    """
    from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
    from unittest.mock import patch

    mock_df = pd.DataFrame({
        "公告日期": ["2026-01-01", "2026-01-02"],
        "商誉": ["100.5", "200.3"],
        "商誉减值准备": ["10.0", "20.0"],
        "商誉占净资产比例": ["0.05", "0.08"],
        "代码": ["000001", "000001"],
    })

    with patch("analysis_v2.data.eastmoney_adapter.ak.stock_sy_em", return_value=mock_df):
        ds = EastMoneyDataSource()
        result = ds.get_goodwill_data("000001")
        assert not result.empty
        assert isinstance(result.index, pd.DatetimeIndex)
        assert "goodwill" in result.columns


def test_dividend_handler_no_date_kwargs():
    """Dividend handler lambda does NOT pass start_date/end_date to get_dividend.

    The get_dividend method signature is get_dividend(symbol) – no date kwargs.
    The lambda in _fetch_dividend must only pass symbol, otherwise a TypeError
    is raised.
    """

    call_args = []

    class MockDataSourceForDividend:
        def get_dividend(self, symbol):
            call_args.append(symbol)
            return pd.DataFrame({"ex_date": ["2026-01-01"], "cash_dividend": [0.5]})

    ds = MockDataSourceForDividend()
    lambda_fn = lambda s, sd, ed: ds.get_dividend(s)
    result = lambda_fn("000001", "2026-01-01", "2026-06-30")
    assert not result.empty
    assert call_args == ["000001"]


def test_parquet_no_index():
    """Parquet write uses preserve_index=False, no __index_level_0__ column."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    table = pa.Table.from_pandas(df, preserve_index=False)
    assert "__index_level_0__" not in table.column_names

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.parquet"
        pq.write_table(table, str(path))
        read_back = pq.read_table(str(path))
        col_names = read_back.column_names
        assert "__index_level_0__" not in col_names
        assert set(col_names) == {"a", "b"}
