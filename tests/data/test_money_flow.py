"""Tests for data/money_flow.py"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.money_flow import MoneyFlowLoader


@pytest.fixture
def mock_ds():
    class _Mock:
        def get_money_flow(self, symbol, start_date=None, end_date=None):
            return pd.DataFrame({
                "date": ["2024-01-02", "2024-01-03"],
                "net_inflow": [1e8, -2e8],
                "net_inflow_pct": [0.5, -1.2],
                "small_net_inflow": [2e7, -3e7],
            })
        def get_north_money(self, start_date=None, end_date=None):
            return pd.DataFrame({
                "net_inflow": [5e9, -1e9],
            }, index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
        def get_sector_fund_flow(self, sector_type="industry", indicator="今日"):
            return pd.DataFrame({"sector_code": ["BK1001"], "net_inflow": [3e8]})
    return _Mock()


def test_stock_flow(mock_ds):
    loader = MoneyFlowLoader(data_source=mock_ds)
    df = loader.stock_flow("000001.SZ")
    assert "net_inflow" in df.columns
    assert len(df) == 2


def test_stock_flow_normalized(mock_ds):
    loader = MoneyFlowLoader(data_source=mock_ds)
    df = loader.stock_flow("000001.SZ")
    assert pd.api.types.is_numeric_dtype(df["net_inflow"])


def test_north_flow(mock_ds):
    loader = MoneyFlowLoader(data_source=mock_ds)
    df = loader.north_flow()
    assert len(df) == 2


def test_sector_flow(mock_ds):
    loader = MoneyFlowLoader(data_source=mock_ds)
    df = loader.sector_flow_rank()
    assert len(df) == 1


def test_normalize_units_wan_to_yuan():
    loader = MoneyFlowLoader(data_source=None)
    df = pd.DataFrame({"net_inflow": [1.0, 2.0], "date": ["a", "b"]})
    result = loader._normalize_units(df)
    assert result["net_inflow"].iloc[0] == 1e4


def test_normalize_units_yuan_unchanged():
    loader = MoneyFlowLoader(data_source=None)
    df = pd.DataFrame({"net_inflow": [1e8, 2e8], "date": ["a", "b"]})
    result = loader._normalize_units(df)
    assert result["net_inflow"].iloc[0] == 1e8


def test_empty_data(mock_ds):
    mock_ds_empty = mock_ds
    mock_ds_empty.get_money_flow = lambda *a, **kw: pd.DataFrame()
    loader = MoneyFlowLoader(data_source=mock_ds_empty)
    df = loader.stock_flow("missing")
    assert df.empty
