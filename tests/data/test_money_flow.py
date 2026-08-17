"""Tests for data/money_flow.py"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.money_flow import MoneyFlowLoader


@pytest.fixture
def mock_ds():
    class _Mock:
        def get_money_flow(self, symbol, start_date=None, end_date=None):
            return pd.DataFrame(
                {
                    "date": ["2024-01-02", "2024-01-03"],
                    "net_inflow": [1e8, -2e8],
                    "net_inflow_pct": [0.5, -1.2],
                    "small_net_inflow": [2e7, -3e7],
                }
            )

        def get_north_money(self, start_date=None, end_date=None):
            return pd.DataFrame(
                {
                    "net_inflow": [5e9, -1e9],
                },
                index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
            )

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


def test_stock_flow_does_not_rescale_adapter_output(mock_ds):
    """单位统一由 adapter 层负责；loader 不应该再对已经是"元"的数据做任何
    基于数值量级的二次缩放（旧的 _normalize_units 启发式已删除——它会和
    adapter 自己的单位换算重复叠加，且逐列独立判断会破坏"四档资金流之和
    等于净额"这个不变量）。"""
    loader = MoneyFlowLoader(data_source=mock_ds)
    df = loader.stock_flow("000001.SZ")
    assert df["net_inflow"].iloc[0] == 1e8
    assert df["small_net_inflow"].iloc[0] == 2e7


def test_empty_data(mock_ds):
    mock_ds_empty = mock_ds
    mock_ds_empty.get_money_flow = lambda *a, **kw: pd.DataFrame()
    loader = MoneyFlowLoader(data_source=mock_ds_empty)
    df = loader.stock_flow("missing")
    assert df.empty
