"""Tests for data/realtime_minute.py"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.realtime_minute import MinuteFetcher


@pytest.fixture
def fetcher():
    return MinuteFetcher()


def test_fetch_tx_returns_dataframe(fetcher):
    with patch("akshare.stock_zh_a_minute") as mock_ak:
        mock_ak.return_value = pd.DataFrame(
            {
                "day": ["2024-01-02 09:31:00", "2024-01-02 09:32:00"],
                "open": [10.0, 10.1],
                "close": [10.05, 10.15],
                "high": [10.10, 10.20],
                "low": [9.95, 10.05],
                "volume": [100, 120],
                "amount": [1005.0, 1218.0],
            }
        )
        df = fetcher.fetch("000001.SZ", date="2024-01-02")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert "close" in df.columns


def test_fetch_tx_empty(fetcher):
    with patch("akshare.stock_zh_a_minute") as mock_ak:
        mock_ak.return_value = pd.DataFrame()
        df = fetcher.fetch("000001.SZ", date="2024-01-02")
        assert df.empty


def test_fetch_tx_raises_returns_empty(fetcher):
    with patch("akshare.stock_zh_a_minute", side_effect=RuntimeError("API error")):
        df = fetcher.fetch("000001.SZ", date="2024-01-02")
        assert df.empty


def test_fetch_em_returns_dataframe(fetcher):
    with patch("akshare.stock_zh_a_hist_min_em") as mock_ak:
        mock_ak.return_value = pd.DataFrame(
            {
                "时间": ["2024-01-02 09:31:00"],
                "开盘": [10.0],
                "收盘": [10.05],
                "最高": [10.10],
                "最低": [9.95],
                "成交量": [100],
                "成交额": [1005.0],
            }
        )
        df = fetcher.fetch_em("000001.SZ", start="2024-01-02", end="2024-01-02")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "symbol" in df.columns


def test_fetch_em_symbol_normalization(fetcher):
    with patch("akshare.stock_zh_a_hist_min_em") as mock_ak:
        mock_ak.return_value = pd.DataFrame(
            {
                "时间": ["2024-01-02 09:31:00"],
                "开盘": [10.0],
                "收盘": [10.05],
                "最高": [10.10],
                "最低": [9.95],
                "成交量": [100],
                "成交额": [1005.0],
            }
        )
        df = fetcher.fetch_em("600001.SH", start="2024-01-02", end="2024-01-02")
        assert df["symbol"].iloc[0] == "600001.SH"


def test_fetch_em_volume_hand_to_share(fetcher):
    with patch("akshare.stock_zh_a_hist_min_em") as mock_ak:
        mock_ak.return_value = pd.DataFrame(
            {
                "时间": ["2024-01-02 09:31:00"],
                "开盘": [10.0],
                "收盘": [10.05],
                "最高": [10.10],
                "最低": [9.95],
                "成交量": [100],
                "成交额": [1005.0],
            }
        )
        df = fetcher.fetch_em("000001.SZ", start="2024-01-02", end="2024-01-02")
        assert df["volume"].iloc[0] == 10000


def test_fetch_em_invalid_symbol(fetcher):
    df = fetcher.fetch_em("AAPL")
    assert df.empty


def test_normalize_strips_suffix():
    from analysis_v2.data.realtime_minute import _normalize

    assert _normalize("000001.SZ") == "000001"
    assert _normalize("600001.XSHG") == "600001"
