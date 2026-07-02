from unittest.mock import MagicMock

import json
import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.events import (
    CorpActionSignal,
    DividendExDateSignal,
    EarningsCalendarSignal,
    EquityPledgeSignal,
    RestrictedUnlockSignal,
    ShareRepurchaseSignal,
)

EXPECTED_COLS = ["date", "type", "direction", "strength", "metadata"]


def _daily(end_date="2024-01-15", n=90):
    dates = pd.bdate_range(end=end_date, periods=n)
    close = np.linspace(90, 100, n)
    close[-1] = close[-2] * 1.03
    rng = np.random.RandomState(42)
    high = close * (1 + rng.rand(n) * 0.01)
    low = close * (1 - rng.rand(n) * 0.01)
    open_p = close * (1 + rng.randn(n) * 0.005)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low,
         "close": close, "volume": volume},
        index=dates,
    )


class TestEarningsCalendarSignal:
    def test_earnings_drift_attributes(self):
        sig = EarningsCalendarSignal()
        assert sig.name == "earnings_drift"
        assert sig.signal_type == "event"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_earnings_drift_detect_schema(self):
        income = pd.DataFrame(
            {"publish_date": ["2024-01-15"]},
            index=pd.to_datetime(["2024-01-15"]),
        )
        daily = _daily(end_date="2024-01-15", n=90)
        mock_ds = MagicMock()
        mock_ds.get_financial.return_value = income
        mock_ds.get_stock_daily.return_value = daily
        sig = EarningsCalendarSignal(pre_window=10, post_window=5, lookback_days=90)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_earnings_drift_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_financial.return_value = pd.DataFrame()
        sig = EarningsCalendarSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_earnings_drift_empty_on_none_data(self):
        mock_ds = MagicMock()
        mock_ds.get_financial.return_value = None
        sig = EarningsCalendarSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_earnings_drift_metadata_jsonable(self):
        income = pd.DataFrame(
            {"publish_date": ["2024-01-15"]},
            index=pd.to_datetime(["2024-01-15"]),
        )
        daily = _daily(end_date="2024-01-15", n=90)
        mock_ds = MagicMock()
        mock_ds.get_financial.return_value = income
        mock_ds.get_stock_daily.return_value = daily
        sig = EarningsCalendarSignal(pre_window=10, post_window=5, lookback_days=90)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestDividendExDateSignal:
    def test_dividend_ex_attributes(self):
        sig = DividendExDateSignal()
        assert sig.name == "dividend_ex"
        assert sig.signal_type == "event"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_dividend_ex_detect_schema(self):
        div_df = pd.DataFrame(
            {
                "ex_date": pd.to_datetime(["2024-01-15"]),
                "cash_dividend_per_share": [3.0],
            },
            index=pd.to_datetime(["2024-01-15"]),
        )
        daily = _daily(end_date="2024-01-15", n=60)
        mock_ds = MagicMock()
        mock_ds.get_dividend.return_value = div_df
        mock_ds.get_stock_daily.return_value = daily
        sig = DividendExDateSignal(min_yield=0.02, window=60)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_dividend_ex_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_dividend.return_value = pd.DataFrame()
        sig = DividendExDateSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_dividend_ex_empty_on_none_data(self):
        mock_ds = MagicMock()
        mock_ds.get_dividend.return_value = None
        sig = DividendExDateSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_dividend_ex_metadata_jsonable(self):
        div_df = pd.DataFrame(
            {
                "ex_date": pd.to_datetime(["2024-01-15"]),
                "cash_dividend_per_share": [3.0],
            },
            index=pd.to_datetime(["2024-01-15"]),
        )
        daily = _daily(end_date="2024-01-15", n=60)
        mock_ds = MagicMock()
        mock_ds.get_dividend.return_value = div_df
        mock_ds.get_stock_daily.return_value = daily
        sig = DividendExDateSignal(min_yield=0.02, window=60)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestRestrictedUnlockSignal:
    def test_restricted_unlock_attributes(self):
        sig = RestrictedUnlockSignal()
        assert sig.name == "restricted_unlock"
        assert sig.signal_type == "event"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_restricted_unlock_detect_schema(self):
        release_df = pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "release_date": ["2024-01-15"],
                "released_shares": [10000000],
                "total_shares": [100000000],
            }
        )
        daily = _daily(end_date="2024-01-15", n=30)
        mock_ds = MagicMock()
        mock_ds.get_restricted_release.return_value = release_df
        mock_ds.get_stock_daily.return_value = daily
        sig = RestrictedUnlockSignal(unlock_pct=0.05)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_restricted_unlock_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_restricted_release.return_value = pd.DataFrame()
        sig = RestrictedUnlockSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_restricted_unlock_empty_on_none_data(self):
        mock_ds = MagicMock()
        mock_ds.get_restricted_release.return_value = None
        sig = RestrictedUnlockSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_restricted_unlock_metadata_jsonable(self):
        release_df = pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "release_date": ["2024-01-15"],
                "released_shares": [10000000],
                "total_shares": [100000000],
            }
        )
        daily = _daily(end_date="2024-01-15", n=30)
        mock_ds = MagicMock()
        mock_ds.get_restricted_release.return_value = release_df
        mock_ds.get_stock_daily.return_value = daily
        sig = RestrictedUnlockSignal(unlock_pct=0.05)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestShareRepurchaseSignal:
    def test_share_repurchase_attributes(self):
        sig = ShareRepurchaseSignal()
        assert sig.name == "share_repurchase"
        assert sig.signal_type == "event"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_share_repurchase_detect_schema(self):
        repo_df = pd.DataFrame(
            {
                "progress_ratio": [0.8],
                "buy_amount": [20000000],
                "announce_date": ["2024-01-15"],
            }
        )
        mock_ds = MagicMock()
        mock_ds.get_repurchase_data.return_value = repo_df
        sig = ShareRepurchaseSignal(exec_ratio=0.5)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_share_repurchase_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_repurchase_data.return_value = pd.DataFrame()
        sig = ShareRepurchaseSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_share_repurchase_empty_on_none_data(self):
        mock_ds = MagicMock()
        mock_ds.get_repurchase_data.return_value = None
        sig = ShareRepurchaseSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_share_repurchase_metadata_jsonable(self):
        repo_df = pd.DataFrame(
            {
                "progress_ratio": [0.8],
                "buy_amount": [20000000],
                "announce_date": ["2024-01-15"],
            }
        )
        mock_ds = MagicMock()
        mock_ds.get_repurchase_data.return_value = repo_df
        sig = ShareRepurchaseSignal(exec_ratio=0.5)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestEquityPledgeSignal:
    def test_equity_pledge_attributes(self):
        sig = EquityPledgeSignal()
        assert sig.name == "equity_pledge"
        assert sig.signal_type == "event"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_equity_pledge_detect_schema(self):
        pledge_df = pd.DataFrame({"pledge_ratio": [0.7]})
        mock_ds = MagicMock()
        mock_ds.get_equity_pledge.return_value = pledge_df
        sig = EquityPledgeSignal(pledge_pct=0.5, warning_drop=0.3)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_equity_pledge_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_equity_pledge.return_value = pd.DataFrame()
        sig = EquityPledgeSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_equity_pledge_empty_on_none_data(self):
        mock_ds = MagicMock()
        mock_ds.get_equity_pledge.return_value = None
        sig = EquityPledgeSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_equity_pledge_metadata_jsonable(self):
        pledge_df = pd.DataFrame({"pledge_ratio": [0.7]})
        mock_ds = MagicMock()
        mock_ds.get_equity_pledge.return_value = pledge_df
        sig = EquityPledgeSignal(pledge_pct=0.5, warning_drop=0.3)
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])


class TestCorpActionSignal:
    def test_corp_action_attributes(self):
        sig = CorpActionSignal()
        assert sig.name == "corp_action"
        assert sig.signal_type == "event"
        assert any("\u4e00" <= c <= "\u9fff" for c in sig.description)

    def test_corp_action_detect_schema(self):
        info = {"st_status": "", "name": "NewCo"}
        name_history = pd.DataFrame(
            {"name": ["OldCo"]},
            index=pd.to_datetime(["2023-01-01"]),
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_info.return_value = info
        mock_ds.get_st_stocks.return_value = []
        mock_ds.get_name_history.return_value = name_history
        sig = CorpActionSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS

    def test_corp_action_empty_on_short_data(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_info.return_value = {}
        sig = CorpActionSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_corp_action_empty_on_none_info(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_info.return_value = None
        sig = CorpActionSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_corp_action_metadata_jsonable(self):
        info = {"st_status": "", "name": "NewCo"}
        name_history = pd.DataFrame(
            {"name": ["OldCo"]},
            index=pd.to_datetime(["2023-01-01"]),
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_info.return_value = info
        mock_ds.get_st_stocks.return_value = []
        mock_ds.get_name_history.return_value = name_history
        sig = CorpActionSignal()
        sig._data_source = mock_ds
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for _, row in result.iterrows():
                json.dumps(row["metadata"])
