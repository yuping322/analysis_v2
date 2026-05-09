"""Tests for Group 1 market data tables using Tushare."""

from datetime import datetime, timedelta

import pandas as pd
import pytest


def get_valid_trading_date(days_back: int = 10) -> str:
    """Get a valid trading date (weekday) for testing."""
    date = datetime.now() - timedelta(days=days_back)
    while date.weekday() >= 5:
        date -= timedelta(days=1)
    return date.strftime("%Y%m%d")


TABLE_SCHEMAS = {
    "stock_daily": {
        "columns": {"symbol", "date", "open", "high", "low", "close", "volume", "amount", "turnover_rate", "adjust"},
        "method": "get_stock_daily",
        "params": {"symbol": "000001.SZ"},
    },
    "stock_minute": {
        "columns": {"symbol", "date", "time", "open", "high", "low", "close", "volume", "amount", "freq"},
        "method": "get_stock_minute",
        "params": {"symbol": "000001.SZ", "freq": "5min"},
    },
    "call_auction": {
        "columns": {"symbol", "date", "time", "price", "volume", "amount", "bid_volume", "ask_volume"},
        "method": "get_call_auction",
        "params": {"symbol": "000001.SZ"},
    },
    "stock_weekly": {
        "columns": {"symbol", "date", "open", "high", "low", "close", "volume", "amount", "turnover_rate", "adjust"},
        "method": "get_stock_weekly",
        "params": {"symbol": "000001.SZ"},
    },
    "stock_monthly": {
        "columns": {"symbol", "date", "open", "high", "low", "close", "volume", "amount", "turnover_rate", "adjust"},
        "method": "get_stock_monthly",
        "params": {"symbol": "000001.SZ"},
    },
}


class TestGroup1MarketData:
    """Test Group 1 market data tables using Tushare."""

    @pytest.fixture(autouse=True)
    def setup(self, tushare_ds):
        self.ds = tushare_ds
        self.symbol = "000001.SZ"
        self.trade_date = get_valid_trading_date()

    def _check_columns(self, df: pd.DataFrame, expected_columns: set, table_name: str) -> None:
        """Check if DataFrame has expected columns."""
        actual_columns = set(df.columns)
        missing = expected_columns - actual_columns
        extra = actual_columns - expected_columns
        if missing or extra:
            print(f"\nColumn mismatch for {table_name}:")
            print(f"  Expected: {expected_columns}")
            print(f"  Actual: {actual_columns}")
            if missing:
                print(f"  Missing: {missing}")
            if extra:
                print(f"  Extra: {extra}")
        assert actual_columns == expected_columns, f"Column mismatch for {table_name}: missing={missing}, extra={extra}"

    def test_stock_daily(self):
        """Test stock_daily table."""
        df = self.ds.get_stock_daily(
            symbol=self.symbol,
            start_date=self.trade_date,
            end_date=self.trade_date,
        )
        if df.empty:
            pytest.skip(f"No data for stock_daily on {self.trade_date}")
        schema = TABLE_SCHEMAS["stock_daily"]
        self._check_columns(df, schema["columns"], "stock_daily")

    def test_stock_minute(self):
        """Test stock_minute table."""
        df = self.ds.get_stock_minute(
            symbol=self.symbol,
            date=self.trade_date,
            freq="5min",
        )
        if df.empty:
            pytest.skip(f"No data for stock_minute on {self.trade_date}")
        schema = TABLE_SCHEMAS["stock_minute"]
        self._check_columns(df, schema["columns"], "stock_minute")

    def test_call_auction(self):
        """Test call_auction table."""
        df = self.ds.get_call_auction(
            symbol=self.symbol,
            date=self.trade_date,
        )
        if df.empty:
            pytest.skip(f"No data for call_auction on {self.trade_date}")
        schema = TABLE_SCHEMAS["call_auction"]
        self._check_columns(df, schema["columns"], "call_auction")

    def test_stock_weekly(self):
        """Test stock_weekly table."""
        try:
            df = self.ds.get_stock_weekly(
                symbol=self.symbol,
                start_date=self.trade_date,
                end_date=self.trade_date,
            )
        except NotImplementedError:
            pytest.skip("get_stock_weekly not implemented")
        if df.empty:
            pytest.skip(f"No data for stock_weekly on {self.trade_date}")
        schema = TABLE_SCHEMAS["stock_weekly"]
        self._check_columns(df, schema["columns"], "stock_weekly")

    def test_stock_monthly(self):
        """Test stock_monthly table."""
        try:
            df = self.ds.get_stock_monthly(
                symbol=self.symbol,
                start_date=self.trade_date,
                end_date=self.trade_date,
            )
        except NotImplementedError:
            pytest.skip("get_stock_monthly not implemented")
        if df.empty:
            pytest.skip(f"No data for stock_monthly on {self.trade_date}")
        schema = TABLE_SCHEMAS["stock_monthly"]
        self._check_columns(df, schema["columns"], "stock_monthly")
