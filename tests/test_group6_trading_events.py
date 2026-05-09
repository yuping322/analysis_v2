"""Tests for Group 6 Trading Events data (tushare)."""

import pytest
import pandas as pd
from datetime import datetime, timedelta


def get_valid_trading_date(days_back: int = 10) -> str:
    """Get a valid trading date (weekday) for testing."""
    date = datetime.now() - timedelta(days=days_back)
    while date.weekday() >= 5:
        date -= timedelta(days=1)
    return date.strftime("%Y-%m-%d")


class TestGroup6TradingEvents:
    """Test trading events data from Tushare."""

    @pytest.fixture
    def trade_date(self) -> str:
        """Get a recent trading date."""
        return get_valid_trading_date(days_back=5)

    def test_limit_up_pool(self, tushare_ds, trade_date):
        """Test limit_up_pool fetch."""
        df = tushare_ds.get_limit_up_pool(date=trade_date, pool_type="today")
        if not df.empty:
            schema_cols = {
                "date", "symbol", "name", "limit_times", "first_limit_time",
                "last_limit_time", "open_times", "limit_reason", "turnover_rate",
                "float_mkt_cap", "pool_type"
            }
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"limit_up_pool column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"

    def test_limit_down_pool(self, tushare_ds, trade_date):
        """Test limit_down_pool fetch."""
        df = tushare_ds.get_limit_down_pool(date=trade_date)
        if not df.empty:
            schema_cols = {
                "date", "symbol", "name", "limit_time", "limit_reason", "turnover_rate"
            }
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"limit_down_pool column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"

    def test_limit_stats(self, tushare_ds, trade_date):
        """Test limit_stats fetch."""
        df = tushare_ds.get_limit_stats(start_date=trade_date, end_date=trade_date)
        if not df.empty:
            schema_cols = {
                "date", "limit_up_count", "limit_down_count",
                "break_upboard_count", "break_downboard_count"
            }
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"limit_stats column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"

    def test_limit_list(self, tushare_ds, trade_date):
        """Test limit_list fetch for a specific symbol."""
        df = tushare_ds.get_limit_list(symbol="000001.SZ", start_date=trade_date, end_date=trade_date)
        if not df.empty:
            schema_cols = {
                "date", "symbol", "name", "close", "pct_change", "turnover_rate",
                "volume", "amount", "prev_close", "up_stat", "down_stat", "open_times"
            }
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"limit_list column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"

    def test_dragon_tiger(self, tushare_ds, trade_date):
        """Test dragon_tiger (top_list) fetch."""
        df = tushare_ds.get_dragon_tiger_list(date=trade_date)
        if not df.empty:
            schema_cols = {
                "date", "symbol", "reason", "buy_amount", "sell_amount", "net_amount", "rank"
            }
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"dragon_tiger column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"

    def test_dragon_tiger_detail(self, tushare_ds, trade_date):
        """Test dragon_tiger_detail (top_list with ts_code) fetch."""
        df = tushare_ds.get_dragon_tiger_summary(
            symbol="000001.SZ", start_date=trade_date, end_date=trade_date
        )
        if not df.empty:
            schema_cols = {
                "date", "symbol", "broker", "buy_amount", "sell_amount", "net_amount", "type"
            }
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"dragon_tiger_detail column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"

    def test_block_trade(self, tushare_ds, trade_date):
        """Test block_trade fetch."""
        df = tushare_ds.get_block_deal(
            symbol="000001.SZ", start_date=trade_date, end_date=trade_date
        )
        if not df.empty:
            schema_cols = {
                "date", "symbol", "price", "volume", "amount", "premium_rate",
                "buyer_broker", "seller_broker"
            }
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"block_trade column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"

    def test_block_deal_summary(self, tushare_ds, trade_date):
        """Test block_deal_summary fetch."""
        df = tushare_ds.get_block_deal_summary(date=trade_date)
        if not df.empty:
            schema_cols = {"date", "total_count", "total_amount", "total_volume"}
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"block_deal_summary column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"

    def test_market_anomalies(self, tushare_ds):
        """Test market_anomalies fetch."""
        df = tushare_ds.get_market_anomalies()
        if not df.empty:
            schema_cols = {
                "date", "symbol", "name", "time", "change_pct", "reason", "description"
            }
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"market_anomalies column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"

    def test_technical_ranking(self, tushare_ds, trade_date):
        """Test technical_ranking fetch."""
        df = tushare_ds.get_technical_ranking(symbol="000001.SZ")
        if not df.empty:
            schema_cols = {
                "date", "symbol", "name", "close", "change_pct", "ranking_type"
            }
            actual_cols = set(df.columns)
            missing = schema_cols - actual_cols
            extra = actual_cols - schema_cols
            if missing or extra:
                print(f"technical_ranking column mismatch - missing: {missing}, extra: {extra}")
            assert not missing, f"Missing columns: {missing}"
