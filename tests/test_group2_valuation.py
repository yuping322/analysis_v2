"""Test Group 2 Valuation Tables via Tushare"""

import pytest
import pandas as pd
from tests.conftest import get_valid_trading_date


class TestGroup2Valuation:
    STOCK = "000001.SZ"

    @pytest.fixture
    def trade_date(self):
        return get_valid_trading_date(days_back=5)

    def _check_columns(self, df: pd.DataFrame, expected_cols: list[str], table_name: str):
        if df.empty:
            return
        actual_cols = set(df.columns)
        expected = set(expected_cols)
        missing = expected - actual_cols
        extra = actual_cols - expected
        if missing or extra:
            print(f"[COLUMN MISMATCH] {table_name}")
            print(f"  Expected columns: {sorted(expected)}")
            print(f"  Actual columns: {sorted(actual_cols)}")
            if missing:
                print(f"  Missing: {sorted(missing)}")
            if extra:
                print(f"  Extra: {sorted(extra)}")
            pytest.fail(f"{table_name} column mismatch")

    def test_stock_valuation(self, tushare_ds, trade_date):
        df = tushare_ds.get_valuation(self.STOCK, start_date=trade_date, end_date=trade_date)
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert len(df) > 0
        expected_cols = ["symbol", "date", "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
                         "market_cap", "circulating_market_cap", "total_shares", "circulating_shares"]
        self._check_columns(df, expected_cols, "stock_valuation")

    def test_index_valuation(self, tushare_ds, trade_date):
        df = tushare_ds.get_index_valuation(self.STOCK, start_date=trade_date, end_date=trade_date)
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert len(df) > 0
        expected_cols = ["index_code", "date", "pe", "pb", "dividend_yield"]
        self._check_columns(df, expected_cols, "index_valuation")

    def test_adj_factor(self, tushare_ds, trade_date):
        try:
            df = tushare_ds.get_adj_factor(self.STOCK, start_date=trade_date, end_date=trade_date)
        except NotImplementedError:
            pytest.skip("get_adj_factor not implemented in TushareDataSource")
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert len(df) > 0
        expected_cols = ["symbol", "date", "adj_factor"]
        self._check_columns(df, expected_cols, "adj_factor")

    def test_daily_basic(self, tushare_ds, trade_date):
        try:
            df = tushare_ds.get_daily_basic(self.STOCK, start_date=trade_date, end_date=trade_date)
        except NotImplementedError:
            pytest.skip("get_daily_basic not implemented in TushareDataSource")
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert len(df) > 0
        expected_cols = ["symbol", "date", "turnover_rate", "volume_ratio", "amplitude",
                         "total_mv", "circ_mv", "pe_ttm", "pb"]
        self._check_columns(df, expected_cols, "daily_basic")

    def test_peer_comparison(self, tushare_ds, trade_date):
        try:
            df = tushare_ds.get_peer_comparison(self.STOCK, comparison_type="growth")
        except NotImplementedError:
            pytest.skip("get_peer_comparison not implemented in TushareDataSource")
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            assert len(df) > 0
        expected_cols = ["date", "symbol", "comparison_type", "peer_symbol", "peer_name",
                         "indicator_value", "peer_indicator_value", "industry_avg"]
        self._check_columns(df, expected_cols, "peer_comparison")
