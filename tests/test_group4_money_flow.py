"""Test Group 4: Money Flow related data from Tushare."""

import pandas as pd
import pytest

from tests.conftest import get_valid_trading_date


class TestGroup4MoneyFlow:
    """Test money flow related Tushare data sources."""

    TEST_SYMBOL = "000001.SZ"

    @pytest.fixture
    def trading_date(self):
        """Get a valid trading date for testing."""
        return get_valid_trading_date(days_back=5)

    def test_money_flow(self, tushare_ds, trading_date):
        """Test money_flow table."""
        df = tushare_ds.get_money_flow(
            self.TEST_SYMBOL,
            start_date=trading_date,
            end_date=trading_date
        )
        expected_cols = {"net_inflow", "super_large_net_inflow", "large_net_inflow",
                         "medium_net_inflow", "small_net_inflow"}
        if not df.empty:
            actual_cols = set(df.columns)
            missing = expected_cols - actual_cols
            extra = actual_cols - expected_cols
            if missing or extra:
                print(f"Column mismatch - Missing: {missing}, Extra: {extra}")
            assert not missing, f"Missing columns: {missing}"
        assert isinstance(df, pd.DataFrame)

    def test_north_money(self, tushare_ds, trading_date):
        """Test north_money table."""
        df = tushare_ds.get_north_money(
            start_date=trading_date,
            end_date=trading_date
        )
        expected_cols = {"net_inflow", "north_net_inflow", "south_net_inflow"}
        if not df.empty:
            actual_cols = set(df.columns)
            missing = expected_cols - actual_cols
            extra = actual_cols - expected_cols
            if missing or extra:
                print(f"Column mismatch - Missing: {missing}, Extra: {extra}")
            assert not missing, f"Missing columns: {missing}"
        assert isinstance(df, pd.DataFrame)

    def test_north_holdings(self, tushare_ds, trading_date):
        """Test north_holdings table."""
        df = tushare_ds.get_north_money_holdings(
            self.TEST_SYMBOL,
            start_date=trading_date,
            end_date=trading_date
        )
        expected_cols = {"hold_shares", "hold_ratio", "hold_amount", "change_ratio"}
        if not df.empty:
            actual_cols = set(df.columns)
            missing = expected_cols - actual_cols
            extra = actual_cols - expected_cols
            if missing or extra:
                print(f"Column mismatch - Missing: {missing}, Extra: {extra}")
            assert not missing, f"Missing columns: {missing}"
        assert isinstance(df, pd.DataFrame)

    def test_margin_trading(self, tushare_ds, trading_date):
        """Test margin_trading table."""
        df = tushare_ds.get_margin_trading(
            self.TEST_SYMBOL,
            start_date=trading_date,
            end_date=trading_date
        )
        expected_cols = {"margin_balance", "margin_buy", "margin_repay",
                         "short_balance", "short_sell"}
        if not df.empty:
            actual_cols = set(df.columns)
            missing = expected_cols - actual_cols
            extra = actual_cols - expected_cols
            if missing or extra:
                print(f"Column mismatch - Missing: {missing}, Extra: {extra}")
            assert not missing, f"Missing columns: {missing}"
        assert isinstance(df, pd.DataFrame)

    def test_ah_premium(self, tushare_ds, trading_date):
        """Test ah_premium table."""
        df = tushare_ds.get_ah_premium(
            self.TEST_SYMBOL,
            start_date=trading_date,
            end_date=trading_date
        )
        expected_cols = {"a_price", "h_price", "exchange_rate", "premium_rate"}
        if not df.empty:
            actual_cols = set(df.columns)
            missing = expected_cols - actual_cols
            extra = actual_cols - expected_cols
            if missing or extra:
                print(f"Column mismatch - Missing: {missing}, Extra: {extra}")
            assert not missing, f"Missing columns: {missing}"
        assert isinstance(df, pd.DataFrame)
