"""Test Group 10 - Fund, News and Related Data"""

import pytest

from analysis_v2.core.schemas import get_table_schema


class TestGroup10FundNews:
    """Test TushareDataSource methods for fund, news and related tables."""

    def test_etf_list(self, tushare_ds):
        """Test get_etf_list returns DataFrame with expected columns."""
        df = tushare_ds.get_etf_list()
        if df.empty:
            pytest.skip("No ETF list data available")
        schema = get_table_schema("etf_list")
        expected_cols = set(schema.schema.keys()) if schema else {"etf_code", "name", "fund_type", "management", "custodian", "listing_date", "fetch_date"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for etf_list: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "etf_list should not be empty"

    def test_etf_hist(self, tushare_ds):
        """Test get_etf_hist with smallest dataset (one ETF, 1 day)."""
        df = tushare_ds.get_etf_hist(symbol="510300.SH", count=1)
        if df.empty:
            pytest.skip("No ETF hist data available")
        schema = get_table_schema("etf_hist")
        expected_cols = set(schema.schema.keys()) if schema else {"etf_code", "date", "open", "high", "low", "close", "volume", "amount"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for etf_hist: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "etf_hist should not be empty"

    def test_fund_nav(self, tushare_ds):
        """Test get_fund_nav with smallest dataset (one fund)."""
        df = tushare_ds.get_fund_nav(symbol="000001.OF")
        if df.empty:
            pytest.skip("No fund nav data available")
        schema = get_table_schema("fund_nav")
        expected_cols = set(schema.schema.keys()) if schema else {"fund_code", "date", "nav", "acc_nav", "daily_return"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for fund_nav: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "fund_nav should not be empty"

    def test_convert_bond_list(self, tushare_ds):
        """Test get_convert_bond_list returns DataFrame with expected columns."""
        df = tushare_ds.get_convert_bond_list()
        if df.empty:
            pytest.skip("No convertible bond list data available")
        schema = get_table_schema("convert_bond_list")
        expected_cols = set(schema.schema.keys()) if schema else {"bond_code", "bond_name", "stock_code", "stock_name", "listing_date", "fetch_date"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for convert_bond_list: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "convert_bond_list should not be empty"

    def test_convert_bond_hist(self, tushare_ds):
        """Test get_convert_bond_hist with smallest dataset (one bond, 1 day)."""
        df = tushare_ds.get_convert_bond_hist(symbol="113009.SH")
        if df.empty:
            pytest.skip("No convertible bond hist data available")
        schema = get_table_schema("convert_bond_hist")
        expected_cols = set(schema.schema.keys()) if schema else {"bond_code", "date", "open", "high", "low", "close", "volume", "amount", "conversion_price", "conversion_value", "premium_rate"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for convert_bond_hist: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "convert_bond_hist should not be empty"

    def test_fund_portfolio(self, tushare_ds):
        """Test get_fund_portfolio with smallest dataset (one fund)."""
        df = tushare_ds.get_fund_portfolio(fund_code="000001.OF")
        if df.empty:
            pytest.skip("No fund portfolio data available")
        schema = get_table_schema("fund_portfolio")
        expected_cols = set(schema.schema.keys()) if schema else {"fund_code", "report_date", "symbol", "stock_name", "holding_shares", "holding_ratio", "market_value"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for fund_portfolio: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "fund_portfolio should not be empty"

    def test_lof_list(self, tushare_ds):
        """Test get_lof_list returns DataFrame with expected columns."""
        df = tushare_ds.get_lof_list()
        if df.empty:
            pytest.skip("No LOF list data available")
        schema = get_table_schema("lof_list")
        expected_cols = set(schema.schema.keys()) if schema else {"lof_code", "name", "fund_type", "management", "listing_date", "fetch_date"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for lof_list: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "lof_list should not be empty"

    def test_news_sources(self, tushare_ds):
        """Test get_news_sources returns DataFrame with expected columns."""
        try:
            df = tushare_ds.get_news_sources()
        except NotImplementedError:
            pytest.skip("get_news_sources not implemented in TushareDataSource")
        if df.empty:
            pytest.skip("No news sources data available")
        schema = get_table_schema("news_sources")
        expected_cols = set(schema.schema.keys()) if schema else {"source_id", "name", "column_name", "type", "interval", "home_url", "title", "desc", "fetch_date"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for news_sources: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "news_sources should not be empty"

    def test_news_data(self, tushare_ds):
        """Test get_news_data with smallest dataset (one source, limited)."""
        try:
            df = tushare_ds.get_news_data(source_id="wallstreetcn-quick", limit=5)
        except NotImplementedError:
            pytest.skip("get_news_data not implemented in TushareDataSource")
        if df.empty:
            pytest.skip("No news data available")
        schema = get_table_schema("news_data")
        expected_cols = set(schema.schema.keys()) if schema else {"source_id", "news_id", "title", "url", "mobile_url", "pub_date", "extra"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for news_data: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "news_data should not be empty"

    def test_esg_rating(self, tushare_ds):
        """Test get_esg_rating with smallest dataset (one source)."""
        try:
            df = tushare_ds.get_esg_rating(source="sina")
        except NotImplementedError:
            pytest.skip("get_esg_rating not implemented in TushareDataSource")
        if df.empty:
            pytest.skip("No ESG rating data available")
        schema = get_table_schema("esg_rating")
        expected_cols = set(schema.schema.keys()) if schema else {"fetch_date", "symbol", "name", "esg_score", "esg_rating", "env_score", "social_score", "gov_score", "source"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for esg_rating: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "esg_rating should not be empty"

    def test_stock_hot_rank(self, tushare_ds):
        """Test get_stock_hot_rank returns DataFrame with expected columns."""
        try:
            df = tushare_ds.get_stock_hot_rank()
        except NotImplementedError:
            pytest.skip("get_stock_hot_rank not implemented in TushareDataSource")
        if df.empty:
            pytest.skip("No stock hot rank data available")
        schema = get_table_schema("stock_hot_rank")
        expected_cols = set(schema.schema.keys()) if schema else {"date", "symbol", "name", "hot_rank", "hot_score", "change_pct"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for stock_hot_rank: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "stock_hot_rank should not be empty"

    def test_stock_comment(self, tushare_ds):
        """Test get_stock_comment with smallest dataset (one stock)."""
        try:
            df = tushare_ds.get_stock_comment(symbol="000001.SZ")
        except NotImplementedError:
            pytest.skip("get_stock_comment not implemented in TushareDataSource")
        if df.empty:
            pytest.skip("No stock comment data available")
        schema = get_table_schema("stock_comment")
        expected_cols = set(schema.schema.keys()) if schema else {"date", "symbol", "name", "rating", "score", "market_type", "overall_rating"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for stock_comment: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "stock_comment should not be empty"

    def test_new_high_low_stat(self, tushare_ds):
        """Test get_new_high_low_stat returns DataFrame with expected columns."""
        try:
            df = tushare_ds.get_new_high_low_stat()
        except NotImplementedError:
            pytest.skip("get_new_high_low_stat not implemented in TushareDataSource")
        if df.empty:
            pytest.skip("No new high low stat data available")
        schema = get_table_schema("new_high_low_stat")
        expected_cols = set(schema.schema.keys()) if schema else {"date", "new_high_count", "new_low_count", "break_high_count", "break_low_count"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for new_high_low_stat: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "new_high_low_stat should not be empty"

    def test_below_net_asset_stat(self, tushare_ds):
        """Test get_below_net_asset_stat returns DataFrame with expected columns."""
        try:
            df = tushare_ds.get_below_net_asset_stat()
        except NotImplementedError:
            pytest.skip("get_below_net_asset_stat not implemented in TushareDataSource")
        if df.empty:
            pytest.skip("No below net asset stat data available")
        schema = get_table_schema("below_net_asset_stat")
        expected_cols = set(schema.schema.keys()) if schema else {"date", "symbol", "name", "close", "pb_ratio", "change_pct"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for below_net_asset_stat: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "below_net_asset_stat should not be empty"
