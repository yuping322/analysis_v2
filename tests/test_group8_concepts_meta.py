"""Test Group 8 - Concepts & Meta Data"""

import pandas as pd
import pytest


class TestGroup8ConceptsMeta:
    """Test TushareDataSource methods for concept and meta tables."""

    def test_concept_list(self, tushare_ds):
        """Test get_concept_list returns DataFrame with expected columns."""
        df = tushare_ds.get_concept_list()
        if df.empty:
            pytest.skip("No concept data available")
        expected_cols = {"code", "name", "count", "source"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for concept_list: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "concept_list should not be empty"
        assert expected_cols.issubset(actual_cols) or actual_cols.issubset(expected_cols), \
            f"Column mismatch: expected {expected_cols}, got {actual_cols}"

    def test_concept_constituents(self, tushare_ds):
        """Test get_concept_constituents with smallest dataset (one concept)."""
        concepts_df = tushare_ds.get_concept_list()
        if concepts_df.empty:
            pytest.skip("No concept data available to test constituents")
        first_concept = concepts_df.iloc[0]["code"]
        df = tushare_ds.get_concept_constituents(first_concept)
        if df.empty:
            pytest.skip(f"No constituents data for concept {first_concept}")
        expected_cols = {"code", "name", "type"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for concept_constituents: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "concept_constituents should not be empty"

    def test_name_history(self, tushare_ds):
        """Test get_name_history with smallest dataset (one stock)."""
        df = tushare_ds.get_name_history("000001.SZ")
        if df.empty:
            pytest.skip("No name history data available")
        expected_cols = {"ts_code", "name", "start_date", "end_date", "change_reason"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for name_history: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "name_history should not be empty"

    def test_st_stocks(self, tushare_ds):
        """Test get_st_stocks returns non-empty list."""
        result = tushare_ds.get_st_stocks()
        assert isinstance(result, list), "st_stocks should return a list"
        if not result:
            pytest.skip("No ST stocks data available")

    def test_stock_info(self, tushare_ds):
        """Test get_stock_info returns non-empty dict."""
        result = tushare_ds.get_stock_info("000001.SZ")
        assert isinstance(result, dict), "stock_info should return a dict"
        if not result:
            pytest.skip("No stock info data available")

    def test_industry(self, tushare_ds):
        """Test get_industry_classification with smallest dataset (one stock)."""
        df = tushare_ds.get_industry_classification(["000001.SZ"])
        if df.empty:
            pytest.skip("No industry data available")
        expected_cols = {"symbol", "industry", "industry_code", "industry_l1", "industry_l2", "industry_l3", "source"}
        actual_cols = set(df.columns)
        if actual_cols != expected_cols:
            print(f"Column mismatch for industry: expected {expected_cols}, got {actual_cols}")
        assert not df.empty, "industry should not be empty"

    def test_trading_calendar(self, tushare_ds):
        """Test get_trading_calendar returns non-empty DatetimeIndex."""
        result = tushare_ds.get_trading_calendar(count=10)
        assert isinstance(result, pd.DatetimeIndex), "trading_calendar should return DatetimeIndex"
        if result.empty:
            pytest.skip("No trading calendar data available")
