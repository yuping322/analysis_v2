"""Test Group 7 Corporate Events Tables via Tushare DataSource."""

import pandas as pd
import pytest

from analysis_v2.core.schemas import get_table_schema


SYMBOL = "000001.SZ"
START_DATE = "20240901"
END_DATE = "20240930"


def _check_columns(df: pd.DataFrame, table_name: str, method_name: str):
    schema = get_table_schema(table_name)
    if schema is None:
        print(f"[WARN] No schema found for table: {table_name}")
        return

    expected_cols = set(schema.schema.keys())
    actual_cols = set(df.columns)

    missing = expected_cols - actual_cols
    extra = actual_cols - expected_cols

    if missing or extra:
        print(f"\n[{table_name}] Column mismatch:")
        print(f"  Method: {method_name}")
        print(f"  Missing from data: {missing}")
        print(f"  Extra in data: {extra}")
        print(f"  Expected cols ({len(expected_cols)}): {sorted(expected_cols)}")
        print(f"  Actual cols ({len(actual_cols)}): {sorted(actual_cols)}")
    else:
        print(f"[OK] {table_name}: columns match ({len(expected_cols)} cols)")


class TestGroup7CorporateEvents:
    def test_equity_pledge(self, tushare_ds):
        df = tushare_ds.get_equity_pledge(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "equity_pledge", "get_equity_pledge")

    def test_restricted_release(self, tushare_ds):
        df = tushare_ds.get_restricted_release(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "restricted_release", "get_restricted_release")

    def test_repurchase(self, tushare_ds):
        df = tushare_ds.get_repurchase_data(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "repurchase", "get_repurchase_data")

    def test_performance_forecast(self, tushare_ds):
        df = tushare_ds.get_performance_forecast(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "performance_forecast", "get_performance_forecast")

    def test_performance_express(self, tushare_ds):
        df = tushare_ds.get_performance_express(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "performance_express", "get_performance_express")

    def test_institutional_research(self, tushare_ds):
        df = tushare_ds.get_institutional_research(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "institutional_research", "get_institutional_research")

    def test_revenue_composition(self, tushare_ds):
        df = tushare_ds.get_revenue_composition(
            symbol=SYMBOL,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "revenue_composition", "get_revenue_composition")

    def test_audit_opinion(self, tushare_ds):
        df = tushare_ds.get_audit_opinion(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "audit_opinion", "get_audit_opinion")

    def test_disclosure_date(self, tushare_ds):
        df = tushare_ds.get_disclosure_date(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "disclosure_date", "get_disclosure_date")

    def test_management_holdings(self, tushare_ds):
        df = tushare_ds.get_management_holdings(
            symbol=SYMBOL,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "management_holdings", "get_management_holdings")

    def test_share_structure(self, tushare_ds):
        df = tushare_ds.get_share_structure(
            symbol=SYMBOL,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "share_structure", "get_share_structure")
