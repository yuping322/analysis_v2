"""Test Group 9 Financial Tables via Tushare DataSource."""

import pandas as pd
import pytest

from analysis_v2.core.schemas import get_table_schema


SYMBOL = "000001.SZ"
START_DATE = "20240901"
END_DATE = "20241231"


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


class TestGroup9Financial:
    def test_finance_indicators(self, tushare_ds):
        df = tushare_ds.get_finance_indicators(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "finance_indicators", "get_finance_indicators")

    def test_financial_income(self, tushare_ds):
        df = tushare_ds.get_financial(
            symbol=SYMBOL,
            table="income",
            period="quarterly",
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "financial_income", "get_financial(income)")

    def test_financial_balance(self, tushare_ds):
        df = tushare_ds.get_financial(
            symbol=SYMBOL,
            table="balance",
            period="quarterly",
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "financial_balance", "get_financial(balance)")

    def test_financial_cashflow(self, tushare_ds):
        df = tushare_ds.get_financial(
            symbol=SYMBOL,
            table="cashflow",
            period="quarterly",
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "financial_cashflow", "get_financial(cashflow)")

    def test_shareholder(self, tushare_ds):
        df = tushare_ds.get_shareholder_data(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "shareholder", "get_shareholder_data")

    def test_analyst_forecast(self, tushare_ds):
        df = tushare_ds.get_analyst_forecast(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "analyst_forecast", "get_analyst_forecast")

    def test_goodwill(self, tushare_ds):
        df = tushare_ds.get_goodwill_data(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "goodwill", "get_goodwill_data")

    def test_top_shareholders(self, tushare_ds):
        df = tushare_ds.get_top_shareholders(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "top_shareholders", "get_top_shareholders")

    def test_top10_float_shareholders(self, tushare_ds):
        df = tushare_ds.get_top10_float_shareholders(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "top10_float_shareholders", "get_top10_float_shareholders")

    def test_institution_holdings(self, tushare_ds):
        df = tushare_ds.get_institution_holdings(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "institution_holdings", "get_institution_holdings")

    def test_shareholder_changes(self, tushare_ds):
        df = tushare_ds.get_shareholder_changes(
            symbol=SYMBOL,
            start_date=START_DATE,
            end_date=END_DATE,
        )
        assert isinstance(df, pd.DataFrame)
        if not df.empty:
            _check_columns(df, "shareholder_changes", "get_shareholder_changes")
