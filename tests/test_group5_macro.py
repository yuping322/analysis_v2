"""Test Group 5 Macro Tables via Tushare."""

from datetime import datetime, timedelta

import pytest

from analysis_v2.core.schemas import get_table_schema


TABLE_SCHEMAS = {
    "bond_yield": ["date", "yield_1y", "yield_5y", "yield_10y", "yield_30y"],
    "cpi_data": ["date", "cpi_yoy", "cpi_mom", "cpi_level"],
    "ppi_data": ["date", "ppi_yoy", "ppi_mom"],
    "pmi_index": ["date", "pmi_manufacturing", "pmi_non_manufacturing", "pmi_composite"],
    "gdp_data": ["date", "gdp", "gdp_yoy", "gdp_qoq"],
    "foreign_trade": ["date", "export_amount", "export_yoy", "import_amount", "import_yoy", "trade_balance"],
    "m2_supply": ["date", "m2", "m2_yoy", "m1", "m1_yoy", "m0"],
    "social_financing": ["date", "total_amount", "total_yoy", "new_rmb_loans"],
    "shibor_rate": ["date", "shibor_overnight", "shibor_1w", "shibor_2w", "shibor_1m", "shibor_3m", "shibor_6m", "shibor_9m", "shibor_1y"],
    "gold_price": ["date", "gold_price_usd", "gold_price_cny", "gold_change_pct"],
    "crude_oil": ["date", "crude_oil_price", "crude_oil_change_pct"],
    "currency_exchange_rate": ["date", "usd_cny", "eur_cny", "gbp_cny", "jpy_cny", "hkd_cny"],
    "macro_series": ["date", "indicator", "value"],
}

METHOD_MAP = {
    "bond_yield": "get_bond_yield",
    "cpi_data": "get_cpi_data",
    "ppi_data": "get_ppi_data",
    "pmi_index": "get_pmi_index",
    "gdp_data": "get_gdp",
    "foreign_trade": "get_foreign_trade",
    "m2_supply": "get_m2_supply",
    "social_financing": "get_social_financing",
    "shibor_rate": "get_shibor_rate",
    "gold_price": "get_gold_price",
    "crude_oil": "get_crude_oil",
    "currency_exchange_rate": "get_currency_exchange_rate",
    "macro_series": "get_macro_series",
}


class TestGroup5Macro:
    @pytest.fixture(autouse=True)
    def setup(self, tushare_ds):
        self.ds = tushare_ds
        end_date = datetime.now()
        start_date = end_date - timedelta(days=30)
        self.start_date = start_date.strftime("%Y%m%d")
        self.end_date = end_date.strftime("%Y%m%d")

    def _get_expected_columns(self, table_name):
        if table_name in TABLE_SCHEMAS:
            return TABLE_SCHEMAS[table_name]
        schema = get_table_schema(table_name)
        if schema is None:
            return []
        return list(schema.schema.keys())

    def _call_method(self, table_name):
        method_name = METHOD_MAP.get(table_name)
        if method_name is None:
            pytest.fail(f"No method mapping for {table_name}")

        method = getattr(self.ds, method_name, None)
        if method is None:
            pytest.fail(f"Method {method_name} not found on TushareDataSource")

        if table_name == "macro_series":
            return method(indicators=["cpi"], start_date=self.start_date, end_date=self.end_date)
        return method(start_date=self.start_date, end_date=self.end_date)

    @pytest.mark.parametrize("table_name", list(TABLE_SCHEMAS.keys()))
    def test_macro_table(self, table_name):
        df = self._call_method(table_name)

        assert not df.empty, f"{table_name}: DataFrame is empty"

        expected_cols = self._get_expected_columns(table_name)
        actual_cols = set(df.columns)
        expected_cols_set = set(expected_cols)

        missing = expected_cols_set - actual_cols
        extra = actual_cols - expected_cols_set

        if missing or extra:
            print(f"\n{table_name} column mismatch:")
            if missing:
                print(f"  Missing: {missing}")
            if extra:
                print(f"  Extra: {extra}")
            print(f"  Expected: {expected_cols}")
            print(f"  Actual: {list(df.columns)}")

        assert not missing, f"{table_name}: Missing columns {missing}"
