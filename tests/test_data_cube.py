"""data_cube 辅助函数单元测试"""

from __future__ import annotations

import pandas as pd

from analysis_v2.factor_batch.data_cube import _merge_financial_tables, build_valuation_cube


def test_build_valuation_cube_reindex_and_ffill():
    class _DS:
        def get_valuation(self, _symbol, start_date=None, end_date=None):
            _ = start_date, end_date
            idx = pd.to_datetime(["2024-06-03", "2024-06-10"])
            return pd.DataFrame(
                {"pe_ratio": [20.0, 22.0], "pb_ratio": [2.0, 2.1]},
                index=idx,
            )

    trading = ["2024-06-04", "2024-06-05", "2024-06-11"]
    df = build_valuation_cube(
        symbols=["000001.SZ"],
        start_date="2024-06-01",
        end_date="2024-06-15",
        trading_dates=trading,
        data_source=_DS(),
    )
    assert not df.empty
    assert "pe_ratio" in df.columns
    assert df.loc[df["date"] == pd.Timestamp("2024-06-04"), "pe_ratio"].iloc[0] == 20.0
    assert df.loc[df["date"] == pd.Timestamp("2024-06-11"), "pe_ratio"].iloc[0] == 22.0


def test_merge_financial_uses_report_date_without_pub_date():
    df = pd.DataFrame({"report_date": ["2024-03-31"], "revenue": [1.0]})
    merged = _merge_financial_tables({"income": df}, None)
    assert merged is not None
    assert "income_revenue" in merged.columns


def test_merge_financial_prefixes_and_skips_empty():
    inc = pd.DataFrame({"pub_date": ["2024-03-31"], "revenue": [100.0]})
    cf = pd.DataFrame({"pub_date": ["2024-03-31"], "cfo": [10.0]})
    merged = _merge_financial_tables({"income": inc, "cashflow": cf}, None)
    assert merged is not None
    assert "income_revenue" in merged.columns
    assert "cf_cfo" in merged.columns


def test_merge_financial_respects_fields_filter():
    bal = pd.DataFrame({
        "pub_date": ["2024-03-31"],
        "total_assets": [1e9],
        "total_liab": [5e8],
    })
    merged = _merge_financial_tables({"balance": bal}, {"total_assets"})
    assert list(merged.columns) == ["total_assets"]
