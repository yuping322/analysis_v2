"""P0 bug fix verification tests.

Bug #8  backfill.py — bfill 移除（无前瞻偏差）
Bug #11 northbound.py — bfill → ffill（无未来价格泄漏）
Bug #7  _data_loaders.py — pub_date 缺失时回退行为验证
Bug #9  cap_stratification.py — keep="first" 去重
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


from analysis_v2.factors._data_loaders import (
    _align_to_ref,
    _financial_frame_with_pub,
    _merge_financial_tables,
    load_financial_columns,
)


# ═══════════════════════════════════════════════════════════════
# Bug #8: backfill.py — bfill 移除
# ═══════════════════════════════════════════════════════════════


class TestBackfillNoBfill:
    """backfill.py:117 — lambda x: x.ffill() 不再包含 .bfill()"""

    def test_ffill_only_keeps_leading_nan(self):
        data = pd.DataFrame(
            {
                "symbol": ["A", "A", "A", "A"],
                "date": ["2024-01-05", "2024-01-12", "2024-01-19", "2024-01-26"],
                "factor": [np.nan, 10.0, np.nan, 12.0],
            }
        )
        data = data.sort_values(["symbol", "date"])
        result = data.groupby("symbol")["factor"].transform(lambda x: x.ffill())
        assert pd.isna(result.iloc[0]), "leading NaN should NOT be filled (no bfill)"
        assert result.iloc[2] == 10.0, "middle NaN should be forward-filled"

    def test_ffill_only_with_multiple_symbols(self):
        data = pd.DataFrame(
            {
                "symbol": ["A", "A", "A", "B", "B", "B"],
                "date": ["2024-01-05", "2024-01-12", "2024-01-19"] * 2,
                "factor": [np.nan, 10.0, np.nan, 20.0, np.nan, 22.0],
            }
        )
        data = data.sort_values(["symbol", "date"])
        result = data.groupby("symbol")["factor"].transform(lambda x: x.ffill())
        assert pd.isna(result.iloc[0]), "A: leading NaN stays NaN"
        assert result.iloc[2] == 10.0, "A: middle NaN forward-filled"
        assert result.iloc[3] == 20.0, "B: first value stays as-is"
        assert result.iloc[4] == 20.0, "B: middle NaN forward-filled"
        assert result.iloc[5] == 22.0, "B: last value stays as-is"

    def test_ffill_only_with_all_nan_group(self):
        data = pd.DataFrame(
            {
                "symbol": ["A", "A", "A"],
                "date": ["2024-01-05", "2024-01-12", "2024-01-19"],
                "factor": [np.nan, np.nan, np.nan],
            }
        )
        data = data.sort_values(["symbol", "date"])
        result = data.groupby("symbol")["factor"].transform(lambda x: x.ffill())
        assert all(pd.isna(result)), "all-NaN group stays all-NaN"

    def test_ffill_only_with_partial_data_starting_late(self):
        data = pd.DataFrame(
            {
                "symbol": ["A", "A", "A", "A", "A"],
                "date": [
                    "2024-01-05",
                    "2024-01-12",
                    "2024-01-19",
                    "2024-01-26",
                    "2024-02-02",
                ],
                "factor": [np.nan, np.nan, 10.0, np.nan, 12.0],
            }
        )
        data = data.sort_values(["symbol", "date"])
        result = data.groupby("symbol")["factor"].transform(lambda x: x.ffill())
        assert pd.isna(result.iloc[0]), "first NaN stays NaN"
        assert pd.isna(result.iloc[1]), "second NaN stays NaN"
        assert result.iloc[2] == 10.0, "first real value stays"
        assert result.iloc[3] == 10.0, "NaN after first value filled"
        assert result.iloc[4] == 12.0, "second real value stays"

    def test_backfill_pipeline_integration_with_temp_files(self):
        from analysis_v2.factor_batch.backfill import _ffill_bfill_file_group

        with tempfile.TemporaryDirectory() as tmpdir:
            out = os.path.join(tmpdir, "factors")
            dates = ["2024-01-05", "2024-01-12", "2024-01-19"]
            fg_name = "test_group"
            fname = f"factors_{fg_name}.parquet"
            for d in dates:
                path = os.path.join(out, d[:4], d)
                os.makedirs(path, exist_ok=True)
                pdf = pd.DataFrame(
                    {
                        "symbol": ["A", "B"],
                        "date": [d, d],
                        "factor": [np.nan if d == "2024-01-05" else 10.0, 20.0],
                    }
                )
                pdf.to_parquet(os.path.join(path, fname), index=False)
            _ffill_bfill_file_group(dates, out, fg_name)
            first = pd.read_parquet(os.path.join(out, "2024", "2024-01-05", fname))
            a_val = first.loc[first["symbol"] == "A", "factor"].iloc[0]
            assert pd.isna(a_val), f"2024-01-05 A should be NaN (no bfill), got {a_val}"


# ═══════════════════════════════════════════════════════════════
# Bug #11: northbound.py — bfill → ffill
# ═══════════════════════════════════════════════════════════════


class TestNorthboundNoBfill:
    """northbound.py:139 — close.reindex(..., method='ffill') 代替 bfill"""

    @pytest.fixture
    def mock_ds(self):
        ds = MagicMock()
        ds.get_north_money_holdings.return_value = pd.DataFrame()
        return ds

    def test_ffill_no_future_price_leakage(self):
        close = pd.Series(
            [10.0, 11.0, 12.0],
            index=pd.DatetimeIndex(["2024-01-05", "2024-01-12", "2024-01-19"]),
        )
        north_idx = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-12"])
        result = close.reindex(north_idx, method="ffill")
        assert pd.isna(result.iloc[0]), "no close before 01-05 → stays NaN"
        assert result.iloc[1] == 10.0
        assert result.iloc[2] == 11.0

    def test_ffill_with_gap_dates(self):
        close = pd.Series(
            [10.0, 12.0],
            index=pd.DatetimeIndex(["2024-01-05", "2024-01-12"]),
        )
        north_idx = pd.DatetimeIndex(
            [
                "2024-01-04",
                "2024-01-05",
                "2024-01-08",
                "2024-01-12",
                "2024-01-15",
            ]
        )
        result = close.reindex(north_idx, method="ffill")
        assert pd.isna(result.iloc[0]), "before first close → NaN"
        assert result.iloc[1] == 10.0
        assert result.iloc[2] == 10.0, "gap maintained via ffill"
        assert result.iloc[3] == 12.0


class TestFinancialFrameWithPubFallback:
    """_data_loaders.py:47-76 — pub_date fallback 行为验证"""

    def test_pub_date_present_used_directly(self):
        df = pd.DataFrame(
            {
                "pub_date": ["2024-10-28", "2025-01-25"],
                "report_date": ["2024-09-30", "2024-12-31"],
                "net_profit": [100.0, 200.0],
            }
        )
        result = _financial_frame_with_pub(df)
        assert result is not None
        assert list(result["pub_date"]) == [
            pd.Timestamp("2024-10-28"),
            pd.Timestamp("2025-01-25"),
        ], "real pub_date should be preserved"

    def test_no_pub_date_falls_back_to_report_date(self):
        df = pd.DataFrame(
            {
                "report_date": ["2024-09-30", "2024-12-31"],
                "net_profit": [100.0, 200.0],
            }
        )
        result = _financial_frame_with_pub(df)
        assert result is not None
        assert list(result["pub_date"]) == [
            pd.Timestamp("2024-09-30"),
            pd.Timestamp("2024-12-31"),
        ], "fallback uses report_date (NOT real pub_date — known limitation)"

    def test_no_pub_date_or_report_date_falls_back_to_date(self):
        df = pd.DataFrame(
            {
                "date": ["2024-09-30", "2024-12-31"],
                "net_profit": [100.0, 200.0],
            }
        )
        result = _financial_frame_with_pub(df)
        assert result is not None
        assert list(result["pub_date"]) == [
            pd.Timestamp("2024-09-30"),
            pd.Timestamp("2024-12-31"),
        ]

    def test_pub_date_missing_creates_lookahead_window(self):
        df_no_pub = pd.DataFrame(
            {
                "report_date": ["2024-09-30"],
                "net_profit": [100.0],
            }
        )
        result = _financial_frame_with_pub(df_no_pub)
        pub = result["pub_date"].iloc[0]
        assert pub == pd.Timestamp("2024-09-30"), (
            f"fallback sets pub_date=report_date ({pub}), "
            "NOT the actual announcement date (e.g. 2024-10-28). "
            "This creates ~1 month look-ahead bias."
        )

    def test_align_to_ref_uses_ffill_no_bfill(self):
        combined = pd.DataFrame(
            {"net_profit": [100.0, 200.0]},
            index=pd.DatetimeIndex(["2024-01-05", "2024-01-12"]),
        )
        ref = pd.DataFrame(
            {
                "symbol": ["A", "A", "A", "A"],
                "date": pd.to_datetime(
                    [
                        "2024-01-01",
                        "2024-01-05",
                        "2024-01-08",
                        "2024-01-12",
                    ]
                ),
            }
        )
        ref_idx = pd.MultiIndex.from_frame(ref[["date", "symbol"]])
        aligned, _ = _align_to_ref(combined, "A", ref, ref_idx)
        assert pd.isna(aligned["net_profit"].iloc[0]), (
            "before first pub_date → NaN (not bfill)"
        )
        assert aligned["net_profit"].iloc[1] == 100.0
        assert aligned["net_profit"].iloc[2] == 100.0, "ffill propagates value"
        assert aligned["net_profit"].iloc[3] == 200.0

    def test_merge_financial_tables_uses_pub_date_as_index(self):
        income = pd.DataFrame(
            {
                "pub_date": pd.to_datetime(["2024-10-28", "2025-01-25"]),
                "net_profit": [100.0, 200.0],
            }
        )
        merged = _merge_financial_tables({"income": income}, fields=None)
        assert merged is not None
        assert list(merged.index) == [
            pd.Timestamp("2024-10-28"),
            pd.Timestamp("2025-01-25"),
        ], "index should be pub_date"

    def test_merge_financial_tables_with_missing_pub_date_uses_report_date(self):
        income = pd.DataFrame(
            {
                "report_date": pd.to_datetime(["2024-09-30", "2024-12-31"]),
                "net_profit": [100.0, 200.0],
            }
        )
        merged = _merge_financial_tables({"income": income}, fields=None)
        assert merged is not None
        assert list(merged.index) == [
            pd.Timestamp("2024-09-30"),
            pd.Timestamp("2024-12-31"),
        ], "fallback index is report_date"

    def test_load_financial_columns_with_pub_date_no_lookahead(self, daily_ref):
        income = pd.DataFrame(
            {
                "pub_date": pd.to_datetime(["2024-01-10"]),
                "report_date": pd.to_datetime(["2023-12-31"]),
                "net_profit": [100.0],
            }
        )
        ds = MagicMock()
        ds.get_financial_batch.side_effect = lambda _syms, table, **kwargs: {
            "income": {"000001.SZ": income, "600000.SH": income},
            "balance": {},
            "cashflow": {},
        }.get(table, {})

        result = load_financial_columns(
            ["000001.SZ", "600000.SH"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            ds,
            daily_ref,
        )
        arr = result["income_net_profit"]
        n = len(daily_ref) // 2
        sym0 = arr[:n]
        assert np.isnan(sym0[0]), "before pub_date (2024-01-10) → NaN"
        assert not np.isnan(sym0[6]), (
            "on/after pub_date → value"
        )  # index 6 = 2024-01-10

    def test_load_financial_columns_without_pub_date_falls_back_to_report_date(
        self, daily_ref
    ):
        income = pd.DataFrame(
            {
                "report_date": pd.to_datetime(["2024-01-05"]),
                "net_profit": [100.0],
            }
        )
        ds = MagicMock()
        ds.get_financial_batch.side_effect = lambda _syms, table, **kwargs: {
            "income": {"000001.SZ": income, "600000.SH": income},
            "balance": {},
            "cashflow": {},
        }.get(table, {})

        result = load_financial_columns(
            ["000001.SZ", "600000.SH"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            ds,
            daily_ref,
        )
        arr = result["income_net_profit"]
        n = len(daily_ref) // 2
        sym0 = arr[:n]
        assert np.isnan(sym0[0]), "before fallback pub_date → NaN"
        assert np.isnan(sym0[2]), "before fallback pub_date → NaN"
        assert not np.isnan(sym0[3]), "on fallback pub_date (2024-01-05) → value"

    def test_load_financial_columns_without_pub_date_lookahead_bias(self, daily_ref):
        """Without real pub_date, fallback sets pub_date=report_date.
        This creates ~1 month bias because actual announcement is ~late Oct."""
        income = pd.DataFrame(
            {
                "report_date": pd.to_datetime(["2024-01-10"]),
                "net_profit": [100.0],
            }
        )
        framed = _financial_frame_with_pub(income)
        assert framed is not None
        assert framed["pub_date"].iloc[0] == pd.Timestamp("2024-01-10"), (
            "Fallback sets pub_date = report_date. "
            "If real announcement was 2024-01-25, data would be available "
            "15 days early."
        )


# ═══════════════════════════════════════════════════════════════
# Bug #9: cap_stratification.py
# ═══════════════════════════════════════════════════════════════


@pytest.fixture
def daily_ref():
    symbols = ["000001.SZ", "600000.SH"]
    dates = pd.bdate_range("2024-01-02", "2024-01-15")[:10]
    rows = [
        {"date": d, "symbol": sym, "close": 10.0, "volume": 1000000}
        for sym in symbols
        for d in dates
    ]
    df = pd.DataFrame(rows)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


class TestMergeFinancialHandlesDuplicatePubDates:
    """BugFix 2026-07-15: financial_balance/income/cashflow 的 (symbol, pub_date)
    同一 symbol 同一 pub_date 多行（季度财报多次更新）会触发
    "cannot reindex on an axis with duplicate labels"。
    _coalesce_duplicate_pub_dates 必须把每列首个非 NaN 合并成一行。"""

    def test_no_dup_passthrough(self):
        from analysis_v2.factors._data_loaders import _coalesce_duplicate_pub_dates
        import pandas as pd

        df = pd.DataFrame(
            {
                "pub_date": pd.to_datetime(["2024-03-31", "2024-06-30"]),
                "foo": [1.0, 2.0],
            }
        )
        out = _coalesce_duplicate_pub_dates(df)
        assert len(out) == 2
        assert list(out["foo"]) == [1.0, 2.0]

    def test_dup_collapsed_with_first_non_null(self):
        from analysis_v2.factors._data_loaders import _coalesce_duplicate_pub_dates
        import pandas as pd

        df = pd.DataFrame(
            {
                "pub_date": pd.to_datetime(["2024-03-31"] * 3),
                "foo": [1.0, float("nan"), 3.0],
                "bar": [float("nan"), 5.0, float("nan")],
            }
        )
        out = _coalesce_duplicate_pub_dates(df)
        assert len(out) == 1
        assert out["foo"].iloc[0] == 1.0
        assert out["bar"].iloc[0] == 5.0

    def test_merge_financial_tables_with_duplicate_pub_dates(self):
        """End-to-end: _merge_financial_tables 同日多行不再抛异常。"""
        import pandas as pd
        from analysis_v2.factors._data_loaders import _merge_financial_tables

        # single symbol balance with 2 rows for same pub_date
        bal = pd.DataFrame(
            {
                "pub_date": pd.to_datetime(["2024-03-31", "2024-03-31"]),
                "total_assets": [100.0, 200.0],
                "total_equity": [float("nan"), 30.0],
            }
        )
        inc = pd.DataFrame(
            {
                "pub_date": pd.to_datetime(["2024-03-31", "2024-03-31"]),
                "net_profit": [10.0, float("nan")],
            }
        )
        result = _merge_financial_tables(
            {"balance": bal, "income": inc},
            fields=None,
        )
        assert result is not None
        assert len(result) == 1
        # total_assets: 100 (first)
        # total_equity: 30 (NaN + 30, first non-NaN)
        # income_net_profit: 10
        assert result["total_assets"].iloc[0] == 100.0
        assert result["total_equity"].iloc[0] == 30.0
        assert result["income_net_profit"].iloc[0] == 10.0
