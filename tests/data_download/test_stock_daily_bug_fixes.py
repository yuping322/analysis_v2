"""Regression tests for stock_daily pipeline bugs found on 2026-07-15.

Covers:
  Bug C: _process_batch_daily qfq at single-day endpoint must equal raw OHLC
         (not the broken cross-sectional adj_factor.max() scaling).
  Bug D: factor_batch._resolve_trading_days_batch must drop weekend dates
         when the trading calendar is unavailable.

P6-B1（2026-08-07）：原 Bug A（`data_download/cli.py::
_get_default_symbols_for_backfill`）/ Bug B（`DataFetcher._fetch_stock_daily`）
两组测试随 `data_download/cli.py`/`fetcher.py` 一起删除，见
docs/plans/data_v2_migration_plan_20260803.md P6-B1 执行记录。
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd


# ─────────────────────────────────────────────────────────────────── Bug C ──


class TestProcessBatchDailyQfqIdentity:
    """Bug C: 单日批次 qfq OHLC 必须等于 raw OHLC。"""

    def test_qfq_single_day_returns_raw_prices(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._pro = MagicMock()
        # adj_factor 必须不缺失，否则走 NaN 分支
        adj_df = pd.DataFrame(
            {
                "ts_code": ["000001.SZ", "600519.SH"],
                "adj_factor": [139.0, 835.0],
            }
        )
        adapter._pro.adj_factor = MagicMock(return_value=adj_df)
        adapter._normalize_date = MagicMock(return_value="20260708")

        raw = pd.DataFrame(
            {
                "ts_code": ["000001.SZ", "600519.SH"],
                "trade_date": ["20260708", "20260708"],
                "open": [10.44, 1188.77],
                "high": [10.63, 1199.30],
                "low": [10.34, 1180.10],
                "close": [10.60, 1199.30],
                "vol": [950760.0, 25776.0],
                "amount": [1007805.6, 3091315.7],
                "pct_chg": [0.0, 0.0],
            }
        )

        result = adapter._process_batch_daily(
            batch_df=raw,
            symbols=["000001.SZ", "600519.SH"],
            date="2026-07-08",
            adjust="qfq",
        )

        for sym, expected_close in [("000001.SZ", 10.60), ("600519.SH", 1199.30)]:
            df = result[sym]
            assert abs(df["close"].iloc[0] - expected_close) < 1e-6, (
                f"{sym} qfq close should equal raw close {expected_close}, "
                f"got {df['close'].iloc[0]}"
            )

    def test_hfq_multiplies_by_adj_factor(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._pro = MagicMock()
        adj_df = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"],
                "adj_factor": [200.0],
            }
        )
        adapter._pro.adj_factor = MagicMock(return_value=adj_df)
        adapter._normalize_date = MagicMock(return_value="20260708")

        raw = pd.DataFrame(
            {
                "ts_code": ["000001.SZ"],
                "trade_date": ["20260708"],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
                "vol": [1000.0],
                "amount": [1000.0],
                "pct_chg": [0.0],
            }
        )

        result = adapter._process_batch_daily(
            batch_df=raw,
            symbols=["000001.SZ"],
            date="2026-07-08",
            adjust="hfq",
        )

        df = result["000001.SZ"]
        # hfq = raw * adj_factor
        assert abs(df["close"].iloc[0] - 10.5 * 200.0) < 1e-6
        assert abs(df["open"].iloc[0] - 10.0 * 200.0) < 1e-6


# ─────────────────────────────────────────────────────────────────── Bug D ──


class TestResolveTradingDaysBatchFiltersWeekends:
    """Bug D: 因子流水线必须过滤周末/节假日。"""

    def test_drops_weekend_dates_when_calendar_empty(self):
        from analysis_v2.factor_batch.pipeline import _resolve_trading_days_batch

        with patch(
            "analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source"
        ) as mock_get:
            mock_ds = MagicMock()
            mock_ds.get_trading_calendar.return_value = []  # calendar unavailable
            mock_get.return_value = mock_ds

            dates = ["2026-07-06", "2026-07-07", "2026-07-11", "2026-07-12"]
            result = _resolve_trading_days_batch(dates)

        assert result == ["2026-07-06", "2026-07-07"]

    def test_drops_non_calendar_dates_when_calendar_present(self):
        from analysis_v2.factor_batch.pipeline import _resolve_trading_days_batch

        cal_dates = [pd.Timestamp(d) for d in ["2026-07-06", "2026-07-07", "2026-07-08"]]

        with patch(
            "analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source"
        ) as mock_get:
            mock_ds = MagicMock()
            mock_ds.get_trading_calendar.return_value = cal_dates
            mock_get.return_value = mock_ds

            dates = ["2026-07-06", "2026-07-07", "2026-07-11", "2026-07-12"]
            result = _resolve_trading_days_batch(dates)

        # 周末被丢弃（calendar 不包含 07-11/12）
        assert result == ["2026-07-06", "2026-07-07"]

    def test_returns_input_when_data_source_none(self):
        from analysis_v2.factor_batch.pipeline import _resolve_trading_days_batch

        with patch(
            "analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source"
        ) as mock_get:
            mock_get.return_value = None

            dates = ["2026-07-06", "2026-07-07", "2026-07-11"]
            result = _resolve_trading_days_batch(dates)

        # data source 不可用时，weekday 过滤是底线
        assert result == ["2026-07-06", "2026-07-07"]
