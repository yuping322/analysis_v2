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


# 2026-08-10：Bug C（TestProcessBatchDailyQfqIdentity，
# TushareDataSource._process_batch_daily）随 tushare_adapter.py 按用户
# 指示直接删除，不迁移。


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
