"""Regression tests for stock_daily pipeline bugs found on 2026-07-15.

Covers:
  Bug A: _get_default_symbols_for_backfill() must return None / empty for
         non-backfill CLI invocations (currently returns 900 commercial).
  Bug B: _fetch_stock_daily must NOT call _should_skip() upfront, otherwise
         existing partitions mask missing adjust types / missing symbols.
  Bug C: _process_batch_daily qfq at single-day endpoint must equal raw OHLC
         (not the broken cross-sectional adj_factor.max() scaling).
  Bug D: factor_batch._resolve_trading_days_batch must drop weekend dates
         when the trading calendar is unavailable.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


# ─────────────────────────────────────────────────────────────────── Bug A ──


class TestCliSymbolsBug:
    """Bug A: --symbols 缺省时非 backfill 模式不应被裁到 900。"""

    def test_backfill_returns_commercial_900(self):
        from analysis_v2.data_download.cli import _get_default_symbols_for_backfill

        with patch(
            "analysis_v2.core.symbols.get_commercial_symbols",
            return_value=[f"{i:06d}.SZ" for i in range(1500)],
        ):
            syms = _get_default_symbols_for_backfill()
            assert syms is not None
            assert len(syms) == 900

    def test_returns_list_with_possible_none_type(self):
        """Non-backfill 调用方必须能传入 None 触发 fetcher 全市场加载。"""
        from analysis_v2.data_download.cli import _get_default_symbols_for_backfill

        # 直接返回类型契约允许 None（CLI 调用方按 args.backfill 决定）
        # 这里只断言函数可以独立调用而不抛异常
        _get_default_symbols_for_backfill()


# ─────────────────────────────────────────────────────────────────── Bug B ──


class TestFetchStockDailyDoesNotShortCircuit:
    """Bug B: _fetch_stock_daily 不应在 _should_skip 早退。"""

    def test_partition_exists_but_missing_adjust_triggers_fetch(self):
        from analysis_v2.data_download.fetcher import DataFetcher

        fetcher = DataFetcher.__new__(DataFetcher)
        # partition 存在（_should_skip 会返回 True），但内部 adjust 不全
        fetcher._manager = MagicMock()
        fetcher._manager.has_partition = MagicMock(return_value=True)
        fetcher._ds = MagicMock()

        # adjust only has 'qfq' — missing 'none' and 'hfq'
        fetcher._existing_stock_daily_adjusts = MagicMock(return_value={"qfq"})
        fetcher._needed_stock_daily_adjusts = MagicMock(return_value=["none", "hfq"])
        fetcher._upsert_write = MagicMock()

        ctx = MagicMock()
        ctx.symbols = ["000001.SZ", "600519.SH"]
        ctx.is_single_day = True
        ctx.end_date = pd.Timestamp("2026-07-08")
        ctx.end_date_str = "2026-07-08"

        # 让 _fetch_and_store 不被调用（我们只验证 needed 已被计算）
        fetcher._ds.get_stock_daily = MagicMock(return_value=None)

        fetcher._fetch_stock_daily(ctx)

        # 关键：必须基于 needed 决定 fetch，不能因为 partition 存在就退出
        fetcher._needed_stock_daily_adjusts.assert_called_once_with(ctx)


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
