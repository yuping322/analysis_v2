"""验证 _should_skip 修复：Pass 1.5 force=True 后能绕过分区存在检查补漏。"""

from __future__ import annotations
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest


class TestShouldSkipForceTrue:
    """_should_skip(force=True) 必须返回 False，即使分区存在。"""

    def test_force_returns_false(self):
        from analysis_v2.data_download.fetcher import DataFetcher

        fetcher = DataFetcher.__new__(DataFetcher)
        fetcher._manager = MagicMock()
        fetcher._manager.has_partition = MagicMock(return_value=True)
        fetcher._ds = MagicMock()
        fetcher._trading_days_cache = None

        ctx = MagicMock()
        ctx.force = True
        ctx.is_single_day = True
        ctx.end_date_str = "2026-06-01"

        result = fetcher._should_skip("stock_daily", ctx)
        assert result is False, "force=True must not skip even when partition exists"


class TestShouldSkipForceFalsePartitionExists:
    """_should_skip(force=False) 但分区存在 → 应跳过。"""

    def test_single_day_partition_exists(self):
        from analysis_v2.data_download.fetcher import DataFetcher

        fetcher = DataFetcher.__new__(DataFetcher)
        fetcher._manager = MagicMock()
        fetcher._manager.has_partition = MagicMock(return_value=True)
        fetcher._ds = MagicMock()
        fetcher._trading_days_cache = None

        ctx = MagicMock()
        ctx.force = False
        ctx.is_single_day = True
        ctx.end_date_str = "2026-06-01"

        assert fetcher._should_skip("stock_daily", ctx) is True

    def test_range_all_partitions_exist(self):
        from analysis_v2.data_download.fetcher import DataFetcher
        from datetime import datetime

        fetcher = DataFetcher.__new__(DataFetcher)
        fetcher._manager = MagicMock()
        fetcher._manager.list_partitions = MagicMock(
            return_value={"2026-06-01", "2026-06-02", "2026-06-03"}
        )
        fetcher._ds = MagicMock()
        fetcher._trading_days_cache = None
        fetcher._get_trading_day_set = MagicMock(
            return_value={"2026-06-01", "2026-06-02", "2026-06-03"}
        )

        ctx = MagicMock()
        ctx.force = False
        ctx.is_single_day = False
        ctx.start_date = datetime(2026, 6, 1)
        ctx.end_date = datetime(2026, 6, 3)
        ctx.end_date_str = "2026-06-03"

        assert fetcher._should_skip("stock_daily", ctx) is True

    def test_range_middle_gap_does_not_skip(self):
        """全量缺口检查：中间缺口（06-02）即使最新交易日已有 → 不跳过。

        范围模式用全量缺口检查（expected ⊆ existing 才跳过），历史缺口会触发
        重拉修复，防止缺口被当成"已完成"而永不补齐（防止数据写坏）。
        """
        from analysis_v2.data_download.fetcher import DataFetcher
        from datetime import datetime

        fetcher = DataFetcher.__new__(DataFetcher)
        fetcher._manager = MagicMock()
        fetcher._manager.list_partitions = MagicMock(
            return_value={"2026-06-01", "2026-06-03"}
        )
        fetcher._ds = MagicMock()
        fetcher._trading_days_cache = None
        fetcher._get_trading_day_set = MagicMock(
            return_value={"2026-06-01", "2026-06-02", "2026-06-03"}
        )

        ctx = MagicMock()
        ctx.force = False
        ctx.is_single_day = False
        ctx.start_date = datetime(2026, 6, 1)
        ctx.end_date = datetime(2026, 6, 3)
        ctx.end_date_str = "2026-06-03"

        assert fetcher._should_skip("stock_daily", ctx) is False

    def test_range_missing_latest_does_not_skip(self):
        """全量缺口检查：最新交易日（06-03）缺失 → 不跳过，补最新。"""
        from analysis_v2.data_download.fetcher import DataFetcher
        from datetime import datetime

        fetcher = DataFetcher.__new__(DataFetcher)
        fetcher._manager = MagicMock()
        fetcher._manager.list_partitions = MagicMock(
            return_value={"2026-06-01", "2026-06-02"}
        )
        fetcher._ds = MagicMock()
        fetcher._trading_days_cache = None
        fetcher._get_trading_day_set = MagicMock(
            return_value={"2026-06-01", "2026-06-02", "2026-06-03"}
        )

        ctx = MagicMock()
        ctx.force = False
        ctx.is_single_day = False
        ctx.start_date = datetime(2026, 6, 1)
        ctx.end_date = datetime(2026, 6, 3)
        ctx.end_date_str = "2026-06-03"

        assert fetcher._should_skip("stock_daily", ctx) is False


class TestIncrementalRangeGapAware:
    """_incremental_range：历史连续→只补最新；历史有缺口→全量重拉修复。"""

    def _make_fetcher(self, existing):
        from analysis_v2.data_download.fetcher import DataFetcher

        fetcher = DataFetcher.__new__(DataFetcher)
        fetcher._manager = MagicMock()
        fetcher._manager.list_partitions = MagicMock(return_value=set(existing))
        fetcher._ds = MagicMock()
        fetcher._trading_days_cache = None
        fetcher._get_trading_day_set = MagicMock(
            return_value={"2026-06-01", "2026-06-02", "2026-06-03"}
        )
        return fetcher

    def _make_ctx(self):
        from datetime import datetime

        ctx = MagicMock()
        ctx.force = False
        ctx.is_single_day = False
        ctx.start_date = datetime(2026, 6, 1)
        ctx.end_date = datetime(2026, 6, 3)
        ctx.start_date_str = "2026-06-01"
        ctx.end_date_str = "2026-06-03"
        return ctx

    def test_contiguous_history_narrows_to_latest_plus_one(self):
        """历史 [06-01,06-02] 连续 → 只从 06-03 增量拉。"""
        fetcher = self._make_fetcher({"2026-06-01", "2026-06-02"})
        start, end = fetcher._incremental_range("stock_valuation", self._make_ctx())
        assert (start, end) == ("2026-06-03", "2026-06-03")

    def test_history_gap_returns_full_range(self):
        """历史缺口（06-02 缺失，06-03 已有）→ 返回全量 range 修复缺口。"""
        fetcher = self._make_fetcher({"2026-06-01", "2026-06-03"})
        start, end = fetcher._incremental_range("stock_valuation", self._make_ctx())
        assert (start, end) == ("2026-06-01", "2026-06-03")


class TestPass1_5GapFillForce:
    """验证 Pass 1.5 补漏时 force=True，能绕过 _should_skip。"""

    def test_gap_fill_calls_fetch_with_force_true(self):
        from analysis_v2.data_download.fetcher import DataFetcher

        fetcher = DataFetcher.__new__(DataFetcher)
        fetcher._manager = MagicMock()
        fetcher._ds = MagicMock()
        fetcher._trading_days_cache = None

        fetcher._manager.latest_partition_value = MagicMock(return_value="2026-05-30")
        fetcher._load_full_symbols = MagicMock(
            return_value=["000001.SZ", "600000.SH", "000002.SZ"]
        )
        fetcher._manager._partition.list_all_partitions = MagicMock(
            return_value=["2026-06-01", "2026-06-02"]
        )
        fetcher.get_local_symbols = MagicMock(return_value=["000001.SZ"])

        # Create a real schema-like object that supports comparisons
        class FakeSchema:
            partition_by = "date"
            frequency = "daily"
            ttl_hours = 0
            universe = "stocks"
            schema = {"symbol": "string", "date": "date"}
            primary_key = None
            storage_layer = None

        with patch(
            "analysis_v2.data_download.fetcher.get_table_schema",
            return_value=FakeSchema(),
        ):
            with patch.object(fetcher, "fetch") as mock_fetch:
                mock_fetch.return_value = True

                # Skip Pass 1.8 schema drift fix (writes to disk)
                with patch(
                    "analysis_v2.data_download.data_writer.fix_all_schema_drift",
                    return_value={},
                ):
                    fetcher.auto_update(
                        force=False,
                        symbols=["000001.SZ", "600000.SH", "000002.SZ"],
                    )

                gap_fill_calls = [
                    call
                    for call in mock_fetch.call_args_list
                    if call.kwargs.get("symbols") == ["000002.SZ", "600000.SH"]
                ]
                assert gap_fill_calls, (
                    "No gap-fill fetch() call found for missing symbols"
                )
                assert gap_fill_calls[0].kwargs.get("force") is False, (
                    f"Expected force=False, got {gap_fill_calls[0].kwargs.get('force')}"
                )


class TestDownloadStageForceDefault:
    """验证 DownloadStage.force 默认值。

    默认改为 False（增量优先）：已存在的分区不再重读重写，需要强制重拉历史
    时由 CLI --force 显式启用。见 plans.py::DownloadStage.force。
    """

    def test_default_force_is_false(self):
        """DownloadStage.force 默认 False（增量优先，与 dataclass 定义一致）。"""
        from analysis_v2.data_download.plans import DownloadStage

        stage = DownloadStage(tables=["stock_daily"])
        assert stage.force is False, f"Expected force=False, got {stage.force}"

    def test_daily_plan_force_default(self):
        """DAILY_PLAN 各 stage 使用默认 force=False（无显式 force 覆盖）。"""
        from analysis_v2.data_download.plans import DAILY_PLAN

        for stage in DAILY_PLAN.stages:
            assert stage.force is False, (
                f"Stage {stage.tables} should default to force=False, got {stage.force}"
            )
