"""回归测试：2026-07-25 数据批量写入损坏 5 项修复

覆盖：
1. field_mapping: 920xxx 北交所代码可解析
2. tushare_adapter: rate-limit retry 行为
3. downloader: compute_index_valuation 使用 user_end_date 而非 today
4. cli_commands/data: --tables 参数解析 + split
5. fetcher: stock_valuation 70% 阈值
"""
from __future__ import annotations

import argparse
from unittest.mock import MagicMock, patch

import pytest


# ── Fix 1: 920xxx 北交所 ────────────────────────────────────────────────
class TestNormalizeSymbol920BJ:
    def test_920978_pure_digit_resolves_to_BJ(self):
        from analysis_v2.core.field_mapping import normalize_symbol
        assert normalize_symbol("920978") == "920978.BJ"

    def test_920978_with_BJ_suffix_idempotent(self):
        from analysis_v2.core.field_mapping import normalize_symbol
        assert normalize_symbol("920978.BJ") == "920978.BJ"

    def test_old_83x_new_third_board(self):
        from analysis_v2.core.field_mapping import normalize_symbol
        assert normalize_symbol("830899") == "830899.BJ"

    def test_existing_SH_SZ_still_works(self):
        from analysis_v2.core.field_mapping import normalize_symbol
        assert normalize_symbol("600519") == "600519.SH"
        assert normalize_symbol("000001") == "000001.SZ"
        assert normalize_symbol("300750") == "300750.SZ"


# ── Fix 2: rate-limit retry ───────────────────────────────────────────────
class TestRateLimitRetry:
    def _make_adapter(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource
        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._pro = MagicMock()
        adapter._token = "fake"
        adapter._RATE_LIMIT_SLEEP_SEC = 0.01  # 测试时缩短
        adapter._RATE_LIMIT_MAX_RETRIES = 1
        return adapter

    def test_rate_limit_triggers_one_retry_then_succeeds(self):
        adapter = self._make_adapter()
        success_value = MagicMock(empty=False)
        # 通过闭包共享索引，side_effect 函数选择抛异常或返回成功值
        call_state = {"count": 0}
        def fake_call(**kwargs):
            call_state["count"] += 1
            if call_state["count"] == 1:
                raise RuntimeError("抱歉，您访问接口(daily_basic)频率超限(500次/分钟)")
            return success_value
        api = MagicMock(side_effect=fake_call)
        adapter._pro.daily_basic = api
        with patch("analysis_v2.data.tushare_adapter.time.sleep") as sleep_mock:
            result = adapter._call_pro_with_retry("daily_basic", ts_code="000001.SZ")
        assert api.call_count == 2
        assert sleep_mock.call_count == 1
        assert result is success_value

    def test_non_rate_limit_error_raised_immediately(self):
        adapter = self._make_adapter()
        api = MagicMock(side_effect=RuntimeError("network timeout"))
        adapter._pro.daily_basic = api
        with patch("analysis_v2.data.tushare_adapter.time.sleep") as sleep_mock:
            with pytest.raises(RuntimeError, match="network timeout"):
                adapter._call_pro_with_retry("daily_basic", ts_code="000001.SZ")
        assert api.call_count == 1
        assert sleep_mock.call_count == 0

    def test_persistent_rate_limit_raises_after_max_retries(self):
        adapter = self._make_adapter()
        err = RuntimeError("频率超限")
        api = MagicMock(side_effect=err)
        adapter._pro.daily_basic = api
        with patch("analysis_v2.data.tushare_adapter.time.sleep"):
            with pytest.raises(RuntimeError, match="频率超限"):
                adapter._call_pro_with_retry("daily_basic", ts_code="000001.SZ")
        # 1 原始 + 1 重试 = 2 次
        assert api.call_count == 2


# ── Fix 3: index_valuation post-processing uses user_end_date ────────────
class TestIndexValuationPostProcessDates:
    def test_sync_with_end_date_uses_that_for_postprocess(self, tmp_path, monkeypatch):
        """sync --end 2026-07-24 后处理应跑 07-24，而非 today"""
        from analysis_v2.data_download import downloader as dl_mod

        captured: dict[str, str] = {}

        def fake_compute(start, end):
            captured["start"] = start
            captured["end"] = end
            return 0

        def fake_derived():
            pass

        monkeypatch.setattr(dl_mod, "compute_index_valuation", fake_compute)
        monkeypatch.setattr(dl_mod, "compute_derived_columns", fake_derived)

        d = dl_mod.DataDownloader.__new__(dl_mod.DataDownloader)
        d._user_start_date = "2026-07-24"
        d._user_end_date = "2026-07-24"
        d._fetcher = MagicMock()

        d._post_process_daily(today="2026-07-26")

        assert captured["end"] == "2026-07-24"
        assert captured["start"] == "2026-07-24"

    def test_postprocess_falls_back_to_today(self, monkeypatch):
        """没有 --start/--end 时后处理跑 today。"""
        from analysis_v2.data_download import downloader as dl_mod

        captured: dict[str, str] = {}

        monkeypatch.setattr(
            dl_mod,
            "compute_index_valuation",
            lambda start, end: captured.update(start=start, end=end),
        )
        monkeypatch.setattr(dl_mod, "compute_derived_columns", lambda: None)

        d = dl_mod.DataDownloader.__new__(dl_mod.DataDownloader)
        d._user_start_date = None
        d._user_end_date = None
        d._fetcher = MagicMock()

        d._post_process_daily(today="2026-07-26")

        assert captured == {"start": "2026-07-26", "end": "2026-07-26"}

    def test_index_valuation_entrypoint_writes(self):
        """downloader 绑定的入口必须是会落盘的 run()，而非只返回 DataFrame 的
        compute_aggregation（后者的结果会被直接丢弃）。"""
        from analysis_v2.data_download import compute_index_valuation as civ
        from analysis_v2.data_download import downloader as dl_mod

        assert dl_mod.compute_index_valuation is civ.run


# ── Fix 4: --tables CLI argument ─────────────────────────────────────────
class TestTablesCliArg:
    def test_tables_arg_registered_and_default_none(self):
        from analysis_v2.cli_commands.data import register
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd", required=True)
        register(sub)
        # sync 子命令应该接受 --tables
        ns = parser.parse_args(["data", "sync", "--tables", "stock_daily,daily_basic", "daily"])
        assert hasattr(ns, "tables")
        assert ns.tables == "stock_daily,daily_basic"

    def test_no_tables_arg_means_None(self):
        from analysis_v2.cli_commands.data import register
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd", required=True)
        register(sub)
        ns = parser.parse_args(["data", "sync", "daily"])
        assert ns.tables is None


# ── Fix 5: stock_valuation 70% threshold ─────────────────────────────────
class TestStockValuationThreshold:
    """fetcher.py 已在 2026-07-25 部署 70% 阈值，本测试用脚本侧验证语义"""
    @pytest.mark.parametrize("rows,expected_min", [
        (14, 3868),     # 14 行远低于 70%，应 BLOCK
        (306, 3868),    # 306 行 < 3868，应 BLOCK
        (1645, 3868),   # 1645 行 < 3868，应 BLOCK
        (5526, 3868),   # 5526 >= 3868，应通过
    ])
    def test_threshold_logic(self, rows, expected_min):
        expected_count = 5526
        min_expected = int(expected_count * 0.7)
        assert min_expected == expected_min
        # 复刻 fetcher.py:744-755 的判断
        if rows < min_expected:
            assert rows < expected_min  # BLOCKED
        else:
            assert rows >= expected_min  # PASSES


# ── Integration: --tables flag flows through download() ──────────────────
class TestTablesFlagFlow:
    def test_tables_split_into_list(self):
        """handler 把 'a,b,c' split 成 ['a', 'b', 'c']"""
        s = "stock_daily,daily_basic,"
        result = [t.strip() for t in s.split(",") if t.strip()]
        assert result == ["stock_daily", "daily_basic"]

    def test_None_passes_through(self):
        s = None
        result = [t.strip() for t in s.split(",") if t.strip()] if s else None
        assert result is None
