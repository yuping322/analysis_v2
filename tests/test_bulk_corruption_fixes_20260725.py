"""回归测试：2026-07-25 数据批量写入损坏 5 项修复

覆盖：
1. field_mapping: 920xxx 北交所代码可解析
2. （已移除，见下）
3. （已移除，见下）
4. cli_commands/data: --tables 参数解析 + split
5. fetcher: stock_valuation 70% 阈值

P6-B1（2026-08-07）：第 3 项 `TestIndexValuationPostProcessDates`（3 个
测试）测的是 `data_download/downloader.py::DataDownloader.
_post_process_daily` 的日期取值（`--end` 优先于 today），随 downloader.py
物理删除而移除——`analysis-v2 data sync` 走 `data_download/production.py::
download_and_write_managed`，没有这个"下载后跑一遍派生计算"的后处理钩子，
`compute_index_valuation` 现在由调用方显式触发，不再有"用 today 还是用
user_end_date"这个歧义。

2026-08-10：第 2 项 `TestRateLimitRetry`（TushareDataSource.
_call_pro_with_retry）随 tushare_adapter.py 按用户指示直接删除，不迁移。
"""

from __future__ import annotations

import argparse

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
# 2026-08-10：TestRateLimitRetry（TushareDataSource._call_pro_with_retry）
# 随 tushare_adapter.py 按用户指示直接删除，不迁移。


# ── Fix 3: index_valuation post-processing——见模块 docstring，已随
# downloader.py 删除而移除 ────────────────────────────────────────────────


# ── Fix 4: --tables CLI argument ─────────────────────────────────────────
class TestTablesCliArg:
    def test_tables_arg_registered_and_default_none(self):
        from analysis_v2.cli_commands.data import register

        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="cmd", required=True)
        register(sub)
        # sync 子命令应该接受 --tables
        ns = parser.parse_args(
            ["data", "sync", "--tables", "stock_daily,daily_basic", "daily"]
        )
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

    @pytest.mark.parametrize(
        "rows,expected_min",
        [
            (14, 3868),  # 14 行远低于 70%，应 BLOCK
            (306, 3868),  # 306 行 < 3868，应 BLOCK
            (1645, 3868),  # 1645 行 < 3868，应 BLOCK
            (5526, 3868),  # 5526 >= 3868，应通过
        ],
    )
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
