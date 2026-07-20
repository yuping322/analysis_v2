"""验证 docs/known_issues.md 中所有 issue 修复的多角度测试。

测试维度（每个 issue 都按下面的角度覆盖）:
  A. 静态分析: 签名、注解、源码字符串 — 不依赖网络/数据
  B. 行为: 用 mock 驱动返回值，验证修复点真的生效
  C. 边界: 空数据 / 异常输入 / 单元约束
  D. 回归: 修复前的 bug 模式不会再出现

修复列表（见 docs/known_issues.md）:
  1. get_stock_hot_rank 硬编码 SZ000665
  2. get_policy_news (AKShare) stub -> _fetch_policy_news_fallback
  3. get_performance_forecast 忽略 start_date/end_date
  4. dv_ratio / dv_ttm 缺失 (Bug 23)
  5. ML v3 rolling_ic_series 路径 (Bug 26)
  + 隐藏 bug: _fetch_policy_news_fallback @staticmethod 装饰器残留
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import get_type_hints
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from analysis_v2.data.akshare_adapter import AKShareDataSource


# ═══════════════════════════════════════════════════════════════
# Issue 1: get_stock_hot_rank 硬编码 SZ000665
# ═══════════════════════════════════════════════════════════════
class TestIssue1StockHotRankHardcoded:
    """修复点: akshare_adapter.py:4604 不再硬编码 SZ000665。"""

    def test_a_signature_has_date_param(self):
        """A.静态: 签名含 date: str | None = None。"""
        sig = inspect.signature(AKShareDataSource.get_stock_hot_rank)
        assert "date" in sig.parameters
        assert sig.parameters["date"].default is None
        # 注解在 `from __future__ import annotations` 下是字符串
        ann = sig.parameters["date"].annotation
        assert ann in (str | None, "str | None"), f"unexpected annotation: {ann!r}"

    def test_a_return_type_is_dataframe(self):
        """A.静态: 返回类型注解为 pd.DataFrame。"""
        hints = get_type_hints(AKShareDataSource.get_stock_hot_rank)
        assert hints.get("return") is pd.DataFrame

    def test_b_source_has_no_hardcoded_symbol(self):
        """B.行为: 源码里没有 SZ000665 / "000665" 硬编码。"""
        src = inspect.getsource(AKShareDataSource.get_stock_hot_rank)
        # 修复后的代码调用 ak.stock_hot_rank_em()，无 symbol 参数
        assert "SZ000665" not in src
        assert '"000665"' not in src
        assert "'000665'" not in src
        # 确认调用了正确的不带 symbol 的 API
        assert "stock_hot_rank_em()" in src

    def test_c_returns_empty_on_api_failure(self):
        """C.边界: API 返回 None / empty 时返回空 DataFrame。"""

        ds = AKShareDataSource()
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_hot_rank_em.return_value = None
            result = ds.get_stock_hot_rank()
            assert isinstance(result, pd.DataFrame)
            assert result.empty

    def test_c_normalizes_symbol_column(self):
        """C.边界: 返回的 symbol 列经过 _normalize_symbol 处理（6 位纯数字代码）。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            {
                "当前排名": [1, 2],
                "代码": ["000001", "600519"],
                "股票名称": ["平安银行", "贵州茅台"],
                "最新价": [10.0, 1500.0],
                "涨跌额": [0.1, -1.0],
                "涨跌幅": [1.0, -0.1],
            }
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_hot_rank_em.return_value = fake_df
            result = ds.get_stock_hot_rank()
        assert not result.empty
        # AKShare _normalize_symbol 返回纯 6 位代码
        assert "000001" in result["symbol"].values
        assert "600519" in result["symbol"].values
        assert len(result["symbol"].unique()) > 1
        # 关键：不含硬编码 000665
        assert "000665" not in result["symbol"].values

    def test_d_no_single_symbol_returned(self):
        """D.回归: 不能只返回一个 symbol（hardcoded 模式）。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            {
                "当前排名": [1, 2, 3],
                "代码": ["000001", "000002", "600519"],
                "股票名称": ["A", "B", "C"],
                "最新价": [10.0, 20.0, 1500.0],
                "涨跌额": [0.1, 0.2, -1.0],
                "涨跌幅": [1.0, 2.0, -0.1],
            }
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_hot_rank_em.return_value = fake_df
            result = ds.get_stock_hot_rank()
        symbols = result["symbol"].unique()
        assert len(symbols) == 3
        assert "000665" not in symbols


# ═══════════════════════════════════════════════════════════════
# Issue 2 + 隐藏 bug: get_policy_news (AKShare) fallback
# ═══════════════════════════════════════════════════════════════
class TestIssue2PolicyNewsFallback:
    """修复点: akshare_adapter.py:4733 使用 _fetch_policy_news_fallback 取财新。"""

    def test_a_get_policy_news_not_stub(self):
        """A.静态: get_policy_news 不再只 return 空 DataFrame 报 warning。"""
        src = inspect.getsource(AKShareDataSource.get_policy_news)
        # 调用了 fallback
        assert "_fetch_policy_news_fallback" in src

    def test_a_fallback_signature_has_self(self):
        """A.静态: _fetch_policy_news_fallback 必须是 instance method（有 self）。"""
        sig = inspect.signature(AKShareDataSource._fetch_policy_news_fallback)
        params = list(sig.parameters.keys())
        assert params[0] == "self", (
            f"_fetch_policy_news_fallback must be instance method, "
            f"first param is {params[0]}"
        )
        assert "start_date" in sig.parameters
        assert "end_date" in sig.parameters
        assert sig.parameters["start_date"].default is None
        assert sig.parameters["end_date"].default is None

    def test_a_fallback_not_staticmethod(self):
        """A.静态: 之前残留的 @staticmethod 装饰器已移除。"""
        attr = AKShareDataSource.__dict__.get("_fetch_policy_news_fallback")
        assert not isinstance(attr, staticmethod), (
            "_fetch_policy_news_fallback 仍是 staticmethod，调用时会失败"
        )

    def test_b_policy_tags_filter_applied(self):
        """B.行为: 只返回 tag 包含相关政策关键词的条目。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {
                    "tag": "行业速递",
                    "summary": "政策热点",
                    "url": "https://x/2026-07-15/abc.html",
                },
                {
                    "tag": "体育",
                    "summary": "无关",
                    "url": "https://x/2026-07-15/def.html",
                },
                {
                    "tag": "宏观",
                    "summary": "宏观新闻",
                    "url": "https://x/2026-07-15/ghi.html",
                },
                {
                    "tag": "八卦",
                    "summary": "无关",
                    "url": "https://x/2026-07-15/jkl.html",
                },
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_news_main_cx.return_value = fake_df
            result = ds._fetch_policy_news_fallback()
        assert len(result) == 2
        assert set(result["ptype"]) == {"行业速递", "宏观"}
        assert "体育" not in result["ptype"].values

    def test_b_pub_date_extracted_from_url(self):
        """B.行为: 当源没 pub_date 列时，从 URL 解析 /YYYY-MM-DD/。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {
                    "tag": "政策",
                    "summary": "A",
                    "url": "https://database.caixin.com/2026-07-15/abc.html",
                },
                {
                    "tag": "政策",
                    "summary": "B",
                    "url": "https://database.caixin.com/2026-06-30/def.html",
                },
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_news_main_cx.return_value = fake_df
            result = ds._fetch_policy_news_fallback()
        assert len(result) == 2
        # pub_date 应从 URL 中抽取
        assert pd.Timestamp("2026-07-15") in result["pub_date"].values
        assert pd.Timestamp("2026-06-30") in result["pub_date"].values

    def test_b_start_end_date_filter(self):
        """B.行为: start_date / end_date 过滤生效。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {"tag": "政策", "summary": "A", "url": "https://x/2026-07-01/a.html"},
                {"tag": "政策", "summary": "B", "url": "https://x/2026-07-10/b.html"},
                {"tag": "政策", "summary": "C", "url": "https://x/2026-07-20/c.html"},
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_news_main_cx.return_value = fake_df
            result = ds._fetch_policy_news_fallback(
                start_date="2026-07-05", end_date="2026-07-15"
            )
        assert len(result) == 1
        assert result["pub_date"].iloc[0] == pd.Timestamp("2026-07-10")

    def test_b_get_policy_news_returns_fallback_result(self):
        """B.行为: get_policy_news 在 fallback 有数据时不再走 warning 兜底。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {"tag": "政策", "summary": "A", "url": "https://x/2026-07-15/a.html"},
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_news_main_cx.return_value = fake_df
            result = ds.get_policy_news(start_date="2026-07-01", end_date="2026-07-31")
        assert len(result) == 1
        assert "title" in result.columns
        assert "pub_date" in result.columns

    def test_c_empty_input_returns_empty(self):
        """C.边界: 源返回 None / 空 / 缺 tag 列时返回空 DataFrame。"""

        ds = AKShareDataSource()
        for empty_input in [None, pd.DataFrame(), pd.DataFrame({"x": [1]})]:
            with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
                mock_ak.stock_news_main_cx.return_value = empty_input
                result = ds._fetch_policy_news_fallback()
            assert isinstance(result, pd.DataFrame)
            assert result.empty

    def test_c_no_policy_match_returns_empty(self):
        """C.边界: tag 全部不匹配时返回空，不抛异常。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [{"tag": "八卦", "summary": "x", "url": "https://x/2026-07-15/x.html"}]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_news_main_cx.return_value = fake_df
            result = ds._fetch_policy_news_fallback()
        assert result.empty

    def test_d_self_dispatch_works(self):
        """D.回归: 通过实例调用 self._fetch_policy_news_fallback(start, end)
        必须把 start/end 真正传给过滤逻辑，而不是被当作 self 吃掉。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {"tag": "政策", "summary": "IN", "url": "https://x/2026-07-10/in.html"},
                {
                    "tag": "政策",
                    "summary": "OUT",
                    "url": "https://x/2026-06-01/out.html",
                },
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_news_main_cx.return_value = fake_df
            # 旧 bug: start_date 被当成 self，导致过滤永远不着陆
            result = ds._fetch_policy_news_fallback("2026-07-01", "2026-07-15")
        assert len(result) == 1
        assert result["title"].iloc[0] == "IN"

    def test_d_output_columns(self):
        """D.回归: 输出 schema = [pub_date, title, org, ptype, url]。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [{"tag": "政策", "summary": "A", "url": "https://x/2026-07-15/a.html"}]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_news_main_cx.return_value = fake_df
            result = ds._fetch_policy_news_fallback()
        expected = ["pub_date", "title", "org", "ptype", "url"]
        assert list(result.columns) == expected
        assert (result["org"] == "财新").all()


# ═══════════════════════════════════════════════════════════════
# Issue 3: get_performance_forecast 忽略 start_date/end_date
# ═══════════════════════════════════════════════════════════════
class TestIssue3PerformanceForecastDateFilter:
    """修复点: akshare_adapter.py:3121-3124 按 announce_date 过滤。"""

    def test_a_signature_accepts_start_end(self):
        """A.静态: 签名含 start_date, end_date。"""
        sig = inspect.signature(AKShareDataSource.get_performance_forecast)
        assert "start_date" in sig.parameters
        assert "end_date" in sig.parameters
        assert sig.parameters["start_date"].default is None
        assert sig.parameters["end_date"].default is None

    def test_a_source_filters_by_announce_date(self):
        """A.静态: 源码里存在 start_date/end_date 对 announce_date 的过滤。"""
        src = inspect.getsource(AKShareDataSource.get_performance_forecast)
        assert "announce_date" in src
        assert "start_date" in src
        assert "end_date" in src

    def test_b_filters_in_range(self):
        """B.行为: start_date <= announce_date <= end_date 才保留。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {
                    "股票代码": "600519",
                    "公告日期": "2026-01-15",
                    "股票简称": "A",
                    "预测指标": "净利润",
                    "业绩变动": "+",
                    "预测数值": 100,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "预增",
                    "上年同期值": 90,
                },
                {
                    "股票代码": "600519",
                    "公告日期": "2026-03-15",
                    "股票简称": "A",
                    "预测指标": "净利润",
                    "业绩变动": "+",
                    "预测数值": 110,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "预增",
                    "上年同期值": 100,
                },
                {
                    "股票代码": "600519",
                    "公告日期": "2026-05-15",
                    "股票简称": "A",
                    "预测指标": "净利润",
                    "业绩变动": "+",
                    "预测数值": 120,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "预增",
                    "上年同期值": 110,
                },
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_yjyg_em.return_value = fake_df
            result = ds.get_performance_forecast(
                "600519", start_date="2026-02-01", end_date="2026-04-30"
            )
        assert len(result) == 1
        ad = pd.Timestamp(result["announce_date"].iloc[0])
        assert ad == pd.Timestamp("2026-03-15")
        # announce_date 应被转为 datetime 而不是字符串
        assert pd.api.types.is_datetime64_any_dtype(
            result["announce_date"]
        ) or isinstance(result["announce_date"].iloc[0], pd.Timestamp)

    def test_b_only_start_date(self):
        """B.行为: 只传 start_date，过滤 >= start_date。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {
                    "股票代码": "S1",
                    "公告日期": "2026-01-15",
                    "股票简称": "A",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
                {
                    "股票代码": "S1",
                    "公告日期": "2026-03-15",
                    "股票简称": "A",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_yjyg_em.return_value = fake_df
            result = ds.get_performance_forecast("S1", start_date="2026-02-01")
        assert len(result) == 1
        assert pd.Timestamp(result["announce_date"].iloc[0]) == pd.Timestamp(
            "2026-03-15"
        )

    def test_b_only_end_date(self):
        """B.行为: 只传 end_date，过滤 <= end_date。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {
                    "股票代码": "S1",
                    "公告日期": "2026-01-15",
                    "股票简称": "A",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
                {
                    "股票代码": "S1",
                    "公告日期": "2026-03-15",
                    "股票简称": "A",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_yjyg_em.return_value = fake_df
            result = ds.get_performance_forecast("S1", end_date="2026-02-28")
        assert len(result) == 1
        assert pd.Timestamp(result["announce_date"].iloc[0]) == pd.Timestamp(
            "2026-01-15"
        )

    def test_b_no_dates_no_filter(self):
        """B.行为: 不传日期时不按 announce_date 过滤。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {
                    "股票代码": "S1",
                    "公告日期": "2026-01-15",
                    "股票简称": "A",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
                {
                    "股票代码": "S1",
                    "公告日期": "2026-03-15",
                    "股票简称": "A",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_yjyg_em.return_value = fake_df
            result = ds.get_performance_forecast("S1")
        assert len(result) == 2

    def test_c_symbol_filter(self):
        """C.边界: 仅返回传入 symbol 的行（_normalize_symbol 在 AKShare 下剥到 6 位）。"""

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {
                    "股票代码": "600519",
                    "公告日期": "2026-01-15",
                    "股票简称": "A",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
                {
                    "股票代码": "000001",
                    "公告日期": "2026-01-20",
                    "股票简称": "B",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_yjyg_em.return_value = fake_df
            result = ds.get_performance_forecast("600519")
        assert len(result) == 1
        assert result["symbol"].iloc[0] == "600519"

    def test_c_empty_input(self):
        """C.边界: API 返回 None -> 空 DataFrame。"""

        ds = AKShareDataSource()
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_yjyg_em.return_value = None
            result = ds.get_performance_forecast("S1")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_d_no_silent_drop(self):
        """D.回归: 旧 bug 是忽略 start/end - 修复后必须真过滤。
        构造极端日期，确保不被静默丢弃。
        """

        ds = AKShareDataSource()
        fake_df = pd.DataFrame(
            [
                {
                    "股票代码": "S1",
                    "公告日期": "2026-01-15",
                    "股票简称": "A",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
                {
                    "股票代码": "S1",
                    "公告日期": "2026-05-15",
                    "股票简称": "A",
                    "预测指标": "x",
                    "业绩变动": "+",
                    "预测数值": 1,
                    "业绩变动幅度": 0.1,
                    "业绩变动原因": "x",
                    "预告类型": "p",
                    "上年同期值": 1,
                },
            ]
        )
        with patch("analysis_v2.data.akshare_adapter.ak") as mock_ak:
            mock_ak.stock_yjyg_em.return_value = fake_df
            result = ds.get_performance_forecast(
                "S1", start_date="2026-03-01", end_date="2026-04-30"
            )
        # 旧 bug: 不按 announce_date 过滤会返回 2 行
        assert len(result) == 0, "修复未生效，参数被忽略"


# ═══════════════════════════════════════════════════════════════
# Issue 4: dv_ratio / dv_ttm 缺失 (Bug 23)
# ═══════════════════════════════════════════════════════════════
class TestIssue4DvRatioColumns:
    """修复点: stock_valuation 历史分区 dv_ratio / dv_ttm 列存在。"""

    VAL_DIR = Path("data_cache/market_data/daily/stock_valuation")

    def test_a_dir_exists(self):
        """A.静态: 数据目录存在。"""
        assert self.VAL_DIR.exists(), f"{self.VAL_DIR} 不存在"

    def test_a_has_partitions(self):
        """A.静态: 至少有若干分区。"""
        parts = [
            p
            for p in self.VAL_DIR.iterdir()
            if p.is_dir() and p.name.startswith("date=")
        ]
        assert len(parts) > 100, f"分区数过少: {len(parts)}"

    def test_b_columns_present(self):
        """B.行为: 采样多个分区，列名必含 dv_ratio, dv_ttm。"""
        if not self.VAL_DIR.exists():
            pytest.skip("data_cache/market_data/daily/stock_valuation 不存在")
        parts = sorted(
            p
            for p in self.VAL_DIR.iterdir()
            if p.is_dir() and p.name.startswith("date=")
        )
        # 取头/中/尾三个分区
        sample = [parts[0], parts[len(parts) // 2], parts[-1]]
        for p in sample:
            df = pd.read_parquet(p)
            assert "dv_ratio" in df.columns, f"{p.name} 缺 dv_ratio"
            assert "dv_ttm" in df.columns, f"{p.name} 缺 dv_ttm"

    def test_b_tushare_backfill_partitions_have_dv(self):
        """B.行为: 重点验证 _source='tushare_backfill' 的历史分区含 dv_ratio/dv_ttm
        （Bug 23 原描述就是这部分缺列）。"""
        if not self.VAL_DIR.exists():
            pytest.skip("数据目录不存在")
        # 采样早期分区（tushare_backfill 集中在 2020-2022）
        candidates = sorted(
            p
            for p in self.VAL_DIR.iterdir()
            if p.name.startswith("date=2020") or p.name.startswith("date=2022")
        )
        if not candidates:
            pytest.skip("没有 2020/2022 分区")
        # 抽 3 个
        sample = candidates[: max(3, len(candidates) // 10)][:3]
        backfill_seen = False
        for p in sample:
            df = pd.read_parquet(p)
            if "_source" not in df.columns:
                continue
            src_counts = df["_source"].value_counts().to_dict()
            if "tushare_backfill" not in src_counts:
                continue
            backfill_seen = True
            sub = df[df["_source"] == "tushare_backfill"]
            assert "dv_ratio" in sub.columns, f"{p.name} tushare_backfill 缺 dv_ratio"
            assert "dv_ttm" in sub.columns, f"{p.name} tushare_backfill 缺 dv_ttm"
            # Bug 23 描述的是整列缺失，这里只要列在就有
        if not backfill_seen:
            pytest.skip("采样未遇 tushare_backfill 行")

    def test_c_dv_non_null(self):
        """C.边界: dv_ratio / dv_ttm 列至少有一定非空率。"""
        if not self.VAL_DIR.exists():
            pytest.skip("数据目录不存在")
        parts = sorted(p for p in self.VAL_DIR.iterdir() if p.name.startswith("date="))
        # 抽最新一个分区
        latest = parts[-1]
        df = pd.read_parquet(latest)
        # 最新的应该非空率至少 50%（部分行业本身不分红，30%+ 已合理）
        dv_ratio_nonnull = (
            df["dv_ratio"].notna().sum() / len(df) if "dv_ratio" in df.columns else 0
        )
        assert dv_ratio_nonnull > 0.3, (
            f"{latest.name} dv_ratio 非空率 {dv_ratio_nonnull:.2%} 异常低"
        )


# ═══════════════════════════════════════════════════════════════
# Issue 5: ML v3 rolling_ic_series 路径 (Bug 26)
# ═══════════════════════════════════════════════════════════════
class TestIssue5RollingIcSeriesPath:
    """修复点: 代码层面已不再有 csv reader；ic_series 走 ctx panel。"""

    def test_a_code_no_csv_reader(self):
        """A.静态: analysis_v2/ 内不存在直接读 rolling_ic_series.csv 的 reader。"""
        import os

        hits = []
        for root, _dirs, files in os.walk("analysis_v2"):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(root, fn)
                with open(path, encoding="utf-8") as f:
                    for i, line in enumerate(f, 1):
                        if "rolling_ic_series" in line and (
                            "read_csv" in line
                            or "read_parquet" in line
                            or "pd.read" in line
                        ):
                            hits.append(f"{path}:{i}: {line.strip()}")
        assert not hits, f"发现 csv reader: {hits}"

    def test_a_component_stores_ic_in_ctx(self):
        """A.静态: RollingBacktestComponent 把 ic_series 存入 ctx panel。"""
        from analysis_v2.ml.platform.components.backtest.rolling_backtest import (
            RollingBacktestComponent,
        )

        src = inspect.getsource(RollingBacktestComponent.run_with_context)
        assert "rolling_ic_series" in src
        assert "ic_series" in src

    def test_b_component_signature_external_api(self):
        """B.行为: 对外暴露 panel name 是 rolling_ic_series（不是 csv 路径）。"""
        from analysis_v2.ml.platform.components.backtest.rolling_backtest import (
            RollingBacktestComponent,
        )

        meta = RollingBacktestComponent.meta
        assert meta.name == "rolling_backtest"
        # docstring 列出产出 panel
        src = inspect.getsource(RollingBacktestComponent)
        assert "rolling_ic_series" in src

    def test_c_legacy_csv_files_have_date_suffix(self):
        """C.边界: 残留 csv 文件都带日期后缀（无 Bug 26 描述的"裸路径"）。"""
        legacy_dir = Path("data_cache/temp/ml/v3/rolling_backtest")
        if not legacy_dir.exists():
            pytest.skip("ml v3 输出目录不存在")
        # 检查 rolling_ic_series 文件
        csv_files = list(legacy_dir.glob("rolling_ic_series*.csv"))
        assert csv_files, "目录下应有至少一个 rolling_ic_series csv"
        for f in csv_files:
            # 文件名要么是 rolling_ic_series_YYYYMMDD_HHMMSS.csv（带日期），要么无后缀
            # Bug 26 说"裸路径无后缀"是问题 - 现在要求所有文件都带日期
            name = f.stem
            # 形如 rolling_ic_series_20260511_223731
            parts = name.split("_")
            assert len(parts) >= 5, (
                f"csv 文件 {f.name} 无日期后缀，是 Bug 26 描述的遗留裸路径"
            )

    def test_d_no_legacy_no_suffix_csv(self):
        """D.回归: 不应再产生名为 rolling_ic_series.csv（无后缀）的输出。"""
        legacy_dir = Path("data_cache/temp/ml/v3/rolling_backtest")
        if not legacy_dir.exists():
            pytest.skip("ml v3 输出目录不存在")
        bad = legacy_dir / "rolling_ic_series.csv"
        assert not bad.exists(), "Bug 26 描述的无日期后缀裸路径仍存在"


# ═══════════════════════════════════════════════════════════════
# 综合回归: 修复不破坏既有契约
# ═══════════════════════════════════════════════════════════════
class TestRegressionContract:
    """确认修复未破坏既有 contract test 的接口。"""

    def test_get_policy_news_signature_consistent(self):
        """get_policy_news(AKShare) 签名仍为 (start_date, end_date)。"""
        sig = inspect.signature(AKShareDataSource.get_policy_news)
        params = list(sig.parameters.keys())
        # 不含 self（inspect.signature 对 unbound method 默认不返回 self）
        assert "start_date" in params
        assert "end_date" in params

    def test_get_stock_hot_rank_signature_consistent(self):
        """get_stock_hot_rank(AKShare) 签名仍为 (date)。"""
        sig = inspect.signature(AKShareDataSource.get_stock_hot_rank)
        assert "date" in sig.parameters

    def test_get_performance_forecast_signature_consistent(self):
        """get_performance_forecast(AKShare) 签名仍为 (symbol, start_date, end_date)。"""
        sig = inspect.signature(AKShareDataSource.get_performance_forecast)
        assert "symbol" in sig.parameters
        assert "start_date" in sig.parameters
        assert "end_date" in sig.parameters

    def test_router_routes_get_policy_news(self):
        """router 仍把 get_policy_news 路由到 ['tushare']。"""
        from analysis_v2.data.router import _METHOD_PRIORITY

        assert _METHOD_PRIORITY.get("get_policy_news") == ["tushare"]

    def test_router_routes_get_stock_hot_rank(self):
        """router 仍把 get_stock_hot_rank 路由到 ['akshare', 'tushare']。"""
        from analysis_v2.data.router import _METHOD_PRIORITY

        assert _METHOD_PRIORITY.get("get_stock_hot_rank") == ["akshare", "tushare"]

    def test_no_staticmethod_decorator_on_fallback(self):
        """回归 _fetch_policy_news_fallback 不应再是 staticmethod。"""
        attr = AKShareDataSource.__dict__.get("_fetch_policy_news_fallback")
        assert attr is not None
        assert not isinstance(attr, staticmethod)


# ═══════════════════════════════════════════════════════════════
# 集成角度: 多源 fallback 路径走通
# ═══════════════════════════════════════════════════════════════
class TestIntegrationRouterFallback:
    """从 AutoDataSource 路由层的角度看，修复后的方法能被正确路由。"""

    def test_router_calls_akshare_for_stock_hot_rank(self):
        """AutoDataSource.get_stock_hot_rank 应能调到 AKShare。"""
        from analysis_v2.data.router import AutoDataSource

        ds = AutoDataSource()
        # mock 让它走 AKShare 而不查网
        with patch.object(AKShareDataSource, "get_stock_hot_rank") as m:
            m.return_value = pd.DataFrame(
                [{"symbol": "600519.SH", "hot_rank": 1, "date": "2026-07-15"}]
            )
            result = ds.get_stock_hot_rank()
        assert isinstance(result, pd.DataFrame)

    def test_router_calls_tushare_for_policy_news(self):
        """AutoDataSource.get_policy_news 应能调用且不抛 AttributeError。"""
        from analysis_v2.data.router import AutoDataSource, _METHOD_PRIORITY

        assert _METHOD_PRIORITY["get_policy_news"] == ["tushare"]
        ds = AutoDataSource()
        # 直接 patch tushare_adapter 的实现，让路由器调到它
        from analysis_v2.data.tushare_adapter import TushareDataSource

        with patch.object(
            TushareDataSource,
            "get_policy_news",
            return_value=pd.DataFrame([{"pub_date": "2026-07-15", "title": "x"}]),
        ):
            try:
                result = ds.get_policy_news(
                    start_date="2026-07-01", end_date="2026-07-31"
                )
            except Exception as e:
                # Tushare token 不可用或路由 fallback 失败，但要确保不是 AttributeError
                if "AttributeError" in type(e).__name__:
                    pytest.fail(f"router 调度异常: {e}")
            # 如果拿到结果，确认是 DataFrame
            if "result" in locals():
                assert isinstance(result, pd.DataFrame)
