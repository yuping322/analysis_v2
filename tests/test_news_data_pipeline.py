"""Tests for news data pipeline fixes (entity linking, sentiment, data sources, auto_update)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from analysis_v2.data.news.entity_linking import (
    _COMBINED_DICT,
    _ensure_loaded,
    _generate_short_aliases,
    name_to_code_direct,
    stock_name_to_code,
)
from analysis_v2.data.news.sentiment_scorer import (
    RuleSentimentScorer,
    SentimentScorer,
    score_sentiment,
)


# ═══════════════════════════════════════════════════════════════
# Entity Linking
# ═══════════════════════════════════════════════════════════════

class TestEntityLinking:
    def test_ensure_loaded_populates_dict(self):
        _COMBINED_DICT.clear()
        _ensure_loaded()
        assert len(_COMBINED_DICT) > 500, (
            f"Expected 500+ entries from API fallback, got {len(_COMBINED_DICT)}"
        )
        assert "600519.XSHG" in _COMBINED_DICT.values()
        assert "贵州茅台" in _COMBINED_DICT

    def test_stock_name_to_code_full_name(self):
        codes = stock_name_to_code("贵州茅台业绩超预期")
        assert "600519.XSHG" in codes

    def test_stock_name_to_code_alias(self):
        codes = stock_name_to_code("茅台")
        assert "600519.XSHG" in codes

    def test_stock_name_to_code_multiple(self):
        codes = stock_name_to_code("中国平安、招商银行领涨金融板块")
        assert "601318.XSHG" in codes
        assert "600036.XSHG" in codes

    def test_stock_name_to_code_nickname(self):
        _COMBINED_DICT["宁王"] = "300750.XSHE"
        codes = stock_name_to_code("宁王暴跌")
        assert "300750.XSHE" in codes

    def test_stock_name_to_code_empty_input(self):
        assert stock_name_to_code("") == []
        assert stock_name_to_code(None) == []

    def test_name_to_code_direct(self):
        assert name_to_code_direct("贵州茅台") == "600519.XSHG"
        assert name_to_code_direct("不存在的股票") is None

    def test_generate_short_aliases(self):
        d = {"金地集团股份": "600383.XSHG", "万科企业股份": "000002.XSHE"}
        aliases = _generate_short_aliases(d)
        assert aliases["金地集团"] == "600383.XSHG"
        assert aliases["万科企业"] == "000002.XSHE"

    def test_high_freq_alias_override(self):
        _COMBINED_DICT["宁王"] = "300750.XSHE"
        assert name_to_code_direct("宁王") == "300750.XSHE"
        assert name_to_code_direct("迪王") == "002594.XSHE"
        assert name_to_code_direct("券茅") == "300059.XSHE"
        assert name_to_code_direct("猪茅") == "002714.XSHE"

    def test_xueqiu_hotstock_route(self):
        from analysis_v2.data.news.entity_linking import link_news_to_stocks

        df = pd.DataFrame({
            "id": [1],
            "title": ["贵州茅台"],
            "source_id": ["xueqiu-hotstock"],
        })
        result = link_news_to_stocks(df)
        assert result["symbols"].iloc[0] == ["600519.XSHG"]

    @patch("analysis_v2.data.news.entity_linking.load_stock_dict_from_cache")
    def test_cache_fallback_when_empty(self, mock_cache):
        mock_cache.return_value = {}
        _COMBINED_DICT.clear()
        _ensure_loaded()
        assert len(_COMBINED_DICT) > 500


# ═══════════════════════════════════════════════════════════════
# Sentiment Scorer
# ═══════════════════════════════════════════════════════════════

class TestSentimentScorerInterface:
    def test_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            SentimentScorer()

    def test_rule_scorer_score(self):
        scorer = RuleSentimentScorer()
        assert scorer.score("A股三大指数集体大涨") > 0
        assert scorer.score("公司面临退市风险") < 0
        assert scorer.score("") == 0.0

    def test_rule_scorer_batch(self):
        scorer = RuleSentimentScorer()
        texts = ["重大利好", "业绩爆雷", "中性消息"]
        scores = scorer.score_batch(texts)
        assert len(scores) == 3
        assert scores[0] > 0
        assert scores[1] < 0
        assert scores[2] == 0.0

    def test_sentiment_edge_cases(self):
        assert score_sentiment(None) == 0.0
        assert score_sentiment(123) == 0.0
        assert score_sentiment("") == 0.0

    def test_sentiment_negation(self):
        pos = score_sentiment("业绩超预期")
        neg = score_sentiment("业绩不及预期")
        assert pos > 0
        assert neg < 0

    def test_sentiment_degree_adverb(self):
        mild = score_sentiment("业绩增长")
        strong = score_sentiment("业绩大幅增长")
        assert abs(strong) >= abs(mild)

    def test_sentiment_range(self):
        pos = score_sentiment("重大利好！业绩超预期！利润大幅增长！创新高！")
        neg = score_sentiment("业绩爆雷！利润暴跌！面临退市风险！")
        assert -1.0 <= pos <= 1.0
        assert -1.0 <= neg <= 1.0


# ═══════════════════════════════════════════════════════════════
# Data Source Fixes
# ═══════════════════════════════════════════════════════════════

class TestStockHotRankFix:
    def test_get_stock_hot_rank_returns_symbol(self):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        df = ds.get_stock_hot_rank()
        if df.empty:
            pytest.skip("AKShare API not available")
        assert "symbol" in df.columns, "symbol column missing"
        assert "hot_rank" in df.columns, "hot_rank column missing"
        assert df["symbol"].iloc[0] is not None
        assert not all(df["symbol"] == "000665"), "hardcoded bug still present"

    def test_stock_hot_rank_not_hardcoded(self):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        df = ds.get_stock_hot_rank()
        if df.empty:
            pytest.skip("AKShare API not available")
        symbols = df["symbol"].unique().tolist()
        assert "000665" not in symbols, "hardcoded 000665 still present"
        assert len(symbols) > 1, "only one symbol, likely hardcoded"


class TestPolicyNewsFallback:
    def test_policy_news_akshare_returns_dataframe(self):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        result = ds._fetch_policy_news_fallback()
        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            expected = {"pub_date", "title", "org", "ptype", "url"}
            assert expected.issubset(set(result.columns)), (
                f"missing columns: {expected - set(result.columns)}"
            )


class TestPerformanceForecastDateFilter:
    def test_performance_forecast_filters_by_date(self):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        df = ds.get_performance_forecast("600519", start_date="2026-01-01", end_date="2026-06-30")
        if df.empty:
            pytest.skip("AKShare API not available")
        if "announce_date" in df.columns:
            dates = pd.to_datetime(df["announce_date"])
            assert (dates >= "2026-01-01").all()
            assert (dates <= "2026-06-30").all()


# ═══════════════════════════════════════════════════════════════
# CacheTable Schema
# ═══════════════════════════════════════════════════════════════

class TestStockHotRankSchema:
    def test_schema_registered(self):
        from analysis_v2.core.schemas import TABLES

        schema = TABLES.get("stock_hot_rank")
        assert schema is not None, "stock_hot_rank schema not registered"
        assert schema.name == "stock_hot_rank"
        assert schema.partition_by == "date"
        assert schema.frequency == "daily"
        assert "symbol" in schema.schema
        assert "hot_rank" in schema.schema

    def test_all_news_schemas_have_provider_or_handler(self):
        from analysis_v2.core.schemas import TABLES

        # policy_news / interactive_qa 已于 2026-07-29 取消 CacheTable 注册
        # （数据稀疏 + 需 NLP 管线，见 core/schemas/news_event.py 顶部注释、
        # docs/plans/data_layer_workplan_20260729.md Phase 2.4），不再进这个
        # 列表——get_policy_news/get_interactive_qa 方法本身仍在，供按需实时拉。
        news_tables = [
            "news_sentiment_daily", "stock_hot_rank", "analyst_report",
            "insider_trade", "major_contract", "stock_announcement",
        ]
        from analysis_v2.data_download.fetcher import _table_handlers

        for tbl in news_tables:
            assert tbl in _table_handlers, f"{tbl} has no fetcher handler"
            schema = TABLES.get(tbl)
            assert schema is not None, f"{tbl} has no CacheTable schema"

    def test_policy_news_and_interactive_qa_not_registered(self):
        """确认取消注册：不再有 CacheTable / fetcher handler，但方法仍可
        按需实时拉（供 factors/signals 直接调用）。"""
        from analysis_v2.core.schemas import TABLES
        from analysis_v2.data_download.fetcher import _table_handlers

        for tbl in ("policy_news", "interactive_qa"):
            assert TABLES.get_or_none(tbl) is None, f"{tbl} 仍注册了 CacheTable"
            assert tbl not in _table_handlers, f"{tbl} 仍有 fetcher handler"


# ═══════════════════════════════════════════════════════════════
# Auto-Update Coverage
# ═══════════════════════════════════════════════════════════════

class TestAutoUpdateCoverage:
    def test_daily_only_filter_uses_storage_layer(self):
        from analysis_v2.data_download.fetcher import get_table_schema

        news_schema = get_table_schema("news_sentiment_daily")
        assert news_schema is not None
        assert news_schema.storage_layer == "daily"
        assert news_schema.partition_by == "date"
        assert news_schema.frequency == "daily"

    @patch("analysis_v2.data_download.fetcher.get_table_schema")
    @patch("analysis_v2.data_download.fetcher._table_handlers")
    def test_non_event_tables_included_in_daily_only(self, mock_handlers, mock_schema):
        from analysis_v2.core.schemas.base import CacheTable

        mock_handlers.__contains__.return_value = True

        tables_config = {
            "news_sentiment_daily": CacheTable(
                name="news_sentiment_daily",
                partition_by="date",
                storage_layer="daily",
                frequency="daily",
                ttl_hours=72,
                schema={"date": "date"},
                primary_key=["date"],
            ),
            "stock_hot_rank": CacheTable(
                name="stock_hot_rank",
                partition_by="date",
                storage_layer="daily",
                frequency="daily",
                ttl_hours=0,
                schema={"date": "date"},
                primary_key=["date"],
            ),
            "analyst_report": CacheTable(
                name="analyst_report",
                partition_by="pub_date",
                storage_layer="event",
                frequency="daily",
                ttl_hours=720,
                schema={"pub_date": "date"},
                primary_key=["pub_date"],
            ),
        }

        def fake_schema(name):
            return tables_config.get(name)

        mock_schema.side_effect = fake_schema

        all_tables = list(tables_config.keys())
        daily_partitioned = [
            t for t in all_tables
            if t in mock_handlers
            and fake_schema(t) is not None
            and fake_schema(t).partition_by is not None
            and fake_schema(t).frequency == "daily"
        ]
        assert "news_sentiment_daily" in daily_partitioned
        assert "stock_hot_rank" in daily_partitioned
        assert "analyst_report" in daily_partitioned

        daily_only = [
            t for t in daily_partitioned
            if fake_schema(t).storage_layer != "event"
        ]
        assert "news_sentiment_daily" in daily_only
        assert "stock_hot_rank" in daily_only
        assert "analyst_report" not in daily_only


# ═══════════════════════════════════════════════════════════════
# SentimentScorer Pipeline Integration
# ═══════════════════════════════════════════════════════════════

class TestSentimentScorerIntegration:
    def test_rule_scorer_works_with_pipeline(self):
        from analysis_v2.data.news.news_sentiment_pipeline import get_daily_news_sentiment

        result = get_daily_news_sentiment(date="2026-07-01")
        if result.empty:
            pytest.skip("NewsNow API not available")
        assert "symbol" in result.columns
        assert "sentiment_mean" in result.columns
        assert "sentiment_zscore" in result.columns


@pytest.mark.slow
class TestRealDataSourceSmoke:
    def test_stock_hot_rank_has_valid_data(self):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        df = ds.get_stock_hot_rank()
        if df.empty:
            pytest.skip("AKShare API not available")
        assert len(df) > 0
        assert df["hot_rank"].min() >= 1

    def test_policy_news_has_titles(self):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        ds = AKShareDataSource()
        df = ds._fetch_policy_news_fallback()
        if df.empty:
            pytest.skip("Caixin API not available")
        assert df["title"].notna().all()
