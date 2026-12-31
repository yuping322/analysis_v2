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

    def test_api_timeout_preserves_cache_and_aliases(self, monkeypatch):
        from analysis_v2.data.news import entity_linking

        monkeypatch.setattr(entity_linking, "_DYNAMIC_DICT", None)
        cached = {"贵州茅台": "600519.XSHG", "测试公司": "000001.XSHE"}
        monkeypatch.setattr(entity_linking, "load_stock_dict_from_cache", lambda: cached)
        # The bounded API helper returns None when its subprocess expires.
        with patch("analysis_v2.data._error.call_akshare_in_subprocess", return_value=None) as fetch:
            combined = entity_linking._get_combined_dict()

        fetch.assert_called_once_with("stock_info_a_code_name", timeout=20.0)
        assert combined["测试公司"] == "000001.XSHE"
        assert combined["迪王"] == "002594.XSHE"
        assert len(combined) > 500

    def test_api_result_preserves_exchange_codes(self):
        from analysis_v2.data.news.entity_linking import load_stock_dict_from_api

        data = pd.DataFrame({"name": ["贵州茅台", "宁德时代"], "code": ["600519", "300750"]})
        with patch("analysis_v2.data._error.call_akshare_in_subprocess", return_value=data):
            assert load_stock_dict_from_api() == {
                "贵州茅台": "600519.XSHG",
                "宁德时代": "300750.XSHE",
            }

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

        df = pd.DataFrame(
            {
                "id": [1],
                "title": ["贵州茅台"],
                "source_id": ["xueqiu-hotstock"],
            }
        )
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

# 2026-08-10：TestStockHotRankFix/TestPolicyNewsFallback/
# TestPerformanceForecastDateFilter（均直连 akshare_adapter.
# AKShareDataSource 的 get_stock_hot_rank/_fetch_policy_news_fallback/
# get_performance_forecast）随 akshare_adapter.py 按用户指示直接删除，
# 不迁移。


# ═══════════════════════════════════════════════════════════════
# CacheTable Schema
# ═══════════════════════════════════════════════════════════════


class TestStockHotRankSchema:
    def test_schema_registered(self):
        from analysis_v2.schemas import TABLES

        schema = TABLES.get("stock_hot_rank")
        assert schema is not None, "stock_hot_rank schema not registered"
        assert schema.name == "stock_hot_rank"
        assert schema.partition_by == "date"
        assert schema.frequency == "daily"
        assert "symbol" in schema.schema
        assert "hot_rank" in schema.schema


# P6-B1（2026-08-07）：data_download/fetcher.py（`_table_handlers`/
# `get_table_schema`）已物理删除——原 test_all_news_schemas_have_provider_or_
# handler / test_policy_news_and_interactive_qa_not_registered（依赖
# `_table_handlers` 判断表是否有下载入口）与整个 TestAutoUpdateCoverage 类
# （测试 fetcher.py 的 auto-update 增量过滤逻辑，该功能已被 `data sync` 的
# 默认增量行为取代）一并移除。哪些表能被 data sync 拉取现由
# `cli_commands/data.py::_v2_supported_tables()` 追踪。


# ═══════════════════════════════════════════════════════════════
# SentimentScorer Pipeline Integration
# ═══════════════════════════════════════════════════════════════


class TestSentimentScorerIntegration:
    def test_rule_scorer_works_with_pipeline(self):
        from analysis_v2.data.news.news_sentiment_pipeline import (
            get_daily_news_sentiment,
        )

        result = get_daily_news_sentiment(date="2026-07-01")
        if result.empty:
            pytest.skip("NewsNow API not available")
        assert "symbol" in result.columns
        assert "sentiment_mean" in result.columns
        assert "sentiment_zscore" in result.columns


# 2026-08-10：TestRealDataSourceSmoke（AKShareDataSource 的
# get_stock_hot_rank/_fetch_policy_news_fallback 真实数据冒烟）随
# akshare_adapter.py 按用户指示直接删除，不迁移。
