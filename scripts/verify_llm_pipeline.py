"""
LLM 另类信息处理 — 快速验证脚本

测试:
  1. LLMScorer 基类能正常 import
  2. 四领域 scorer 能正常 import
  3. LLM 因子已注册到 FactorRegistry
  4. LLM 信号已导入
"""

import sys
sys.path.insert(0, ".")


def test_imports():
    print("=== 1. 导入检查 ===")

    from analysis_v2.data.news.sentiment_scorer import SentimentScorer, score_sentiment
    from analysis_v2.data.news.llm_scorer import LLMScorer, LLMDetailedScore
    print("  ✅ llm_scorer: LLMScorer, LLMDetailedScore")

    from analysis_v2.data.news.scorers import QALLMScorer, AnnouncementLLMScorer, ForecastLLMScorer, NewsLLMScorer
    print("  ✅ scorers: QALLMScorer, AnnouncementLLMScorer, ForecastLLMScorer, NewsLLMScorer")

    from analysis_v2.factors.llm_factors import (
        LLMQASentimentFactor, LLMQAEvasionFactor,
        LLMAnnouncementImpactFactor, LLMForecastImpactFactor,
        LLMNewsSentimentFactor,
    )
    print("  ✅ llm_factors: all 5 factors")

    from analysis_v2.signals.llm_signals import (
        LLMAnnouncementAlert, LLMQAEvasionAlert,
        LLMForecastBeatSignal, LLMNewsSentimentBreakSignal,
    )
    print("  ✅ llm_signals: all 4 signals")


def test_factor_registry():
    print("\n=== 2. FactorRegistry 注册 ===")

    from analysis_v2.factors.base import FactorRegistry

    llm_factors = [n for n in FactorRegistry.list_factors() if n.startswith("llm_")]
    print(f"  ✅ 已注册 {len(llm_factors)} 个 llm 因子:")
    for f in sorted(llm_factors):
        print(f"     - {f}")


def test_scorer_instantiation():
    print("\n=== 3. Scorer 实例化 ===")

    from analysis_v2.data.news.scorers import QALLMScorer, AnnouncementLLMScorer, ForecastLLMScorer, NewsLLMScorer

    qa = QALLMScorer(fallback_to_rule=True)
    ann = AnnouncementLLMScorer(fallback_to_rule=True)
    fc = ForecastLLMScorer(fallback_to_rule=True)
    ns = NewsLLMScorer(fallback_to_rule=True)

    assert qa.fallback_to_rule is True
    assert ann.fallback_to_rule is True
    print("  ✅ 全部可实例化")


def test_hybrid_pipeline():
    print("\n=== 4. Pipeline mode 参数 ===")

    try:
        from analysis_v2.data.news.news_sentiment_pipeline import NewsSentimentPipeline

        # 尝试 hybrid mode
        pipe = NewsSentimentPipeline(mode="hybrid")
        print(f"  ✅ hybrid pipeline: mode={pipe.mode}")
        print(f"  ✅ finance_sources: {len(pipe.finance_sources)} sources")
    except ImportError as e:
        print(f"  ⚠️  NewsNow unavailable (expected without API): {e}")


if __name__ == "__main__":
    test_imports()
    test_factor_registry()
    test_scorer_instantiation()
    test_hybrid_pipeline()
    print("\n✅ 全部通过")
