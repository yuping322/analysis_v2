"""实时新闻信号模块测试 — 纯隔离测试，不调外部API。"""

from __future__ import annotations

import pandas as pd
from analysis_v2.signals.realtime_news_signals import (
    NewsFlashRateSignal,
    SourceAnomalySignal,
    NewsConsensusSignal,
    RealtimeHotRankSignal,
    StockNewsBurstSignal,
    MarketNewsIntensitySignal,
    NewsFlashSentimentSignal,
    _dedupe_flash,
    _norm_title,
    _EMPTY,
)


class MockDataSource:
    def __init__(self):
        self.news_flash = pd.DataFrame()
        self.stock_hot = pd.DataFrame()
        self.stock_news = pd.DataFrame()

    def get_news_flash(self, start_date=None, end_date=None, sources=None):
        return self.news_flash.copy()

    def get_stock_hot_rank(self, date=None):
        return self.stock_hot.copy()

    def get_stock_news(self, symbol="", start_date=None, end_date=None, limit=200):
        return self.stock_news.copy()


# ── 工具测试 ────────────────────────────────────────────────


def test_dedupe_flash():
    assert len(_dedupe_flash(pd.DataFrame({"title": ["a", "a", "b"]}))) == 2


def test_norm_title():
    assert _norm_title("贵州茅台业绩超预期！") == "贵州茅台业绩超预期"
    assert _norm_title("A.B? C") == "abc"


# ── NewsFlashRateSignal ────────────────────────────────────


def test_flash_rate_empty():
    assert NewsFlashRateSignal(data_source=MockDataSource()).detect().empty


def test_flash_rate_no_signal():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {"title": [f"n{i}" for i in range(30)], "source_id": ["cls"] * 30}
    )
    # 30 between threshold_low(10) and threshold_high(80) → no signal
    s = NewsFlashRateSignal(threshold_high=80, threshold_low=10, data_source=ds)
    assert s.detect().empty


def test_flash_rate_alert():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {"title": [f"n{i}" for i in range(100)], "source_id": ["cls"] * 100}
    )
    df = NewsFlashRateSignal(threshold_high=80, data_source=ds).detect()
    assert not df.empty
    assert df.iloc[0]["direction"] == "alert"


def test_flash_rate_quiet():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {"title": [f"n{i}" for i in range(5)], "source_id": ["cls"] * 5}
    )
    df = NewsFlashRateSignal(threshold_low=10, data_source=ds).detect()
    assert not df.empty
    assert df.iloc[0]["direction"] == "quiet"


# ── SourceAnomalySignal ────────────────────────────────────


def test_source_anomaly_empty():
    assert SourceAnomalySignal(data_source=MockDataSource()).detect().empty


def test_source_anomaly_no_domination():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {
            "title": [f"n{i}" for i in range(40)],
            "source_id": ["cls"] * 10 + ["em"] * 10 + ["sina"] * 10 + ["futu"] * 10,
        }
    )
    # 每源10条, total=40, 占比25% < 60%
    assert (
        SourceAnomalySignal(threshold_ratio=0.6, min_count=15, data_source=ds)
        .detect()
        .empty
    )


def test_source_anomaly_surge():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {"title": [f"n{i}" for i in range(50)], "source_id": ["cls"] * 40 + ["em"] * 10}
    )
    df = SourceAnomalySignal(threshold_ratio=0.6, min_count=15, data_source=ds).detect()
    assert not df.empty
    assert df.iloc[0]["direction"] == "surge"
    assert df.iloc[0]["metadata"]["source_id"] == "cls"


# ── NewsConsensusSignal ────────────────────────────────────


def test_consensus_empty():
    assert NewsConsensusSignal(data_source=MockDataSource()).detect().empty


def test_consensus_found():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {
            "title": ["突发利好"] * 3 + ["其他新闻A", "其他新闻B"],
            "source_id": ["cls", "em", "sina", "cls", "em"],
        }
    )
    df = NewsConsensusSignal(min_sources=3, data_source=ds).detect()
    assert not df.empty
    assert df.iloc[0]["direction"] == "consensus"


def test_consensus_no_match():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {"title": ["新闻A", "新闻B", "新闻C"], "source_id": ["cls", "em", "sina"]}
    )
    assert (
        NewsConsensusSignal(min_sources=3, data_source=ds).detect().empty
    )  # 每条不同标题


# ── RealtimeHotRankSignal ──────────────────────────────────


def test_hot_rank_no_symbol():
    assert RealtimeHotRankSignal(data_source=MockDataSource()).detect().empty


def test_hot_rank_inside():
    ds = MockDataSource()
    ds.stock_hot = pd.DataFrame(
        {
            "symbol": ["000001.XSHE", "000002.XSHE"],
            "hot_rank": [1, 50],
            "change_pct": [5.0, 2.0],
        }
    )
    df = RealtimeHotRankSignal(top_n=20, data_source=ds).detect(symbol="000001.XSHE")
    assert not df.empty
    assert df.iloc[0]["direction"] == "buy"


def test_hot_rank_outside():
    ds = MockDataSource()
    ds.stock_hot = pd.DataFrame(
        {"symbol": ["000001.XSHE"], "hot_rank": [50], "change_pct": [1.0]}
    )
    assert (
        RealtimeHotRankSignal(top_n=20, data_source=ds)
        .detect(symbol="000001.XSHE")
        .empty
    )


# ── StockNewsBurstSignal ───────────────────────────────────


def test_stock_burst_no_symbol():
    assert StockNewsBurstSignal(data_source=MockDataSource()).detect().empty


def test_stock_burst_below():
    ds = MockDataSource()
    ds.stock_news = pd.DataFrame({"title": ["只一条"], "pub_date": ["2026-07-06"]})
    assert (
        StockNewsBurstSignal(threshold=5, data_source=ds)
        .detect(symbol="000001.XSHE")
        .empty
    )


def test_stock_burst_above():
    ds = MockDataSource()
    ds.stock_news = pd.DataFrame(
        {"title": [f"n{i}" for i in range(10)], "pub_date": ["2026-07-06"] * 10}
    )
    df = StockNewsBurstSignal(threshold=5, data_source=ds).detect(symbol="000001.XSHE")
    assert not df.empty
    assert df.iloc[0]["direction"] in ("buy", "sell", "neutral")
    assert df.iloc[0]["metadata"]["news_count"] == 10


# ── MarketNewsIntensitySignal ──────────────────────────────


def test_intensity_empty():
    assert MarketNewsIntensitySignal(data_source=MockDataSource()).detect().empty


def test_intensity_strong():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {
            "title": [f"n{i}" for i in range(150)],
            "source_id": ["cls"] * 30
            + ["em"] * 30
            + ["sina"] * 30
            + ["futu"] * 30
            + ["ths"] * 30,
        }
    )
    df = MarketNewsIntensitySignal(
        threshold_high=100, min_sources=5, data_source=ds
    ).detect()
    assert not df.empty
    assert df.iloc[0]["direction"] == "active"


def test_intensity_weak():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {"title": [f"n{i}" for i in range(5)], "source_id": ["cls"] * 5}
    )
    df = MarketNewsIntensitySignal(threshold_low=10, data_source=ds).detect()
    assert not df.empty
    assert df.iloc[0]["direction"] == "quiet"


def test_intensity_normal():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {"title": [f"n{i}" for i in range(50)], "source_id": ["cls"] * 50}
    )
    assert (
        MarketNewsIntensitySignal(threshold_high=100, threshold_low=10, data_source=ds)
        .detect()
        .empty
    )


# ── NewsFlashSentimentSignal ───────────────────────────────


def test_sentiment_empty():
    assert NewsFlashSentimentSignal(data_source=MockDataSource()).detect().empty


def test_sentiment_no_signal():
    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {
            "title": ["A", "B", "C", "D", "E"],
            "source_id": ["cls"] * 5,
        }
    )
    # 默认 positive=0.15, negative=-0.15; 5条不够 min_news
    assert (
        NewsFlashSentimentSignal(
            positive_threshold=0.15,
            negative_threshold=-0.15,
            min_news=10,
            data_source=ds,
        )
        .detect()
        .empty
    )


# ── SignalDetector 集成 ────────────────────────────────────


def test_signal_detector_integration():
    from analysis_v2.signals import SignalDetector, SignalRegistry

    ds = MockDataSource()
    ds.news_flash = pd.DataFrame(
        {
            "title": [f"n{i}" for i in range(150)],
            "source_id": ["cls"] * 150,
        }
    )
    ds.stock_hot = pd.DataFrame(
        {
            "symbol": ["000001.XSHE"],
            "hot_rank": [5],
            "change_pct": [3.0],
        }
    )
    ds.stock_news = pd.DataFrame(
        {"title": [f"n{i}" for i in range(10)], "pub_date": ["2026-07-06"] * 10}
    )

    detector = SignalDetector.from_registry(
        SignalRegistry.list_by_type("realtime_news"),
        data_source=ds,
    )
    nonempty = []
    for name in detector.list_signals():
        df = detector.detect(name, symbol="000001.XSHE", end_date="2026-07-06")
        if not df.empty:
            nonempty.append((name, df))
    assert len(nonempty) >= 2, (
        f"Only {len(nonempty)} signals fired: {[n for n, _ in nonempty]}"
    )
