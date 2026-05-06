"""场景3: 盘前/盘后批量分析 — 端到端示例

开盘前扫描全量股票池，输出多空比市场情绪统计。
收盘后再次汇总，对比前后变化。

运行:
    python tests/timing_engine_scenarios/test_03_batch_analysis.py
    pytest tests/timing_engine_scenarios/test_03_batch_analysis.py -v
"""

import sys
from pathlib import Path

_proj_root = str(Path(__file__).resolve().parents[2])
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

from unittest.mock import patch

from analysis_v2.timing_engine import (
    TimingEngine, OutputFormatter, OutputBus, PrintHandler, OutputEvent,
)
from analysis_v2.timing_engine.orchestrator import SignalResult
from analysis_v2.timing_engine.voting import VoteSummary, TradingDecision
from analysis_v2.data.abstract_data_source import DataSourceContext
from tests.test_intraday_signals import MockMinuteDataSource

DataSourceContext.set_data_source(MockMinuteDataSource())

# 模拟 6 只股票盘前扫描结果
PRE_MARKET_SIGNALS_MOCK = {
    "600519.SH": [
        SignalResult("600519.SH", "ma_cross", "cross", "buy", 0.82, "2026-04-30"),
        SignalResult("600519.SH", "macd_cross", "cross", "buy", 0.75, "2026-04-30"),
        SignalResult("600519.SH", "golden_cross", "pattern", "buy", 0.80, "2026-04-30"),
        SignalResult("600519.SH", "rsi_divergence", "osc", "buy", 0.68, "2026-04-30"),
        SignalResult("600519.SH", "super_trend", "trend", "buy", 0.78, "2026-04-30"),
        SignalResult("600519.SH", "volume_breakout", "volume", "buy", 0.65, "2026-04-30"),
    ],
    "000858.SZ": [
        SignalResult("000858.SZ", "ma_cross", "cross", "sell", 0.78, "2026-04-30"),
        SignalResult("000858.SZ", "death_cross", "pattern", "sell", 0.82, "2026-04-30"),
        SignalResult("000858.SZ", "super_trend", "trend", "sell", 0.80, "2026-04-30"),
        SignalResult("000858.SZ", "adx_trend", "trend", "sell", 0.65, "2026-04-30"),
        SignalResult("000858.SZ", "macd_cross", "cross", "sell", 0.72, "2026-04-30"),
        SignalResult("000858.SZ", "evening_star", "candle", "sell", 0.70, "2026-04-30"),
    ],
    "002415.SZ": [
        SignalResult("002415.SZ", "ma_cross", "cross", "buy", 0.65, "2026-04-30"),
        SignalResult("002415.SZ", "rsi_divergence", "osc", "buy", 0.60, "2026-04-30"),
        SignalResult("002415.SZ", "support_bounce", "price", "buy", 0.55, "2026-04-30"),
    ],
    "600000.SH": [
        SignalResult("600000.SH", "ma_cross", "cross", "sell", 0.58, "2026-04-30"),
        SignalResult("600000.SH", "rsi_signal", "osc", "sell", 0.52, "2026-04-30"),
        SignalResult("600000.SH", "bollinger_breakout", "volatility", "sell", 0.50, "2026-04-30"),
    ],
    "600036.SH": [
        SignalResult("600036.SH", "macd_cross", "cross", "buy", 0.70, "2026-04-30"),
        SignalResult("600036.SH", "hammer", "candle", "buy", 0.62, "2026-04-30"),
        SignalResult("600036.SH", "rsi_signal", "osc", "hold", 0.40, "2026-04-30"),
    ],
    "600900.SH": [
        SignalResult("600900.SH", "super_trend", "trend", "buy", 0.72, "2026-04-30"),
        SignalResult("600900.SH", "adx_trend", "trend", "buy", 0.68, "2026-04-30"),
        SignalResult("600900.SH", "macd_cross", "cross", "sell", 0.45, "2026-04-30"),
        SignalResult("600900.SH", "volume_climax", "volume", "sell", 0.42, "2026-04-30"),
    ],
}


def demo_batch_analysis():
    """端到端盘前批量扫描演示"""
    WATCHLIST = list(PRE_MARKET_SIGNALS_MOCK.keys())
    engine = TimingEngine(watchlist=WATCHLIST)

    with patch.object(engine.daily_orchestrator, "detect_all") as mock_daily:
        mock_daily.side_effect = lambda symbols, **kw: {
            s: PRE_MARKET_SIGNALS_MOCK.get(s, []) for s in symbols
        }

        print("=" * 60)
        print("  场景3: 盘前批量扫描 — 市场情绪分析")
        print("=" * 60)
        print(f"  股票池: {len(WATCHLIST)} 只")
        print(f"  日期:   2026-04-30 (盘前 09:00)")
        print()

        # 执行盘前扫描
        results = engine.scan_pre_market("2026-04-30")

        # 逐只输出
        decisions = {}
        summaries = {}
        for symbol, sr in results.items():
            decisions[symbol] = sr.daily_decision or TradingDecision("neutral", 0.0)
            summaries[symbol] = sr.daily_summary or VoteSummary(
                symbol=symbol, total_signals=0, buy_count=0, sell_count=0,
                hold_count=0, buy_weighted_score=0.0, sell_weighted_score=0.0,
            )

            d = decisions[symbol]
            s = summaries[symbol]
            print(f"  {symbol:10s}  {d.direction.upper():8s}  "
                  f"置信度={d.confidence:.0%}  "
                  f"买{s.buy_count} 卖{s.sell_count} 持{s.hold_count}")

        print()
        # 输出市场汇总
        summary_text = OutputFormatter.format_market_summary(decisions, summaries)
        print(summary_text)

        # 同时演示 OutputBus 输出
        print("\n  >> OutputBus 事件输出:")
        bus = OutputBus()
        bus.subscribe(PrintHandler())
        bus.emit(OutputEvent(
            type="summary", symbol="", timestamp="",
            extra={"decisions": decisions, "summaries": summaries},
        ))

    print("=" * 60)


if __name__ == "__main__":
    demo_batch_analysis()


# ── pytest 入口 ──────────────────────────────────────────

def test_batch_analysis():
    WATCHLIST = list(PRE_MARKET_SIGNALS_MOCK.keys())
    engine = TimingEngine(watchlist=WATCHLIST)
    with patch.object(engine.daily_orchestrator, "detect_all") as mock_daily:
        mock_daily.side_effect = lambda symbols, **kw: {
            s: PRE_MARKET_SIGNALS_MOCK.get(s, []) for s in symbols
        }
        results = engine.scan_pre_market("2026-04-30")
        assert len(results) == len(WATCHLIST)
        for symbol, sr in results.items():
            assert sr.daily_decision is not None
            assert sr.daily_decision.direction in ("bullish", "bearish", "neutral")
