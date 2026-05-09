"""场景1: A股量化择时 — 端到端示例

对自定义股票池同时运行分钟级和日线级信号扫描，
合并决策方向并输出结果。

运行:
    python tests/timing_engine_scenarios/test_01_quant_timing.py
    pytest tests/timing_engine_scenarios/test_01_quant_timing.py -v
"""

import sys
from pathlib import Path

# 确保 tests package 可导入（独立运行时需要）
_proj_root = str(Path(__file__).resolve().parents[2])
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

from unittest.mock import patch

from analysis_v2.timing_engine import TimingEngine, OutputFormatter
from analysis_v2.timing_engine.orchestrator import SignalResult
from analysis_v2.timing_engine.voting import VoteSummary, TradingDecision
from analysis_v2.data.abstract_data_source import DataSourceContext
from tests.test_intraday_signals import MockMinuteDataSource

# ── 准备数据源 ──────────────────────────────────────────
DataSourceContext.set_data_source(MockMinuteDataSource())

WATCHLIST = ["600519.SH", "000858.SZ", "002415.SZ"]

# ── 模拟日线信号（MockMinuteDataSource 只有1根日线，不足以触发真实信号）──
DAILY_SIGNALS = {
    "600519.SH": [
        SignalResult("600519.SH", "ma_cross", "cross", "buy", 0.85, "2026-04-30"),
        SignalResult("600519.SH", "macd_cross", "cross", "buy", 0.72, "2026-04-30"),
        SignalResult("600519.SH", "golden_cross", "pattern", "buy", 0.78, "2026-04-30"),
        SignalResult("600519.SH", "rsi_divergence", "osc", "buy", 0.65, "2026-04-30"),
        SignalResult("600519.SH", "volume_breakout", "volume", "buy", 0.70, "2026-04-30"),
        SignalResult("600519.SH", "super_trend", "trend", "buy", 0.82, "2026-04-30"),
        SignalResult("600519.SH", "rsi_signal", "osc", "sell", 0.30, "2026-04-30"),
    ],
    "000858.SZ": [
        SignalResult("000858.SZ", "ma_cross", "cross", "sell", 0.80, "2026-04-30"),
        SignalResult("000858.SZ", "macd_cross", "cross", "sell", 0.75, "2026-04-30"),
        SignalResult("000858.SZ", "death_cross", "pattern", "sell", 0.82, "2026-04-30"),
        SignalResult("000858.SZ", "super_trend", "trend", "sell", 0.78, "2026-04-30"),
        SignalResult("000858.SZ", "adx_trend", "trend", "sell", 0.60, "2026-04-30"),
        SignalResult("000858.SZ", "rsi_signal", "osc", "buy", 0.35, "2026-04-30"),
    ],
    "002415.SZ": [
        SignalResult("002415.SZ", "macd_cross", "cross", "buy", 0.60, "2026-04-30"),
        SignalResult("002415.SZ", "rsi_signal", "osc", "sell", 0.55, "2026-04-30"),
        SignalResult("002415.SZ", "volume_climax", "volume", "sell", 0.50, "2026-04-30"),
    ],
}


# ── pytest 入口 ──────────────────────────────────────────

def test_quant_timing():
    engine = TimingEngine(watchlist=WATCHLIST)
    with patch.object(engine.daily_orchestrator, "detect_all") as mock_daily:
        mock_daily.side_effect = lambda symbols, **kw: {
            s: DAILY_SIGNALS.get(s, []) for s in symbols
        }
        for symbol in WATCHLIST:
            sr = engine.scan(symbol, date="2026-04-30", run_minute=True, run_daily=True)
            assert sr.direction in ("bullish", "bearish", "neutral")
            assert 0.0 <= sr.confidence <= 1.0
            if sr.minute_decision:
                assert sr.minute_decision.direction in ("bullish", "bearish", "neutral")
            if sr.daily_decision:
                assert sr.daily_decision.direction in ("bullish", "bearish", "neutral")
