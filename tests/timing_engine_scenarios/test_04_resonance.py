"""场景4: 共振信号验证 — 端到端示例

检测多个信号是否同时触发同向信号（共振），提高信号可靠性。
比如金叉 + RSI底背离同时出现 → 强买入信号。

运行:
    python tests/timing_engine_scenarios/test_04_resonance.py
    pytest tests/timing_engine_scenarios/test_04_resonance.py -v
"""

import sys
from pathlib import Path

_proj_root = str(Path(__file__).resolve().parents[2])
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

from unittest.mock import patch

from analysis_v2.timing_engine import (
    TimingEngine, CrossValidator, OutputFormatter,
)
from analysis_v2.timing_engine.orchestrator import SignalResult
from analysis_v2.data.abstract_data_source import DataSourceContext
from tests.test_intraday_signals import MockMinuteDataSource

DataSourceContext.set_data_source(MockMinuteDataSource())

# ── 模拟信号数据 ─────────────────────────────────────────
# 构造一个场景：多对共振信号同时触发

ALL_SIGNALS = {
    "600519.SH": [
        # 共振对1: golden_cross + rsi_divergence → 共振买点
        SignalResult("600519.SH", "golden_cross", "pattern", "buy", 0.85, "2026-04-30"),
        SignalResult("600519.SH", "rsi_divergence", "osc", "buy", 0.78, "2026-04-30"),
        # 共振对2: ma_cross + volume_breakout → 均线金叉+放量突破
        SignalResult("600519.SH", "ma_cross", "cross", "buy", 0.80, "2026-04-30"),
        SignalResult("600519.SH", "volume_breakout", "volume", "buy", 0.72, "2026-04-30"),
        # 共振对3: super_trend + adx_trend → 双趋势确认
        SignalResult("600519.SH", "super_trend", "trend", "buy", 0.82, "2026-04-30"),
        SignalResult("600519.SH", "adx_trend", "trend", "buy", 0.75, "2026-04-30"),
        # 一个单独看空信号（不应影响共振对）
        SignalResult("600519.SH", "rsi_signal", "osc", "sell", 0.35, "2026-04-30"),
    ],
    "000858.SZ": [
        # 共振对4: death_cross + macd_divergence → 共振卖点
        SignalResult("000858.SZ", "death_cross", "pattern", "sell", 0.82, "2026-04-30"),
        SignalResult("000858.SZ", "macd_divergence", "osc", "sell", 0.76, "2026-04-30"),
        # 共振对5: rsi_signal + volume_climax → RSI超买+高潮见顶
        SignalResult("000858.SZ", "rsi_signal", "osc", "sell", 0.73, "2026-04-30"),
        SignalResult("000858.SZ", "volume_climax", "volume", "sell", 0.80, "2026-04-30"),
        # 非共振信号（只触发一个）
        SignalResult("000858.SZ", "ma_cross", "cross", "buy", 0.55, "2026-04-30"),
    ],
    "002415.SZ": [
        # 只有单向信号，不应触发共振
        SignalResult("002415.SZ", "golden_cross", "pattern", "buy", 0.65, "2026-04-30"),
        SignalResult("002415.SZ", "rsi_signal", "osc", "hold", 0.30, "2026-04-30"),
    ],
}


def demo_resonance():
    """端到端共振信号验证演示"""
    engine = TimingEngine(watchlist=["600519.SH", "000858.SZ", "002415.SZ"])

    with patch.object(engine.daily_orchestrator, "detect_all") as mock_daily:
        mock_daily.side_effect = lambda symbols, **kw: {
            s: ALL_SIGNALS.get(s, []) for s in symbols
        }

        print("=" * 60)
        print("  场景4: 共振信号验证")
        print("=" * 60)
        print()
        print("  预定义共振对:")
        from analysis_v2.timing_engine.config import RESONANCE_PAIRS
        for a, b, desc in RESONANCE_PAIRS:
            print(f"    {a:20s} + {b:20s}  → {desc}")
        print()

        for symbol in ["600519.SH", "000858.SZ", "002415.SZ"]:
            results = engine.run_cross_validate(symbol, date="2026-04-30")
            print(f"  ── {symbol} ──")
            if results:
                for r in results:
                    text = OutputFormatter.format_resonance(r)
                    for line in text.split("\n"):
                        print(f"  {line}")
                    print()
            else:
                print("    无共振信号触发\n")

        # 手动演示 CrossValidator 直接使用
        print("  >> CrossValidator 直接使用:")
        pairs = [("golden_cross", "rsi_divergence", "金叉+RSI底背离共振")]
        validator = CrossValidator(resonance_pairs=pairs)
        results = validator.validate(engine.daily_orchestrator, "600519.SH", end_date="2026-04-30")
        for r in results:
            print(f"    {r.pair_name}: {r.direction} ({r.confidence:.0%}) - {r.description}")
        print()

    print("=" * 60)


if __name__ == "__main__":
    demo_resonance()


# ── pytest 入口 ──────────────────────────────────────────

def test_resonance():
    engine = TimingEngine(watchlist=["600519.SH", "000858.SZ"])
    with patch.object(engine.daily_orchestrator, "detect_all") as mock_daily:
        mock_daily.side_effect = lambda symbols, **kw: {
            s: ALL_SIGNALS.get(s, []) for s in symbols
        }
        # 600519.SH 有6个同向信号，应触发多对共振
        r1 = engine.run_cross_validate("600519.SH", date="2026-04-30")
        assert len(r1) >= 2  # 至少 2 对共振
        for r in r1:
            assert r.direction in ("buy", "sell")

        # 002415.SZ 只有单信号，不应触发共振
        r2 = engine.run_cross_validate("002415.SZ", date="2026-04-30")
        assert len(r2) == 0

        # 手动 CrossValidator
        pairs = [("golden_cross", "rsi_divergence", "test")]
        validator = CrossValidator(resonance_pairs=pairs)
        r3 = validator.validate(engine.daily_orchestrator, "600519.SH", end_date="2026-04-30")
        assert len(r3) == 1
        assert r3[0].direction == "buy"
