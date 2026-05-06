"""场景6: 持仓风控 — 端到端示例

模拟持仓信号状态变化，PositionMonitor 检测到关键信号反转
后自动生成减仓/清仓/预警等风控动作。

运行:
    python tests/timing_engine_scenarios/test_06_position_risk.py
    pytest tests/timing_engine_scenarios/test_06_position_risk.py -v
"""

import sys
from pathlib import Path

_proj_root = str(Path(__file__).resolve().parents[2])
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

import datetime
from unittest.mock import patch

from analysis_v2.timing_engine import (
    TimingEngine, OutputFormatter, OutputBus, PrintHandler, OutputEvent,
)
from analysis_v2.timing_engine.orchestrator import SignalResult
from analysis_v2.timing_engine.position_monitor import Position
from analysis_v2.data.abstract_data_source import DataSourceContext
from tests.test_intraday_signals import MockMinuteDataSource

DataSourceContext.set_data_source(MockMinuteDataSource())


def demo_position_risk():
    """端到端持仓风控演示"""
    engine = TimingEngine(watchlist=["600519.SH", "000858.SZ", "002415.SZ"])

    # 添加持仓
    engine.add_position(Position(symbol="600519.SH", entry_price=100.0, quantity=1000))
    engine.add_position(Position(symbol="000858.SZ", entry_price=50.0, quantity=2000))
    engine.add_position(Position(symbol="002415.SZ", entry_price=80.0, quantity=1500))

    print("=" * 60)
    print("  场景6: 持仓风控 — 信号状态迁移监控")
    print("=" * 60)
    print()
    print("  初始持仓:")
    for sym in ["600519.SH", "000858.SZ", "002415.SZ"]:
        p = engine.position_monitor.get_position(sym)
        print(f"    {sym}: 成本{p.entry_price:.2f} × {p.quantity:.0f}股")
    print()

    # ── 第1轮扫描：建立初始信号状态 ──
    print("  >> 第1轮: 建立初始信号状态")

    round1_signals = {
        "600519.SH": [
            SignalResult("600519.SH", "super_trend", "trend", "buy", 0.80, "2026-04-30"),
            SignalResult("600519.SH", "macd_cross", "cross", "buy", 0.75, "2026-04-30"),
            SignalResult("600519.SH", "rsi_signal", "osc", "buy", 0.60, "2026-04-30"),
            SignalResult("600519.SH", "golden_cross", "pattern", "buy", 0.70, "2026-04-30"),
        ],
        "000858.SZ": [
            SignalResult("000858.SZ", "super_trend", "trend", "buy", 0.65, "2026-04-30"),
            SignalResult("000858.SZ", "volume_climax", "volume", "buy", 0.50, "2026-04-30"),
        ],
        "002415.SZ": [
            SignalResult("002415.SZ", "ma_cross", "cross", "hold", 0.20, "2026-04-30"),
            SignalResult("002415.SZ", "rsi_signal", "osc", "hold", 0.15, "2026-04-30"),
        ],
    }

    with patch.object(engine.daily_orchestrator, "detect_all") as mock_d:
        mock_d.side_effect = lambda symbols, **kw: {
            s: round1_signals.get(s, []) for s in symbols
        }
        for symbol in ["600519.SH", "000858.SZ", "002415.SZ"]:
            sr = engine.scan(symbol, date="2026-04-30", time="09:35", run_daily=True)
            for u in sr.position_updates:
                text = OutputFormatter.format_position_update(u)
                for line in text.split("\n"):
                    print(f"  {line}")

    print()

    # ── 第2轮：SuperTrend 反转 → 触发 EXIT ──
    print("  >> 第2轮: SuperTrend 买入→卖出反转 → EXIT 清仓")

    round2_signals = {
        "600519.SH": [
            SignalResult("600519.SH", "super_trend", "trend", "sell", 0.85, "2026-04-30"),
            SignalResult("600519.SH", "macd_cross", "cross", "buy", 0.70, "2026-04-30"),
            SignalResult("600519.SH", "rsi_signal", "osc", "sell", 0.75, "2026-04-30"),
            SignalResult("600519.SH", "golden_cross", "pattern", "buy", 0.65, "2026-04-30"),
        ],
        "000858.SZ": [
            SignalResult("000858.SZ", "super_trend", "trend", "buy", 0.60, "2026-04-30"),
            SignalResult("000858.SZ", "volume_climax", "volume", "sell", 0.75, "2026-04-30"),
        ],
        "002415.SZ": [
            SignalResult("002415.SZ", "ma_cross", "cross", "buy", 0.45, "2026-04-30"),
        ],
    }

    with patch.object(engine.daily_orchestrator, "detect_all") as mock_d:
        mock_d.side_effect = lambda symbols, **kw: {
            s: round2_signals.get(s, []) for s in symbols
        }
        for symbol in ["600519.SH", "000858.SZ", "002415.SZ"]:
            sr = engine.scan(symbol, date="2026-04-30", time="10:30", run_daily=True)
            for u in sr.position_updates:
                if u.action != "HOLD":
                    text = OutputFormatter.format_position_update(u)
                    for line in text.split("\n"):
                        print(f"  {line}")

    print()

    # ── 第3轮: VWAP 跌破 + 分钟动量崩溃 → 分钟级别 ALERT ──
    print("  >> 第3轮: 分钟信号恶化 → 分钟级 ALERT / REDUCE")

    round3_minute = {
        "600519.SH": [
            # 模拟 VWAP 从 buy 变 sell
            __import__("analysis_v2.timing_engine.orchestrator",
                       fromlist=["SignalResult"]).SignalResult(
                "600519.SH", "vwap", "trend", "sell", 0.82, "2026-04-30 11:00"),
            __import__("analysis_v2.timing_engine.orchestrator",
                       fromlist=["SignalResult"]).SignalResult(
                "600519.SH", "intraday_momentum", "momentum", "sell", 0.88, "2026-04-30 11:00"),
            __import__("analysis_v2.timing_engine.orchestrator",
                       fromlist=["SignalResult"]).SignalResult(
                "600519.SH", "intraday_breakout", "breakout", "sell", 0.75, "2026-04-30 11:00"),
        ],
    }

    with patch.object(engine.minute_orchestrator, "detect_all") as mock_m:
        mock_m.side_effect = lambda symbols, **kw: {
            s: round3_minute.get(s, []) for s in symbols
        }
        # 第1次调用是第2轮已完成，现在第3轮需要2次调用
        # 手动调用 position_monitor
        pm = engine.position_monitor
        for symbol in ["600519.SH"]:
            sigs = round3_minute.get(symbol, [])
            pm.update_minute(sigs)  # 第1次：建立状态
            updates = pm.update_minute(sigs)  # 第2次：检测变化
            for u in updates:
                if u.action != "HOLD":
                    text = OutputFormatter.format_position_update(u)
                    for line in text.split("\n"):
                        print(f"  {line}")

    print()
    print("  风控监控完成")
    print("=" * 60)


if __name__ == "__main__":
    demo_position_risk()


# ── pytest 入口 ──────────────────────────────────────────

def test_position_risk():
    engine = TimingEngine(watchlist=["600519.SH"])
    engine.add_position(Position(symbol="600519.SH", entry_price=100.0, quantity=1000))

    # 第1轮: 建立状态
    sigs1 = [SignalResult("600519.SH", "super_trend", "trend", "buy", 0.80, "2026-04-30")]
    with patch.object(engine.daily_orchestrator, "detect_all") as mock_d:
        mock_d.return_value = {"600519.SH": sigs1}
        sr = engine.scan("600519.SH", date="2026-04-30", run_daily=True)
        assert len(sr.position_updates) >= 1
        assert sr.position_updates[0].action == "HOLD"

    # 第2轮: SuperTrend 反转 → EXIT
    sigs2 = [SignalResult("600519.SH", "super_trend", "trend", "sell", 0.85, "2026-04-30")]
    with patch.object(engine.daily_orchestrator, "detect_all") as mock_d:
        mock_d.return_value = {"600519.SH": sigs2}
        sr = engine.scan("600519.SH", date="2026-04-30", run_daily=True)
        actions = {u.action for u in sr.position_updates if u.action != "HOLD"}
        assert "EXIT" in actions, f"Expected EXIT, got {actions}"
