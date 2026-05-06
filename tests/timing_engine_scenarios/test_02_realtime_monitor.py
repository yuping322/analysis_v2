"""场景2: 盘中实时监控 — 端到端示例

模拟通达信 K 线驱动模式：BarTrigger 产生 bar 事件 →
EngineRunner 执行 scan() → OutputBus 输出结果。

运行:
    python tests/timing_engine_scenarios/test_02_realtime_monitor.py
    pytest tests/timing_engine_scenarios/test_02_realtime_monitor.py -v
"""

import sys
from pathlib import Path

_proj_root = str(Path(__file__).resolve().parents[2])
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

import datetime
from unittest.mock import patch

from analysis_v2.timing_engine import (
    TimingEngine, ScanResult,
    OutputBus, PrintHandler, JSONHandler, OutputEvent,
)
from analysis_v2.timing_engine.runner import EngineRunner
from analysis_v2.data.abstract_data_source import DataSourceContext
from tests.test_intraday_signals import MockMinuteDataSource

DataSourceContext.set_data_source(MockMinuteDataSource())

# ── 构造一个简单的 trigger，手动发射事件 ─────────────────
class ManualTrigger:
    """不阻塞的 trigger，通过外部调用 dispatch 产生事件。"""
    def __init__(self):
        self._on_event = None

    def start(self, on_event):
        self._on_event = on_event

    def stop(self):
        pass

    def dispatch(self, event_type, timestamp, symbol=None, description=""):
        if self._on_event:
            from analysis_v2.timing_engine.runner import TriggerEvent
            self._on_event(TriggerEvent(
                type=event_type,
                timestamp=timestamp,
                symbol=symbol,
                description=description,
            ))


def demo_realtime_monitor():
    """端到端盘中实时监控演示"""
    engine = TimingEngine(watchlist=["600519.SH", "000858.SZ"])

    # 注入模拟的日线信号结果（MockMinuteDataSource 日线数据不足）
    FAKE_DAILY = {
        "600519.SH": [
            __import__("analysis_v2.timing_engine.orchestrator",
                       fromlist=["SignalResult"]).SignalResult(
                "600519.SH", "ma_cross", "cross", "buy", 0.75, "2026-04-30"),
        ],
        "000858.SZ": [
            __import__("analysis_v2.timing_engine.orchestrator",
                       fromlist=["SignalResult"]).SignalResult(
                "000858.SZ", "ma_cross", "cross", "sell", 0.70, "2026-04-30"),
        ],
    }

    trigger = ManualTrigger()
    bus = OutputBus()
    bus.subscribe(PrintHandler())
    runner = EngineRunner(engine, trigger, output=bus)
    trigger.start(runner._on_trigger_event)  # 注册回调

    # 用 patch 避免日线信号被空数据拉低
    with patch.object(engine.daily_orchestrator, "detect_all") as mock_daily:
        mock_daily.side_effect = lambda symbols, **kw: {
            s: FAKE_DAILY.get(s, []) for s in symbols
        }

        print("=" * 60)
        print("  场景2: 盘中实时监控 — K线驱动择时")
        print("=" * 60)

        now = datetime.datetime(2026, 4, 30, 9, 35)

        # 事件1: 盘前扫描
        print("\n  >> [09:00] 盘前扫描...")
        trigger.dispatch("pre_market", now.replace(hour=9, minute=0),
                         description="盘前全量扫描")

        # 事件2: 第1根 5min Bar 完成 (09:35)
        print("\n  >> [09:35] 第1根 5min Bar 完成...")
        trigger.dispatch("bar", now, symbol="600519.SH",
                         description="5min bar completed")
        trigger.dispatch("bar", now, symbol="000858.SZ",
                         description="5min bar completed")

        # 事件3: 第2根 5min Bar (09:40)
        print("\n  >> [09:40] 第2根 5min Bar 完成...")
        trigger.dispatch("bar", now.replace(minute=40), symbol="600519.SH")
        trigger.dispatch("bar", now.replace(minute=40), symbol="000858.SZ")

        # 事件4: 盘中定时扫描 (10:30)
        print("\n  >> [10:30] 盘中定时扫描...")
        trigger.dispatch("intraday", now.replace(hour=10, minute=30))

        # 事件5: 盘后汇总
        print("\n  >> [15:30] 盘后汇总...")
        trigger.dispatch("after_hours", now.replace(hour=15, minute=30),
                         description="盘后汇总")

        print("\n" + "=" * 60)
        print("  监控完成 — 共触发 7 个事件")
        print("=" * 60)

    # 清理：确保 trigger 被 stop
    runner.stop()


if __name__ == "__main__":
    demo_realtime_monitor()


# ── pytest 入口 ──────────────────────────────────────────

def test_realtime_monitor():
    from analysis_v2.timing_engine.orchestrator import SignalResult
    engine = TimingEngine(watchlist=["600519.SH"])
    trigger = ManualTrigger()
    bus = OutputBus()
    events = []
    bus.subscribe(lambda e: events.append(e))
    runner = EngineRunner(engine, trigger, output=bus)
    trigger.start(runner._on_trigger_event)  # 注册回调

    mock_sig = SignalResult("600519.SH", "ma_cross", "cross", "buy", 0.75, "2026-04-30")

    now = datetime.datetime(2026, 4, 30, 9, 0)
    with patch.object(engine.daily_orchestrator, "detect_all",
                       return_value={"600519.SH": [mock_sig]}):
        trigger.dispatch("pre_market", now)
    assert len(events) >= 1, "pre_market event should produce output"

    with patch.object(engine.daily_orchestrator, "detect_all",
                       return_value={"600519.SH": [mock_sig]}):
        trigger.dispatch("bar", now.replace(hour=9, minute=35), symbol="600519.SH")
    assert len(events) >= 2, "bar event should produce output"

    runner.stop()
    assert runner._running is False
