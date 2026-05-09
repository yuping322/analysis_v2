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
        hold_updates = [u for u in sr.position_updates if u.action == "HOLD"]
        assert len(hold_updates) >= 1, f"Expected at least one HOLD action, got {[u.action for u in sr.position_updates]}"

    # 第2轮: SuperTrend 反转 → EXIT
    sigs2 = [SignalResult("600519.SH", "super_trend", "trend", "sell", 0.85, "2026-04-30")]
    with patch.object(engine.daily_orchestrator, "detect_all") as mock_d:
        mock_d.return_value = {"600519.SH": sigs2}
        sr = engine.scan("600519.SH", date="2026-04-30", run_daily=True)
        actions = {u.action for u in sr.position_updates if u.action != "HOLD"}
        assert "EXIT" in actions, f"Expected EXIT, got {actions}"
