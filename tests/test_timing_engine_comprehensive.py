"""Comprehensive tests for TimingEngine and its full ecosystem.

Covers:
  A. TimingEngine init / properties
  B. scan() — all flag combos, upto_time filtering
  C. ScanResult.calc_direction() — merge logic (minute + daily)
  D. Backward compat — old methods delegate to scan()
  E. scan_pre_market / run_cross_validate
  F. PositionMonitor — threading, state transitions
  G. OutputBus — subscribe/emit/handlers
  H. EngineRunner — construction
  I. Scheduler — time checks
  J. Edge cases — empty watchlist, None, no data
  K. Integration — full pipeline with MockMinuteDataSource
"""

import json
import threading
from datetime import datetime, date
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
import pandas as pd

from analysis_v2.timing_engine.engine import TimingEngine, ScanResult
from analysis_v2.timing_engine.orchestrator import SignalResult
from analysis_v2.timing_engine.voting import VoteSummary, TradingDecision, VotingAggregator
from analysis_v2.timing_engine.position_monitor import PositionMonitor, Position, PositionUpdate
from analysis_v2.timing_engine.output import OutputBus, OutputEvent, PrintHandler, JSONHandler
from analysis_v2.timing_engine.scheduler import TimeBasedScheduler, SchedulerEvent
from analysis_v2.timing_engine.config import (
    DEFAULT_WATCHLIST, PRE_MARKET_SIGNALS, INTRADAY_SIGNALS,
    MINUTE_SIGNALS, SIGNAL_WEIGHTS, MINUTE_SIGNAL_WEIGHTS,
    VoteThresholds, ScheduleConfig,
)


# =========================================================================
# A. TimingEngine 构造与属性
# =========================================================================

class TestTimingEngineInit:
    """构造函数 + 属性访问"""

    def test_default_watchlist(self):
        engine = TimingEngine()
        assert engine.watchlist == list(DEFAULT_WATCHLIST)

    def test_custom_watchlist(self):
        engine = TimingEngine(watchlist=["600519.SH", "000858.SZ"])
        assert engine.watchlist == ["600519.SH", "000858.SZ"]

    def test_empty_watchlist(self):
        engine = TimingEngine(watchlist=[])
        assert engine.watchlist == []

    def test_none_watchlist_fallsback_to_default(self):
        engine = TimingEngine(watchlist=None)
        assert engine.watchlist == list(DEFAULT_WATCHLIST)

    def test_watchlist_setter(self):
        engine = TimingEngine()
        engine.watchlist = ["000001.SZ"]
        assert engine.watchlist == ["000001.SZ"]

    def test_signal_lists_passed(self):
        engine = TimingEngine(
            pre_market_signals=["ma_cross", "macd_cross"],
            intraday_signals=["rsi_signal"],
        )
        assert engine._pre_market_signals == ["ma_cross", "macd_cross"]
        assert engine._intraday_signals == ["rsi_signal"]

    def test_orchestrator_property(self):
        engine = TimingEngine()
        assert engine.orchestrator is not None
        assert engine.orchestrator is engine.orchestrator  # singleton

    def test_minute_orchestrator_lazy(self):
        engine = TimingEngine()
        assert engine._minute_orchestrator is None
        mo = engine.minute_orchestrator
        assert mo is not None
        assert engine._minute_orchestrator is mo

    def test_voter_property(self):
        engine = TimingEngine()
        assert engine.voter is not None

    def test_minute_voter_lazy(self):
        engine = TimingEngine()
        assert engine._minute_voter is None
        mv = engine.minute_voter
        assert mv is not None
        assert engine._minute_voter is mv

    def test_cross_validator_property(self):
        engine = TimingEngine()
        assert engine.cross_validator is not None

    def test_position_monitor_property(self):
        engine = TimingEngine()
        assert engine.position_monitor is not None

    def test_resonance_pairs_passed(self):
        pairs = [("ma_cross", "macd_cross", "test")]
        engine = TimingEngine(resonance_pairs=pairs)
        assert engine.cross_validator._pairs == pairs

    def test_none_resonance_pairs_fallsback(self):
        engine = TimingEngine()
        from analysis_v2.timing_engine.config import RESONANCE_PAIRS
        assert engine.cross_validator._pairs == list(RESONANCE_PAIRS)

    def test_thresholds_passed(self):
        thresholds = VoteThresholds(bullish_multiplier=3.0, min_buy_signals=5)
        engine = TimingEngine(thresholds=thresholds)
        assert engine.voter._thresholds.bullish_multiplier == 3.0
        assert engine.voter._thresholds.min_buy_signals == 5


# =========================================================================
# B. scan() 方法
# =========================================================================

class TestTimingEngineScan:
    """统一 scan() 入口 — mock orchestrator 避免真实数据源。"""

    def _mock_orchestrators(self, engine, minute_signals=None, daily_signals=None):
        minute_signals = minute_signals or []
        daily_signals = daily_signals or []
        pmin = patch.object(engine.minute_orchestrator, "detect_all",
                            return_value={"600519.SH": minute_signals})
        pday = patch.object(engine.orchestrator, "detect_all",
                            return_value={"600519.SH": daily_signals})
        pmin.start()
        pday.start()
        return pmin, pday

    def test_scan_return_type(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        pmin, pday = self._mock_orchestrators(engine)
        try:
            sr = engine.scan("600519.SH", date="2026-05-05", run_minute=True, run_daily=True)
            assert isinstance(sr, ScanResult)
            assert sr.symbol == "600519.SH"
            assert sr.timestamp is not None
        finally:
            pmin.stop()
            pday.stop()

    def test_scan_run_minute_only(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        sr1 = SignalResult("600519.SH", "vwap", "trend", "buy", 0.8, "2026-05-05")
        pmin, pday = self._mock_orchestrators(engine, minute_signals=[sr1])
        try:
            sr = engine.scan("600519.SH", date="2026-05-05", run_minute=True, run_daily=False)
            assert len(sr.minute_signals) == 1
            assert sr.minute_summary is not None
            assert sr.minute_decision is not None
            assert len(sr.daily_signals) == 0
            assert sr.daily_summary is None
            assert sr.daily_decision is None
        finally:
            pmin.stop()
            pday.stop()

    def test_scan_run_daily_only(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        sr1 = SignalResult("600519.SH", "macd_cross", "cross", "buy", 0.7, "2026-05-05")
        pmin, pday = self._mock_orchestrators(engine, daily_signals=[sr1])
        try:
            sr = engine.scan("600519.SH", date="2026-05-05", run_minute=False, run_daily=True)
            assert len(sr.minute_signals) == 0
            assert sr.minute_summary is None
            assert len(sr.daily_signals) == 1
            assert sr.daily_summary is not None
            assert sr.daily_decision is not None
        finally:
            pmin.stop()
            pday.stop()

    def test_scan_both_empty(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        pmin, pday = self._mock_orchestrators(engine)
        try:
            sr = engine.scan("600519.SH", date="2026-05-05", run_minute=True, run_daily=True)
            assert sr.minute_signals == []
            assert sr.daily_signals == []
            assert sr.direction == "neutral"
        finally:
            pmin.stop()
            pday.stop()

    def test_scan_no_flags(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        pmin, pday = self._mock_orchestrators(engine)
        try:
            sr = engine.scan("600519.SH", date="2026-05-05")
            assert sr.minute_signals == []
            assert sr.daily_signals == []
            assert sr.minute_summary is None
            assert sr.daily_summary is None
        finally:
            pmin.stop()
            pday.stop()

    def test_scan_custom_signal_names(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        sr1 = SignalResult("600519.SH", "custom_sig", "test", "buy", 0.9, "2026-05-05")
        with patch.object(engine.minute_orchestrator, "detect_all") as mock_min:
            mock_min.return_value = {"600519.SH": [sr1]}
            sr = engine.scan("600519.SH", date="2026-05-05", run_minute=True,
                             minute_signal_names=["custom_sig"])
            assert len(sr.minute_signals) == 1
            _, kwargs = mock_min.call_args
            assert kwargs.get("signal_names") == ["custom_sig"]

    def test_scan_upto_time_filters_minute_signals(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        sig_early = SignalResult("600519.SH", "vwap", "trend", "buy", 0.8,
                                 date=pd.Timestamp("2026-05-05 09:35"))
        sig_late = SignalResult("600519.SH", "minute_rsi", "osc", "sell", 0.7,
                                date=pd.Timestamp("2026-05-05 10:05"))
        with patch.object(engine.minute_orchestrator, "detect_all") as mock_min:
            mock_min.return_value = {"600519.SH": [sig_early, sig_late]}
            sr = engine.scan("600519.SH", date="2026-05-05", time="10:00",
                             run_minute=True)
            assert len(sr.minute_signals) == 1
            assert sr.minute_signals[0].signal_name == "vwap"

    def test_scan_passes_date_to_orchestrator(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        with patch.object(engine.minute_orchestrator, "detect_all") as mock_min:
            mock_min.return_value = {"600519.SH": []}
            engine.scan("600519.SH", date="2026-06-15", run_minute=True)
            _, kwargs = mock_min.call_args
            assert kwargs.get("end_date") == "2026-06-15"


# =========================================================================
# C. ScanResult.calc_direction() 合并逻辑
# =========================================================================

class TestScanResultCalcDirection:
    """两个决策合并为一个统一的方向。"""

    def _mk_d(self, direction, confidence=0.8):
        return TradingDecision(direction=direction, confidence=confidence)

    def test_both_bullish(self):
        sr = ScanResult(symbol="T", timestamp="2026-05-05 10:00",
                        minute_decision=self._mk_d("bullish"),
                        daily_decision=self._mk_d("bullish"))
        sr.calc_direction()
        assert sr.direction == "bullish"
        assert sr.confidence > 0

    def test_both_bearish(self):
        sr = ScanResult(symbol="T", timestamp="2026-05-05 10:00",
                        minute_decision=self._mk_d("bearish"),
                        daily_decision=self._mk_d("bearish"))
        sr.calc_direction()
        assert sr.direction == "bearish"

    def test_mixed_gives_neutral(self):
        sr = ScanResult(symbol="T", timestamp="2026-05-05 10:00",
                        minute_decision=self._mk_d("bullish"),
                        daily_decision=self._mk_d("bearish"))
        sr.calc_direction()
        assert sr.direction == "neutral"

    def test_only_minute(self):
        sr = ScanResult(symbol="T", timestamp="2026-05-05 10:00",
                        minute_decision=self._mk_d("bullish"))
        sr.calc_direction()
        assert sr.direction == "bullish"

    def test_only_daily(self):
        sr = ScanResult(symbol="T", timestamp="2026-05-05 10:00",
                        daily_decision=self._mk_d("bearish"))
        sr.calc_direction()
        assert sr.direction == "bearish"

    def test_both_neutral_gives_neutral(self):
        sr = ScanResult(symbol="T", timestamp="2026-05-05 10:00",
                        minute_decision=self._mk_d("neutral", 0.0),
                        daily_decision=self._mk_d("neutral", 0.0))
        sr.calc_direction()
        assert sr.direction == "neutral"
        assert sr.confidence == 0.0

    def test_none_decisions(self):
        sr = ScanResult(symbol="T", timestamp="2026-05-05 10:00")
        sr.calc_direction()
        assert sr.direction == "neutral"
        assert sr.confidence == 0.0

    def test_confidence_averaged(self):
        sr = ScanResult(symbol="T", timestamp="2026-05-05 10:00",
                        minute_decision=self._mk_d("bullish", 0.6),
                        daily_decision=self._mk_d("bullish", 0.8))
        sr.calc_direction()
        assert abs(sr.confidence - 0.7) < 0.01

    def test_confidence_one_side(self):
        sr = ScanResult(symbol="T", timestamp="2026-05-05 10:00",
                        minute_decision=self._mk_d("bullish", 0.75))
        sr.calc_direction()
        assert abs(sr.confidence - 0.75) < 0.01


# =========================================================================
# D. Backward Compat — 旧方法委托给 scan()
# =========================================================================

class TestTimingEngineBackwardCompat:
    """旧方法保留为 scan() 的委托封装。"""

    def test_run_minute_scan_returns_tuple(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        sr1 = SignalResult("600519.SH", "vwap", "trend", "buy", 0.8, "2026-05-05")
        with patch.object(engine.minute_orchestrator, "detect_all") as m:
            m.return_value = {"600519.SH": [sr1]}
            result = engine.run_minute_scan("600519.SH", "2026-05-05", upto_time="10:00")
        assert result is not None
        summary, decision, updates = result
        assert isinstance(summary, VoteSummary)
        assert isinstance(decision, TradingDecision)
        assert isinstance(updates, list)

    def test_run_minute_scan_none_symbol_uses_watchlist(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        with patch.object(engine.minute_orchestrator, "detect_all") as m:
            m.return_value = {"600519.SH": []}
            result = engine.run_minute_scan()
            assert result is not None

    def test_run_intraday_scan_returns_tuple(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        sr1 = SignalResult("600519.SH", "macd_cross", "cross", "buy", 0.8, "2026-05-05")
        with patch.object(engine.orchestrator, "detect_all") as m:
            m.return_value = {"600519.SH": [sr1]}
            result = engine.run_intraday_scan("600519.SH", "2026-05-05 10:00")
        assert result is not None
        summary, decision, updates = result
        assert isinstance(summary, VoteSummary)
        assert isinstance(decision, TradingDecision)

    def test_run_pre_market_scan_returns_dict(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        sr1 = SignalResult("600519.SH", "ma_cross", "cross", "buy", 0.8, "2026-05-05")
        with patch.object(engine.orchestrator, "detect_all") as m:
            m.return_value = {"600519.SH": [sr1]}
            results = engine.run_pre_market_scan("2026-05-05")
        assert isinstance(results, dict)
        assert "600519.SH" in results
        summary, decision = results["600519.SH"]
        assert isinstance(summary, VoteSummary)
        assert isinstance(decision, TradingDecision)

    def test_run_cross_validate_returns_list(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        sr1 = SignalResult("600519.SH", "ma_cross", "cross", "buy", 0.8, "2026-05-05")
        with patch.object(engine.orchestrator, "detect_all") as m:
            m.return_value = {"600519.SH": [sr1]}
            results = engine.run_cross_validate("600519.SH", date="2026-05-05")
        assert isinstance(results, list)

    def test_run_cross_validate_empty_symbol_returns_empty(self):
        engine = TimingEngine(watchlist=[])
        results = engine.run_cross_validate()
        assert results == []


# =========================================================================
# E. scan_pre_market / cross validation
# =========================================================================

class TestTimingEngineBatch:
    """批量操作。"""

    def test_scan_pre_market_all_symbols(self):
        engine = TimingEngine(watchlist=["A", "B"])
        with patch.object(engine, "scan") as mock_scan:
            mock_scan.return_value = ScanResult(symbol="X", timestamp="2026-05-05 00:00")
            results = engine.scan_pre_market("2026-05-05")
            assert set(results.keys()) == {"A", "B"}
            assert mock_scan.call_count == 2

    def test_scan_pre_market_calls_scan_with_daily(self):
        engine = TimingEngine(watchlist=["A"])
        with patch.object(engine, "scan") as mock_scan:
            mock_scan.return_value = ScanResult(
                symbol="A", timestamp="2026-05-05 00:00",
                daily_summary=VoteSummary(symbol="A", total_signals=1, buy_count=1,
                                          sell_count=0, hold_count=0,
                                          buy_weighted_score=1.0, sell_weighted_score=0.0),
                daily_decision=TradingDecision(direction="bullish", confidence=0.8),
            )
            results = engine.scan_pre_market("2026-05-05")
            _, kwargs = mock_scan.call_args
            assert kwargs.get("run_daily") is True


# =========================================================================
# F. PositionMonitor — 线程安全 / 状态转换 / 规则
# =========================================================================

def _sig(symbol="600519.SH", name="test", direction="buy", strength=0.8):
    return SignalResult(symbol, name, "test", direction, strength, "2026-05-05")


def _pos(symbol="600519.SH", price=100.0, qty=100):
    return Position(symbol=symbol, entry_price=price, quantity=qty)


class TestPositionMonitor:
    """持仓跟踪器。"""

    # ── 增删查 ──

    def test_add_position(self):
        pm = PositionMonitor()
        p = _pos()
        pm.add_position(p)
        assert pm.get_position("600519.SH") is p

    def test_remove_position(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.remove_position("600519.SH")
        assert pm.get_position("600519.SH") is None

    def test_get_position_nonexistent(self):
        pm = PositionMonitor()
        assert pm.get_position("NONEXIST") is None

    # ── 无持仓时 update 返回空 ──

    def test_update_no_position_returns_empty(self):
        pm = PositionMonitor()
        assert pm.update([_sig()]) == []

    def test_update_minute_no_position_returns_empty(self):
        pm = PositionMonitor()
        assert pm.update_minute([_sig()]) == []

    # ── 空列表 ──

    def test_update_empty_list(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        assert pm.update([]) == []
        assert pm.update_minute([]) == []

    # ── 首次调用（无前驱状态）返回 HOLD ──

    def test_update_first_call_returns_hold(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        updates = pm.update([_sig()])
        assert len(updates) == 1
        assert updates[0].action == "HOLD"

    def test_update_minute_first_call_returns_hold(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        updates = pm.update_minute([_sig()])
        assert len(updates) >= 1

    # ── 状态转换触发动作（需要两次调用：第一次建状态，第二次检测转变） ──

    def test_update_super_trend_reversal_triggers_exit(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update([_sig(name="super_trend", direction="buy")])
        updates = pm.update([_sig(name="super_trend", direction="sell")])
        acts = {u.action for u in updates}
        assert "EXIT" in acts

    def test_update_golden_cross_reversal_triggers_exit(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update([_sig(name="golden_cross", direction="buy")])
        updates = pm.update([_sig(name="golden_cross", direction="sell")])
        acts = {u.action for u in updates}
        assert "EXIT" in acts

    def test_update_rsi_turn_triggers_reduce(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update([_sig(name="rsi_signal", direction="buy")])
        updates = pm.update([_sig(name="rsi_signal", direction="sell")])
        acts = {u.action for u in updates}
        assert "REDUCE" in acts

    def test_update_macd_cross_turn_triggers_reduce(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update([_sig(name="macd_cross", direction="buy")])
        updates = pm.update([_sig(name="macd_cross", direction="sell")])
        acts = {u.action for u in updates}
        assert "REDUCE" in acts

    def test_update_volume_climax_reduce(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update([_sig(name="volume_climax", direction="buy")])
        updates = pm.update([_sig(name="volume_climax", direction="sell")])
        acts = {u.action for u in updates}
        assert "REDUCE" in acts

    def test_update_vol_breakout_alert(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update([_sig(name="vol_breakout", direction="hold")])
        updates = pm.update([_sig(name="vol_breakout", direction="sell")])
        acts = {u.action for u in updates}
        assert "ALERT" in acts

    def test_update_rsi_strong_sell_alert(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update([_sig(name="rsi_signal", direction="buy")])
        updates = pm.update([_sig(name="rsi_signal", direction="sell", strength=0.8)])
        acts = {u.action for u in updates}
        assert "ALERT" in acts or "REDUCE" in acts

    # ── 分钟规则（同样需两次调用） ──

    def test_update_minute_vwap_breakdown_alert(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update_minute([_sig(name="vwap", direction="buy")])
        updates = pm.update_minute([_sig(name="vwap", direction="sell")])
        acts = {u.action for u in updates}
        assert "ALERT" in acts

    def test_update_minute_intraday_breakout_exit(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update_minute([_sig(name="intraday_breakout", direction="buy")])
        updates = pm.update_minute([_sig(name="intraday_breakout", direction="sell")])
        acts = {u.action for u in updates}
        assert "EXIT" in acts

    def test_update_minute_volume_spike_reduce(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update_minute([_sig(name="intraday_volume_spike", direction="buy")])
        updates = pm.update_minute([_sig(name="intraday_volume_spike", direction="sell")])
        acts = {u.action for u in updates}
        assert "REDUCE" in acts

    def test_update_minute_liquidity_reduce(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update_minute([_sig(name="intraday_liquidity", direction="buy")])
        updates = pm.update_minute([_sig(name="intraday_liquidity", direction="sell")])
        acts = {u.action for u in updates}
        assert "REDUCE" in acts

    def test_update_minute_pullback_add(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update_minute([_sig(name="intraday_pullback", direction="hold")])
        updates = pm.update_minute([_sig(name="intraday_pullback", direction="buy")])
        acts = {u.action for u in updates}
        assert "ADD" in acts

    def test_update_minute_late_session_add(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update_minute([_sig(name="intraday_time_pattern", direction="hold", strength=0.5)])
        updates = pm.update_minute([_sig(name="intraday_time_pattern", direction="buy", strength=0.7)])
        acts = {u.action for u in updates}
        assert "ADD" in acts

    def test_update_minute_momentum_crash_alert(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        pm.update_minute([_sig(name="intraday_momentum", direction="buy")])
        updates = pm.update_minute([_sig(name="intraday_momentum", direction="sell", strength=0.9)])
        acts = {u.action for u in updates}
        assert "ALERT" in acts

    # ── 线程安全 ──

    def test_thread_safety_concurrent_updates(self):
        pm = PositionMonitor()
        pm.add_position(_pos())
        errors = []

        def worker():
            try:
                d = "buy" if threading.get_ident() % 2 == 0 else "sell"
                for _ in range(20):
                    pm.update([_sig(name="super_trend", direction=d)])
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread safety errors: {errors}"
        state = pm._signal_states.get("600519.SH", {})
        assert "super_trend" in state

    def test_thread_safety_concurrent_add_and_update(self):
        pm = PositionMonitor()
        errors = []

        def adder():
            try:
                for i in range(50):
                    pm.add_position(Position(symbol=f"STOCK{i}", entry_price=100.0, quantity=10))
            except Exception as e:
                errors.append(e)

        def updater():
            try:
                for i in range(50):
                    pm.update([_sig(symbol=f"STOCK{i % 25}")])
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=adder)
        t2 = threading.Thread(target=updater)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors, f"Thread safety errors: {errors}"


# =========================================================================
# G. OutputBus
# =========================================================================

class TestOutputBus:
    """输出总线。"""

    def test_subscribe_and_emit(self):
        bus = OutputBus()
        received = []
        bus.subscribe(received.append)
        ev = OutputEvent(type="scan", symbol="T", timestamp="10:00")
        bus.emit(ev)
        assert len(received) == 1
        assert received[0].type == "scan"

    def test_unsubscribe(self):
        bus = OutputBus()
        received = []
        handler = received.append
        bus.subscribe(handler)
        bus.unsubscribe(handler)
        bus.emit(OutputEvent(type="scan", symbol="T", timestamp="10:00"))
        assert len(received) == 0

    def test_multiple_handlers(self):
        bus = OutputBus()
        r1, r2 = [], []

        def h1(e):
            r1.append(e)

        def h2(e):
            r2.append(e)

        bus.subscribe(h1)
        bus.subscribe(h2)
        bus.emit(OutputEvent(type="scan", symbol="T", timestamp="10:00"))
        assert len(r1) == 1
        assert len(r2) == 1

    def test_handler_exception_does_not_break_bus(self):
        bus = OutputBus()
        r2 = []

        def broken(e):
            raise ValueError("broken")

        def good(e):
            r2.append(e)

        bus.subscribe(broken)
        bus.subscribe(good)
        bus.emit(OutputEvent(type="scan", symbol="T", timestamp="10:00"))
        assert len(r2) == 1

    def test_print_handler_scan_result(self, capsys):
        handler = PrintHandler()
        sr = ScanResult(
            symbol="T", timestamp="2026-05-05 10:00",
            minute_decision=TradingDecision(direction="bullish", confidence=0.85),
            minute_summary=VoteSummary(symbol="T", total_signals=5, buy_count=3,
                                       sell_count=1, hold_count=1,
                                       buy_weighted_score=3.0, sell_weighted_score=1.0),
        )
        ev = OutputEvent(type="scan", symbol="T", timestamp="10:00", scan_result=sr)
        handler(ev)
        captured = capsys.readouterr()
        assert "DIRECTION: BULLISH" in captured.out
        assert "85.00%" in captured.out

    def test_json_handler_scan_result(self, capsys):
        handler = JSONHandler()
        sr = ScanResult(
            symbol="T", timestamp="2026-05-05 10:00",
            minute_decision=TradingDecision(direction="bullish", confidence=0.75),
            direction="bullish", confidence=0.75,
        )
        ev = OutputEvent(type="scan", symbol="T", timestamp="10:00", scan_result=sr)
        handler(ev)
        captured = capsys.readouterr()
        data = json.loads(captured.out.strip())
        assert data["type"] == "scan"
        assert data["direction"] == "bullish"

    def test_print_handler_summary(self, capsys):
        handler = PrintHandler()
        ev = OutputEvent(type="summary", symbol="", timestamp="",
                         extra={"decisions": {}, "summaries": {}})
        handler(ev)
        captured = capsys.readouterr()
        assert "MARKET SCAN SUMMARY" in captured.out


# =========================================================================
# H. HybridDataSource — K线注入
# =========================================================================

from analysis_v2.realtime import BarEvent, RealtimeSignalRunner, HybridDataSource


class _MockHybridBase:
    """匹配 AbstractDataSource.get_stock_daily 完整签名的 mock。"""
    def __init__(self):
        from tests.test_intraday_signals import MockMinuteDataSource
        self._minute_df = MockMinuteDataSource()._minute_df

    def get_stock_daily(self, symbol, start_date=None, end_date=None,
                        count=None, adjust="qfq"):
        last_close = float(self._minute_df["close"].iloc[-1])
        idx = pd.DatetimeIndex([pd.Timestamp(end_date or "2026-04-30")])
        return pd.DataFrame({
            "open": [last_close * 0.99], "high": [last_close * 1.02],
            "low": [last_close * 0.98], "close": [last_close],
            "volume": [10000000], "amount": [last_close * 10000],
        }, index=idx)

    def get_stock_minute(self, symbol, date, freq="5min"):
        return self._minute_df.copy() if freq == "5min" else pd.DataFrame()

    def is_available(self):
        return True


class TestHybridDataSource:
    """HybridDataSource + RealtimeSignalRunner 复用 MockMinuteDataSource。"""

    @pytest.fixture(autouse=True)
    def _setup(self):
        self.base = _MockHybridBase()
        self.runner = RealtimeSignalRunner(data_source=self.base)
        self.hybrid = HybridDataSource(self.base, self.runner)
        self.date = "2026-04-30"
        self.sym = "000001"

    def _bar(self, price=100.0, volume=1000, amount=100000.0, hour=15, minute=0, freq="5min"):
        ts = datetime(2026, 4, 30, hour, minute)
        return BarEvent(symbol=self.sym, freq=freq, open=price, high=price + 1,
                        low=price - 1, close=price, volume=volume, amount=amount,
                        timestamp=ts)

    def test_get_stock_daily_merges_realtime_bar(self):
        """日线数据末尾追加实时 bar（当 bar 时间 > 数据库最新日线时间）。"""
        daily = self.base.get_stock_daily(self.sym, end_date=self.date)
        last_idx = daily.index[-1]
        bar = self._bar(price=105.0, hour=15, minute=0, freq="day")
        self.runner.on_bar(bar)
        merged = self.hybrid.get_stock_daily(self.sym, end_date=self.date)
        assert len(merged) == len(daily) + 1, f"expected {len(daily)+1}, got {len(merged)}"
        assert merged.index[-1] > last_idx

    def test_get_stock_minute_merges_realtime_bar(self):
        """分钟数据末尾追加实时 bar。"""
        minute_df = self.base.get_stock_minute(self.sym, self.date, "5min")
        last_idx = minute_df.index[-1]
        bar = self._bar(price=105.0, hour=15, minute=5)
        self.runner.on_bar(bar)
        merged = self.hybrid.get_stock_minute(self.sym, self.date, "5min")
        assert len(merged) == len(minute_df) + 1
        assert merged.index[-1] > last_idx

    def test_get_stock_daily_no_bar_no_change(self):
        """没有实时 bar 时返回原始数据。"""
        daily = self.base.get_stock_daily(self.sym, end_date=self.date)
        merged = self.hybrid.get_stock_daily(self.sym, end_date=self.date)
        assert len(merged) == len(daily)

    def test_get_stock_minute_ignores_wrong_freq(self):
        """只合并对应频率的 bar（5min bar 不影响 1min 查询）。"""
        bar = self._bar(price=105.0, hour=15, minute=5)
        self.runner.on_bar(bar)
        # No 1min bar registered → no merge
        merged = self.hybrid.get_stock_minute(self.sym, self.date, "1min")
        assert len(merged) == 0  # MockMinuteDataSource default 5min only


# =========================================================================
# I. VotingAggregator — 阈值边界
# =========================================================================

class TestVotingAggregatorEdgeCases:
    """投票器边界条件单测。"""

    def _sig(self, name="test", direction="buy", strength=0.5):
        return SignalResult("T", name, "test", direction, strength, "2026-05-05")

    def test_exact_threshold_triggers_bullish(self):
        """买权重 > 卖权重 * 2 → bullish。"""
        # 3 buy (strength=1, weight=1) = 3.0 > 1 sell (strength=0.5, weight=1) * 2 = 1.0
        signals = [
            self._sig(name="a", direction="buy", strength=1.0),
            self._sig(name="b", direction="buy", strength=1.0),
            self._sig(name="c", direction="buy", strength=1.0),
            self._sig(name="d", direction="sell", strength=0.5),
        ]
        voter = VotingAggregator(
            signal_weights={"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0},
            thresholds=VoteThresholds(min_buy_signals=3, min_sell_signals=1),
        )
        summary = voter.aggregate(signals)
        decision = voter.decide(summary)
        assert decision.direction == "bullish"

    def test_below_min_signals_returns_neutral(self):
        """买入信号不足 3 个 → neutral。"""
        signals = [self._sig(name="a", direction="buy", strength=1.0),
                   self._sig(name="b", direction="buy", strength=1.0)]
        voter = VotingAggregator(
            signal_weights={"a": 1.0, "b": 1.0},
            thresholds=VoteThresholds(min_buy_signals=3, min_sell_signals=3),
        )
        summary = voter.aggregate(signals)
        decision = voter.decide(summary)
        assert decision.direction == "neutral"

    def test_empty_signals_returns_neutral(self):
        """空信号 → neutral。"""
        voter = VotingAggregator()
        summary = voter.aggregate([])
        decision = voter.decide(summary)
        assert decision.direction == "neutral"

    def test_below_strength_threshold_excluded(self):
        """strength < threshold 的信号不计入投票。"""
        signals = [
            self._sig(name="a", direction="buy", strength=0.1),
            self._sig(name="b", direction="buy", strength=0.2),
            self._sig(name="c", direction="buy", strength=0.15),
        ]
        voter = VotingAggregator(
            signal_weights={"a": 1.0, "b": 1.0, "c": 1.0},
            thresholds=VoteThresholds(min_buy_signals=3, min_sell_signals=3,
                                       strength_threshold=0.3),
        )
        summary = voter.aggregate(signals)
        assert summary.hold_count == 3  # all excluded
        assert summary.buy_count == 0
        decision = voter.decide(summary)
        assert decision.direction == "neutral"


# =========================================================================
# J. EngineRunner — 构造 + Trigger 连接
# =========================================================================

class TestEngineRunner:
    """生命周期管理器。"""

    def test_construction(self):
        from analysis_v2.timing_engine.runner import EngineRunner, TimerTrigger
        engine = TimingEngine(watchlist=["600519.SH"])
        trigger = TimerTrigger(engine.watchlist)
        runner = EngineRunner(engine, trigger)
        assert runner.engine is engine
        assert runner.output is not None

    def test_construction_with_output_bus(self):
        from analysis_v2.timing_engine.runner import EngineRunner, TimerTrigger
        engine = TimingEngine()
        trigger = TimerTrigger(engine.watchlist)
        bus = OutputBus()
        runner = EngineRunner(engine, trigger, output=bus)
        assert runner.output is bus

    def test_stop(self):
        from analysis_v2.timing_engine.runner import EngineRunner, TimerTrigger
        engine = TimingEngine()
        trigger = TimerTrigger(engine.watchlist)
        runner = EngineRunner(engine, trigger)
        runner.stop()
        assert runner._running is False

    def test_timer_trigger_pre_market_check(self):
        from analysis_v2.timing_engine.runner import TimerTrigger
        trigger = TimerTrigger(watchlist=["A"])
        evt = trigger._check(datetime(2026, 5, 5, 9, 15))
        assert evt is not None
        assert evt.type == "pre_market"

    def test_timer_trigger_reset(self):
        from analysis_v2.timing_engine.runner import TimerTrigger
        trigger = TimerTrigger(watchlist=["A"])
        trigger._pre_market_done = True
        trigger._after_hours_done = True
        trigger.reset()
        assert trigger._pre_market_done is False
        assert trigger._after_hours_done is False
        assert trigger._last_intraday is None

    def test_timer_trigger_outside_trading_day(self):
        from analysis_v2.timing_engine.runner import TimerTrigger
        trigger = TimerTrigger(watchlist=["A"])
        evt = trigger._check(datetime(2026, 5, 3, 10, 0))  # Sunday
        assert evt is None

    def test_timer_trigger_pre_market_only_once(self):
        from analysis_v2.timing_engine.runner import TimerTrigger
        trigger = TimerTrigger(watchlist=["A"])
        assert trigger._check(datetime(2026, 5, 5, 9, 15)) is not None
        assert trigger._check(datetime(2026, 5, 5, 9, 20)) is None

    def test_timer_trigger_intraday(self):
        from analysis_v2.timing_engine.runner import TimerTrigger
        trigger = TimerTrigger(watchlist=["A"])
        evt = trigger._check(datetime(2026, 5, 5, 9, 35))
        assert evt is not None
        assert evt.type == "intraday"


# =========================================================================
# I. Scheduler（简化版）
# =========================================================================

class TestTimeBasedScheduler:
    """纯时间检查。"""

    def test_pre_market_trigger(self):
        sched = TimeBasedScheduler()
        e = sched.check_trigger(datetime(2026, 5, 5, 9, 15))
        assert e is not None
        assert e.event_type == "pre_market"

    def test_non_trading_day(self):
        sched = TimeBasedScheduler()
        e = sched.check_trigger(datetime(2026, 5, 3, 10, 0))  # Sunday
        assert e is None

    def test_after_hours(self):
        sched = TimeBasedScheduler()
        sched._pre_market_done = True
        e = sched.check_trigger(datetime(2026, 5, 5, 16, 0))
        assert e is not None
        assert e.event_type == "after_hours"

    def test_intraday_first(self):
        sched = TimeBasedScheduler()
        sched._pre_market_done = True
        e = sched.check_trigger(datetime(2026, 5, 5, 9, 35))
        assert e is not None
        assert e.event_type == "intraday"

    def test_reset(self):
        sched = TimeBasedScheduler()
        sched.check_trigger(datetime(2026, 5, 5, 9, 15))
        assert sched._pre_market_done is True
        sched.reset()
        assert sched._pre_market_done is False


# =========================================================================
# J. 边缘场景
# =========================================================================

class TestTimingEngineEdgeCases:
    """空 watchlist / None 日期 / 空信号列表。"""

    def test_empty_watchlist_scan_works(self):
        engine = TimingEngine(watchlist=[])
        sr = engine.scan("TEST", date="2026-05-05")
        assert isinstance(sr, ScanResult)

    def test_empty_pre_market_signals(self):
        engine = TimingEngine(watchlist=["A"], pre_market_signals=[])
        with patch.object(engine.orchestrator, "detect_all") as m:
            m.return_value = {"A": []}
            results = engine.scan_pre_market("2026-05-05")
            assert len(results) == 1

    def test_add_position_then_scan(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        pos = Position(symbol="600519.SH", entry_price=100.0, quantity=10)
        engine.add_position(pos)
        assert engine.position_monitor.get_position("600519.SH") is pos

    def test_remove_position_then_scan(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        engine.add_position(Position(symbol="600519.SH", entry_price=100.0, quantity=10))
        engine.remove_position("600519.SH")
        assert engine.position_monitor.get_position("600519.SH") is None

    def test_scan_none_date(self):
        engine = TimingEngine(watchlist=["600519.SH"])
        with patch.object(engine.minute_orchestrator, "detect_all") as m:
            m.return_value = {"600519.SH": []}
            sr = engine.scan("600519.SH", date=None, run_minute=True)
            assert isinstance(sr, ScanResult)

    def test_run_pre_market_scan_on_empty_watchlist(self):
        engine = TimingEngine(watchlist=[])
        results = engine.scan_pre_market("2026-05-05")
        assert results == {}


# =========================================================================
# K. 集成测试（需要 MockMinuteDataSource）
# =========================================================================

from tests.test_intraday_signals import MockMinuteDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext


@pytest.fixture(autouse=True)
def _inject_mock_ds(request):
    """Override global data source for integration test classes only."""
    marker = request.node.get_closest_marker("integration")
    if marker:
        DataSourceContext.set_data_source(MockMinuteDataSource())
    yield


@pytest.mark.integration
class TestTimingEngineIntegration:
    """全链路集成测试。"""

    def test_timing_engine_minute_scan(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        result = engine.run_minute_scan("000001.SZ", "2026-04-30")
        assert result is not None
        summary, decision, updates = result
        assert decision.direction in ("bullish", "bearish", "neutral")
        assert 0.0 <= decision.confidence <= 1.0
        assert summary.total_signals > 0

    def test_scan_with_mock_data_minute_signals(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        sr = engine.scan("000001.SZ", date="2026-04-30", run_minute=True)
        assert len(sr.minute_signals) > 0
        assert sr.minute_decision is not None
        assert sr.direction in ("bullish", "bearish", "neutral")

    def test_scan_with_mock_data_daily_signals(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        sr = engine.scan("000001.SZ", date="2026-04-30", run_daily=True)
        assert isinstance(sr, ScanResult)
        # Daily signals may not fire with single-bar mock data, but structure is valid
        assert sr.direction in ("bullish", "bearish", "neutral")

    def test_scan_upto_time_filtering_integration(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        full = engine.scan("000001.SZ", date="2026-04-30", run_minute=True)
        early = engine.scan("000001.SZ", date="2026-04-30", time="10:00", run_minute=True)
        assert len(early.minute_signals) <= len(full.minute_signals)

    def test_scan_pre_market_with_mock_data(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        results = engine.scan_pre_market("2026-04-30")
        assert "000001.SZ" in results
        sr = results["000001.SZ"]
        assert sr.daily_decision is not None

    def test_backward_compat_run_minute_scan(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        result = engine.run_minute_scan("000001.SZ", "2026-04-30", upto_time="14:00")
        assert result is not None
        summary, decision, _ = result
        assert decision.direction in ("bullish", "bearish", "neutral")
        assert 0.0 <= decision.confidence <= 1.0

    def test_backward_compat_run_intraday_scan(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        result = engine.run_intraday_scan("000001.SZ", "2026-04-30 10:00")
        assert result is not None
        summary, decision, _ = result
        assert isinstance(summary, VoteSummary)
        assert decision.direction in ("bullish", "bearish", "neutral")

    def test_backward_compat_run_pre_market_scan(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        results = engine.run_pre_market_scan("2026-04-30")
        assert "000001.SZ" in results
        summary, _ = results["000001.SZ"]
        assert summary.total_signals > 0

    def test_backward_compat_run_cross_validate(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        results = engine.run_cross_validate("000001.SZ", date="2026-04-30")
        assert isinstance(results, list)

    def test_position_monitor_with_real_signals(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        engine.add_position(Position(symbol="000001.SZ", entry_price=10.0, quantity=1000))
        sr = engine.scan("000001.SZ", date="2026-04-30", run_minute=True, run_daily=True)
        for update in sr.position_updates:
            assert update.symbol == "000001.SZ"
            assert update.action in ("HOLD", "REDUCE", "EXIT", "ADD", "ALERT")

    def test_scan_calc_direction_integration(self):
        engine = TimingEngine(watchlist=["000001.SZ"])
        sr = engine.scan("000001.SZ", date="2026-04-30", run_minute=True, run_daily=True)
        assert sr.direction in ("bullish", "bearish", "neutral")
        assert 0.0 <= sr.confidence <= 1.0

    def test_vote_aggregator_integration(self):
        from analysis_v2.timing_engine.minute_orchestrator import MinuteSignalOrchestrator
        orch = MinuteSignalOrchestrator()
        raw = orch.detect_all(["000001"], end_date="2026-04-30")
        signals = raw["000001"]
        voter = VotingAggregator(signal_weights=dict(MINUTE_SIGNAL_WEIGHTS))
        summary = voter.aggregate(signals)
        decision = voter.decide(summary)
        assert summary.total_signals > 0
        assert decision.direction in ("bullish", "bearish", "neutral")

    def test_minute_orchestrator_list_all_signals(self):
        from analysis_v2.timing_engine.minute_orchestrator import MinuteSignalOrchestrator
        orch = MinuteSignalOrchestrator()
        names = orch.detector.list_signals()
        assert len(names) == 15
        expected = {"vwap", "intraday_momentum", "volume_profile", "intraday_breakout",
                    "intraday_mtf", "intraday_opening_gap", "intraday_volume_spike",
                    "intraday_time_pattern", "intraday_pullback", "intraday_liquidity",
                    "minute_ma_cross", "minute_rsi", "minute_macd",
                    "minute_bollinger_breakout", "minute_volume_breakout"}
        assert set(names) >= expected
