"""End-to-end integration tests for the minute-level signal pipeline.

Tests the full flow: MockMinuteDataSource -> signal detect -> MinuteSignalOrchestrator
-> VotingAggregator -> TradingDecision.
"""

from analysis_v2.timing_engine.config import MINUTE_SIGNALS

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch

from tests.test_intraday_signals import MockMinuteDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext


# Fixture: inject mock data source into global context for all tests
@pytest.fixture(autouse=True)
def inject_mock_datasource():
    """Override global data source with MockMinuteDataSource for all tests."""
    mock_ds = MockMinuteDataSource()
    DataSourceContext.set_data_source(mock_ds)
    yield
    # Clean up is optional — other tests will reset if needed


def test_minute_orchestrator_detect_all():
    """Verify MinuteSignalOrchestrator detects signals on mock data."""
    from analysis_v2.timing_engine.orchestrator import SignalOrchestrator
    orch = SignalOrchestrator(MINUTE_SIGNALS)
    results = orch.detect_all(["000001"], end_date="2026-04-30")
    assert "000001" in results
    assert len(results["000001"]) > 0


def test_minute_orchestrator_specific_signals():
    """Verify orchestrator can run a subset of signals."""
    from analysis_v2.timing_engine.orchestrator import SignalOrchestrator
    orch = SignalOrchestrator(MINUTE_SIGNALS)
    results = orch.detect_all(["000001"], signal_names=["vwap", "minute_rsi"], end_date="2026-04-30")
    assert "000001" in results
    for r in results["000001"]:
        assert r.signal_name in ("vwap", "minute_rsi")
        assert r.direction in ("buy", "sell", "hold")


def test_timing_engine_minute_scan():
    """Verify TimingEngine.run_minute_scan returns valid decision."""
    from analysis_v2.timing_engine import TimingEngine
    engine = TimingEngine(watchlist=["000001.SZ"])
    result = engine.run_minute_scan("000001.SZ", "2026-04-30")
    assert result is not None
    summary, decision, position_updates = result
    assert hasattr(decision, "direction")
    assert decision.direction in ("bullish", "bearish", "neutral")
    assert 0.0 <= decision.confidence <= 1.0
    assert summary.total_signals > 0
    assert summary.buy_count + summary.sell_count + summary.hold_count == summary.total_signals


def test_minute_orchestrator_list_signals():
    """Verify all 10 minute signals are registered."""
    from analysis_v2.timing_engine.orchestrator import SignalOrchestrator
    orch = SignalOrchestrator(MINUTE_SIGNALS)
    signals = orch.detector.list_signals()
    assert len(signals) == 15
    expected = {"vwap", "intraday_momentum", "volume_profile", "intraday_breakout", "intraday_mtf",
                "intraday_opening_gap", "intraday_volume_spike", "intraday_time_pattern",
                "intraday_pullback", "intraday_liquidity",
                "minute_ma_cross", "minute_rsi", "minute_macd", "minute_bollinger_breakout", "minute_volume_breakout"}
    assert set(signals) >= expected


def test_minute_scan_empty_data():
    """Verify minute scan handles gracefully (signals just return no data for empty sources)."""
    from analysis_v2.timing_engine.orchestrator import SignalOrchestrator
    orch = SignalOrchestrator(MINUTE_SIGNALS)
    results = orch.detect_all(["000001"], end_date="2099-01-01")
    assert "000001" in results


def test_config_minute_signals():
    """Verify MINUTE_SIGNALS config is correctly defined."""
    from analysis_v2.timing_engine.config import MINUTE_SIGNALS, MINUTE_SIGNAL_WEIGHTS, MINUTE_RESONANCE_PAIRS
    assert len(MINUTE_SIGNALS) == 15
    assert len(MINUTE_SIGNAL_WEIGHTS) == 15
    assert len(MINUTE_RESONANCE_PAIRS) >= 3


def test_minute_scan_with_voting():
    """Verify full pipeline: detect -> vote -> decide produces consistent output."""
    from analysis_v2.timing_engine import VotingAggregator, MINUTE_SIGNAL_WEIGHTS
    from analysis_v2.timing_engine.orchestrator import SignalOrchestrator

    orch = SignalOrchestrator(MINUTE_SIGNALS)
    results = orch.detect_all(["000001"], end_date="2026-04-30")
    assert "000001" in results
    signal_results = results["000001"]

    voter = VotingAggregator(signal_weights=dict(MINUTE_SIGNAL_WEIGHTS))
    summary = voter.aggregate(signal_results)
    decision = voter.decide(summary)

    assert summary.total_signals > 0
    assert summary.buy_count >= 0
    assert summary.sell_count >= 0
    assert summary.buy_count + summary.sell_count == summary.total_signals
    assert decision.direction in ("bullish", "bearish", "neutral")


def test_minute_orchestrator_correct_dtype():
    """Verify signal detect returns proper numeric types, not strings."""
    from analysis_v2.timing_engine.orchestrator import SignalOrchestrator
    orch = SignalOrchestrator(MINUTE_SIGNALS)
    results = orch.detect_all(["000001"], signal_names=["vwap", "minute_rsi"], end_date="2026-04-30")
    for r in results.get("000001", []):
        assert isinstance(r.strength, float)
        assert r.direction in ("buy", "sell", "hold")


def test_minute_scan_upto_time_filtering():
    """Verify upto_time filtering: earlier time shows fewer sell signals (mock data has late selloff)."""
    from analysis_v2.timing_engine import TimingEngine
    engine = TimingEngine(watchlist=["000001.SZ"])

    full = engine.run_minute_scan("000001.SZ", "2026-04-30")
    early = engine.run_minute_scan("000001.SZ", "2026-04-30", upto_time="10:00")
    midday = engine.run_minute_scan("000001.SZ", "2026-04-30", upto_time="13:00")

    assert full is not None
    assert early is not None
    assert midday is not None

    # Each progressive time should have fewer total signals than the later one
    sf, _, _ = full
    se, _, _ = early
    sm, _, _ = midday
    assert se.total_signals <= sm.total_signals, \
        f"Early (total={se.total_signals}) should be <= midday (total={sm.total_signals})"
    assert sm.total_signals <= sf.total_signals, \
        f"Midday (total={sm.total_signals}) should be <= full (total={sf.total_signals})"
