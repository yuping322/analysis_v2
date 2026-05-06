"""Tests for trade analysis."""
import pandas as pd

from analysis_v2.backtesting.trade_analyzer import (
    RoundTrip, TradeAnalysisResult, rebuild_round_trips, analyze_trades,
)


def test_round_trip():
    rt = RoundTrip(entry_date="2024-01-01", exit_date="2024-01-10", pnl=0.0)
    assert rt.pnl == 0.0


def test_trade_analysis_result():
    r = TradeAnalysisResult()
    assert r.total_trades == 0
    assert r.win_rate == 0.0


def test_rebuild_round_trips_empty():
    result = rebuild_round_trips(pd.DataFrame())
    assert len(result) == 0


def test_analyze_trades_empty():
    result = analyze_trades([])
    assert result.total_trades == 0
