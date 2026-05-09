"""Tests for trade analysis."""
import pandas as pd

from analysis_v2.backtesting.trade_analyzer import (
    RoundTrip,
    TradeAnalysisResult,
    analyze_trades,
    rebuild_round_trips,
)


def test_round_trip():
    rt = RoundTrip(
        code="A",
        buy_date="2024-01-01",
        sell_date="2024-01-10",
        buy_price=10.0,
        sell_price=11.0,
        shares=100,
        pnl=100.0,
        pnl_pct=0.1,
        holding_days=9,
    )
    assert rt.pnl == 100.0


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
