"""Tests for trade analysis."""

import pandas as pd

from analysis_v2.backtesting.trade_analyzer import (
    RoundTrip,
    TradeAnalysisResult,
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


def test_rebuild_round_trips_short_cover():
    """SELL 100 shares → shorts dict; BUY 100 shares → cover with real PnL."""
    log = [
        {
            "code": "AAPL",
            "date": "2024-01-01",
            "action": "SELL",
            "price": 100.0,
            "size": 100,
        },
        {
            "code": "AAPL",
            "date": "2024-01-11",
            "action": "BUY",
            "price": 90.0,
            "size": 100,
        },
    ]
    trips = rebuild_round_trips(log)
    assert len(trips) == 1
    t = trips[0]
    assert t.code == "AAPL"
    assert t.buy_date.strftime("%Y-%m-%d") == "2024-01-01"
    assert t.sell_date.strftime("%Y-%m-%d") == "2024-01-11"
    assert t.buy_price == 100.0  # short sell price
    assert t.sell_price == 90.0  # cover price
    assert t.pnl == (100.0 - 90.0) * 100  # short PnL = sell - cover
    assert t.pnl > 0  # price went down = short profit
    assert t.holding_days == 10


def test_rebuild_round_trips_short_partial_cover():
    """Partial short cover: SELL 100, BUY 60 → 60 covered, 40 still open."""
    log = [
        {
            "code": "AAPL",
            "date": "2024-01-01",
            "action": "SELL",
            "price": 100.0,
            "size": 100,
        },
        {
            "code": "AAPL",
            "date": "2024-01-11",
            "action": "BUY",
            "price": 90.0,
            "size": 60,
        },
    ]
    trips = rebuild_round_trips(log)
    # 60 shares covered with real PnL
    covered = [t for t in trips if t.shares == 60]
    assert len(covered) == 1
    assert covered[0].pnl == (100.0 - 90.0) * 60
    # 40 shares still open (buy_date == sell_date, pnl == 0)
    open_ = [t for t in trips if t.shares == 40]
    assert len(open_) == 1
    assert open_[0].pnl == 0.0
    assert open_[0].buy_date == open_[0].sell_date


def test_rebuild_round_trips_short_multiple():
    """Multiple shorts: SELL 50 @ 100, SELL 50 @ 105; BUY 80 @ 95 → FIFO cover."""
    log = [
        {
            "code": "AAPL",
            "date": "2024-01-01",
            "action": "SELL",
            "price": 100.0,
            "size": 50,
        },
        {
            "code": "AAPL",
            "date": "2024-01-05",
            "action": "SELL",
            "price": 105.0,
            "size": 50,
        },
        {
            "code": "AAPL",
            "date": "2024-01-11",
            "action": "BUY",
            "price": 95.0,
            "size": 80,
        },
    ]
    trips = rebuild_round_trips(log)
    # FIFO: first 50 cover old short @ 100, next 30 cover short @ 105
    covered = [t for t in trips if t.buy_price == 100.0]
    assert len(covered) == 1
    assert covered[0].shares == 50
    assert covered[0].pnl == (100.0 - 95.0) * 50
    open_ = [t for t in trips if t.buy_price == 105.0 and t.pnl == 0.0]
    assert len(open_) == 1
    assert open_[0].shares == 20


def test_rebuild_round_trips_uncovered_short():
    """Uncovered short: SELL but no BUY → zero PnL."""
    log = [
        {
            "code": "AAPL",
            "date": "2024-01-01",
            "action": "SELL",
            "price": 100.0,
            "size": 50,
        },
    ]
    trips = rebuild_round_trips(log)
    assert len(trips) == 1
    assert trips[0].pnl == 0.0
    assert trips[0].pnl_pct == 0.0
    assert trips[0].holding_days == 0
    assert trips[0].buy_date == trips[0].sell_date


def test_rebuild_round_trips_long_then_short():
    """Long first, then short: BUY 100 → SELL 150 → shorts 50."""
    log = [
        {
            "code": "AAPL",
            "date": "2024-01-01",
            "action": "BUY",
            "price": 100.0,
            "size": 100,
        },
        {
            "code": "AAPL",
            "date": "2024-01-05",
            "action": "SELL",
            "price": 110.0,
            "size": 150,
        },
        {
            "code": "AAPL",
            "date": "2024-01-11",
            "action": "BUY",
            "price": 105.0,
            "size": 50,
        },
    ]
    trips = rebuild_round_trips(log)
    # Long round-trip: BUY 100 @ 100, SELL 100 @ 110
    long_trip = [t for t in trips if t.buy_price == 100.0 and t.pnl > 0]
    assert len(long_trip) == 1
    assert long_trip[0].pnl == (110.0 - 100.0) * 100
    # Short cover: SELL 150 → 50 left as short @ 110; BUY 50 @ 105 covers it
    short_trip = [t for t in trips if t.buy_price == 110.0]
    assert len(short_trip) == 1
    assert short_trip[0].shares == 50
    assert short_trip[0].pnl == (110.0 - 105.0) * 50
