"""Unit tests for analysis_v2.signals.intraday_t0_optimizer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.intraday_execution import IntradayVWAPExecutor
from analysis_v2.signals.intraday_t0_optimizer import (
    AShareBuyExecutionPolicy,
    T0IntradayBacktester,
)


def _make_day_timestamps(date_str: str = "2026-12-10", bar_minutes: int = 5) -> list[str]:
    """Generate standard A-share intraday bar end timestamps (morning + afternoon)."""
    morning = pd.date_range(
        f"{date_str} 09:30:00", f"{date_str} 11:30:00", freq=f"{bar_minutes}min"
    )[1:]
    afternoon = pd.date_range(
        f"{date_str} 13:00:00", f"{date_str} 15:00:00", freq=f"{bar_minutes}min"
    )[1:]
    return [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in list(morning) + list(afternoon)]


def _make_orb_breakout_day(
    date_str: str = "2026-12-10",
    bar_minutes: int = 5,
    peak_price: float = 10.40,
    pullback_price: float | None = None,
    crash_price: float | None = None,
) -> pd.DataFrame:
    """Create a synthetic day with a clean 30-min ORB bullish breakout."""
    ts_list = _make_day_timestamps(date_str, bar_minutes)
    n = len(ts_list)
    range_bars = 30 // bar_minutes  # 6 for 5m, 2 for 15m

    opens = np.full(n, 10.00, dtype=float)
    highs = np.full(n, 10.04, dtype=float)
    lows = np.full(n, 9.96, dtype=float)
    closes = np.full(n, 10.00, dtype=float)
    vols = np.full(n, 1000.0, dtype=float)

    # Opening range [9.96, 10.04] -> range = 0.8% (> 0.2%)
    # Breakout on bar index = range_bars with 2x volume
    brk = range_bars
    opens[brk] = 10.02
    highs[brk] = 10.12
    lows[brk] = 10.01
    closes[brk] = 10.10
    vols[brk] = 2500.0

    # Rally to peak_price on bar brk + 1
    opens[brk + 1] = 10.10
    highs[brk + 1] = peak_price
    lows[brk + 1] = 10.10
    closes[brk + 1] = peak_price

    # Subsequent bars
    for i in range(brk + 2, n):
        if crash_price is not None and i == brk + 2:
            opens[i] = peak_price
            highs[i] = peak_price
            lows[i] = crash_price
            closes[i] = crash_price
        elif pullback_price is not None and i >= brk + 2:
            opens[i] = pullback_price
            highs[i] = pullback_price + 0.01
            lows[i] = pullback_price - 0.01
            closes[i] = pullback_price
        else:
            opens[i] = peak_price
            highs[i] = peak_price + 0.01
            lows[i] = peak_price - 0.01
            closes[i] = peak_price

    return pd.DataFrame(
        {
            "day": ts_list,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


def _make_vwap_oversold_day(
    date_str: str = "2026-12-10", bar_minutes: int = 5
) -> pd.DataFrame:
    """Create a synthetic day that triggers an intraday VWAP oversold buy."""
    ts_list = _make_day_timestamps(date_str, bar_minutes)
    n = len(ts_list)
    min_bars = max(3, 60 // bar_minutes)

    opens = np.full(n, 10.00, dtype=float)
    highs = np.full(n, 10.02, dtype=float)
    lows = np.full(n, 9.98, dtype=float)
    closes = np.full(n, 10.00, dtype=float)
    vols = np.full(n, 1000.0, dtype=float)

    # Small oscillation during warmup so std > 0
    for i in range(min_bars):
        delta = 0.005 if i % 2 == 0 else -0.005
        closes[i] = 10.00 + delta
        opens[i] = 10.00
        highs[i] = max(opens[i], closes[i]) + 0.005
        lows[i] = min(opens[i], closes[i]) - 0.005

    # Sharp dip at bar min_bars -> z << -2.0
    opens[min_bars] = 9.95
    highs[min_bars] = 9.96
    lows[min_bars] = 9.78
    closes[min_bars] = 9.80
    vols[min_bars] = 1500.0

    # Mean reversion back to 10.00
    for i in range(min_bars + 1, n):
        opens[i] = 9.95
        highs[i] = 10.02
        lows[i] = 9.94
        closes[i] = 10.00

    return pd.DataFrame(
        {
            "day": ts_list,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


def test_orb_5m_forced_flat_and_round_trip_cost():
    df = _make_orb_breakout_day("2026-12-10", bar_minutes=5, peak_price=10.30)
    bt = T0IntradayBacktester(
        bar_minutes=5,
        trailing_stop_pct=None,
        daily_max_loss_pct=0.02,
        force_flat_time="14:55",
        round_trip_cost=0.0004,
    )
    trades = bt.backtest_symbol(df, "513100.SH", strategy="minute_orb_breakout")
    assert len(trades) == 1
    t = trades[0]
    assert t.direction == "buy"
    assert t.exit_reason == "forced_flat_1455"
    assert t.exit_time.endswith("14:55:00")
    expected_gross = (10.30 - 10.10) / 10.10
    assert pytest.approx(t.gross_return, rel=1e-6) == expected_gross
    assert pytest.approx(t.net_return, rel=1e-6) == expected_gross - 0.0004


def test_orb_15m_auto_detection_and_opening_range():
    df = _make_orb_breakout_day("2026-12-10", bar_minutes=15, peak_price=10.35)
    bt = T0IntradayBacktester(
        bar_minutes=None,  # auto-detect 15m
        trailing_stop_pct=None,
        daily_max_loss_pct=0.02,
        round_trip_cost=0.0004,
    )
    summary = bt.backtest_universe({"518880.SH": df}, strategy="minute_orb_breakout")
    assert summary.bar_minutes == 15
    assert summary.n_trades == 1
    assert summary.trades[0].entry_time.endswith("10:15:00")
    assert summary.trades[0].exit_reason == "forced_flat_1455"
    assert summary.win_rate == 1.0


def test_trailing_stop_locks_in_profit():
    # Entry at 10.10, peak at 10.50 (+3.96%), then pulls back to 10.20 (-2.86% from peak)
    df = _make_orb_breakout_day(
        "2026-12-10",
        bar_minutes=5,
        peak_price=10.50,
        pullback_price=10.20,
    )
    bt = T0IntradayBacktester(
        bar_minutes=5,
        trailing_stop_pct=0.008,  # 0.8% trailing stop -> trigger at 10.50 * 0.992 = 10.416
        daily_max_loss_pct=0.02,
        round_trip_cost=0.0004,
    )
    trades = bt.backtest_symbol(df, "513180.SH", strategy="minute_orb_breakout")
    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason == "trailing_stop"
    # Pullback bar opens at 10.20 < 10.416, so causal fill is min(open, ts_px) = 10.20
    assert t.exit_price <= 10.50 * (1.0 - 0.008) + 1e-9
    assert t.net_return > 0


def test_daily_max_loss_circuit_breaker():
    # Entry at 10.10, next bar rallies to 10.12, then crashes to 9.70 (-3.96%)
    df = _make_orb_breakout_day(
        "2026-12-10",
        bar_minutes=5,
        peak_price=10.12,
        crash_price=9.70,
    )
    bt = T0IntradayBacktester(
        bar_minutes=5,
        trailing_stop_pct=None,
        daily_max_loss_pct=0.015,  # 1.5% circuit breaker -> 10.10 * 0.985 = 9.9485
        round_trip_cost=0.0004,
    )
    trades = bt.backtest_symbol(df, "513050.SH", strategy="minute_orb_breakout")
    assert len(trades) == 1
    t = trades[0]
    assert t.exit_reason == "daily_loss_circuit_breaker"
    assert pytest.approx(t.exit_price, rel=1e-6) == 10.10 * (1.0 - 0.015)
    assert pytest.approx(t.gross_return, rel=1e-6) == -0.015
    assert pytest.approx(t.net_return, rel=1e-6) == -0.015 - 0.0004


def test_vwap_reversion_5m_and_15m():
    for bar_min in (5, 15):
        df = _make_vwap_oversold_day("2026-12-10", bar_minutes=bar_min)
        bt = T0IntradayBacktester(
            bar_minutes=bar_min,
            trailing_stop_pct=0.008,
            daily_max_loss_pct=0.02,
            round_trip_cost=0.0004,
        )
        trades = bt.backtest_symbol(df, "518880.SH", strategy="minute_vwap_reversion")
        assert len(trades) == 1
        assert trades[0].direction == "buy"
        assert trades[0].net_return > 0.01


def test_grid_search_and_universe_metrics():
    df1 = pd.concat(
        [
            _make_orb_breakout_day("2026-12-09", bar_minutes=15, peak_price=10.30),
            _make_orb_breakout_day(
                "2026-12-10", bar_minutes=15, peak_price=10.12, crash_price=9.80
            ),
        ],
        ignore_index=True,
    )
    bt = T0IntradayBacktester(bar_minutes=15, daily_max_loss_pct=0.015)
    grid = bt.grid_search(
        {"513100.SH": df1},
        strategies=["minute_orb_breakout", "minute_vwap_reversion"],
        trailing_stops=[None, 0.005, 0.008, 0.012],
    )
    assert len(grid) == 8
    assert set(grid["trailing_stop_pct"].dropna().tolist()) == {0.005, 0.008, 0.012}
    assert "sharpe" in grid.columns
    assert "max_drawdown" in grid.columns


def test_ashare_buy_execution_policy_asymmetric_behavior():
    ts_list = _make_day_timestamps("2026-12-10", bar_minutes=5)
    n = len(ts_list)
    # Morning spike at open (10.20), then pulls back below VWAP (9.95) and stabilizes (green bar)
    opens = np.full(n, 10.00, dtype=float)
    highs = np.full(n, 10.05, dtype=float)
    lows = np.full(n, 9.95, dtype=float)
    closes = np.full(n, 10.00, dtype=float)
    vols = np.full(n, 1000.0, dtype=float)

    opens[0], highs[0], lows[0], closes[0] = 10.20, 10.25, 10.15, 10.18
    opens[1], highs[1], lows[1], closes[1] = 10.18, 10.20, 10.10, 10.12
    opens[2], highs[2], lows[2], closes[2] = 10.12, 10.13, 10.05, 10.06
    # Bar 3 (after skip_bars=3): pullback below VWAP with green stabilizing candle
    opens[3], highs[3], lows[3], closes[3] = 9.94, 9.98, 9.92, 9.96

    # Use 'date' column (like parquet files) to verify normalization
    day_df = pd.DataFrame(
        {
            "date": ts_list,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )

    policy = AShareBuyExecutionPolicy(
        vwap_executor=IntradayVWAPExecutor(skip_bars=3, vwap_tol=0.001),
        sell_mode="open",
    )

    buy_res = policy.execute_day(day_df, side="buy", trade_date="2026-12-10")
    assert buy_res is not None
    assert buy_res.triggered_by == "vwap_pullback_stabilize"
    assert buy_res.exec_price == 9.96
    assert buy_res.saved_bps > 200.0  # (10.20 - 9.96) / 10.20 * 10000 = 235.3 bps

    sell_res = policy.execute_day(day_df, side="sell", trade_date="2026-12-10")
    assert sell_res is not None
    assert sell_res.triggered_by == "immediate_open_sell"
    assert sell_res.exec_price == 10.20
    assert sell_res.saved_bps == 0.0

    # Benchmark universe compares asymmetric vs symmetric VWAP sell
    bench = policy.benchmark_universe({"000001.SZ": day_df})
    assert bench["n_symbols"] == 1
    assert bench["n_buy_orders"] == 1
    assert bench["policy_buy_mean_saved_bps"] > 200.0
    assert bench["policy_sell_mean_saved_bps"] == 0.0
    # Symmetric VWAP sell would have sold much lower than 10.20 open!
    assert bench["symmetric_vwap_sell_mean_saved_bps"] < 0.0
    assert bench["asymmetric_vs_symmetric_gain_bps"] > 0.0


def test_validation_and_empty_inputs():
    with pytest.raises(ValueError):
        T0IntradayBacktester(trailing_stop_pct=-0.01)
    with pytest.raises(ValueError):
        T0IntradayBacktester(daily_max_loss_pct=0.0)
    with pytest.raises(ValueError):
        AShareBuyExecutionPolicy(sell_mode="invalid")  # type: ignore[arg-type]

    bt = T0IntradayBacktester(bar_minutes=5)
    assert bt.backtest_symbol(pd.DataFrame(), "513100.SH") == []
    with pytest.raises(ValueError):
        bt.backtest_symbol(_make_orb_breakout_day(), "513100.SH", strategy="unknown_strat")
