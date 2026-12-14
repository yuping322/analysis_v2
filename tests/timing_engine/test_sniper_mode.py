"""Unit tests for analysis_v2.timing_engine.sniper_mode."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.timing_engine.sniper_mode import (
    SniperBacktestResult,
    SniperConfig,
    SniperEngine,
    run_equal_weight_buy_and_hold,
)


def _make_flat_df(
    n: int = 120,
    price: float = 100.0,
    start: str = "2025-07-01",
    volume: float = 1_000_000.0,
) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": np.full(n, price, dtype=float),
            "high": np.full(n, price * 1.005, dtype=float),
            "low": np.full(n, price * 0.995, dtype=float),
            "close": np.full(n, price, dtype=float),
            "volume": np.full(n, volume, dtype=float),
            "amount": np.full(n, price * volume, dtype=float),
        }
    )


def _make_bear_high_vol_benchmark(n: int = 300, start: str = "2025-01-01") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(42)
    # Calm uptrend first, then sharp high-vol selloff in last 40 bars
    rets = np.concatenate(
        [
            rng.normal(0.0005, 0.006, n - 40),
            rng.normal(-0.008, 0.030, 40),
        ]
    )
    closes = 4000.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes * 1.001,
            "high": closes * 1.015,
            "low": closes * 0.985,
            "close": closes,
            "volume": np.full(n, 1e8),
        }
    )


class TestSniperConfig:
    def test_defaults_stock_vs_etf(self):
        stock_cfg = SniperConfig(asset_type="stock")
        assert stock_cfg.resolved_signals() == ("bias_extreme", "cgo_overhang", "gap_drift_pead")
        assert stock_cfg.resolved_round_trip_cost() == pytest.approx(0.0015)

        etf_cfg = SniperConfig(asset_type="etf")
        assert etf_cfg.resolved_signals() == ("bias_extreme", "cgo_overhang", "gap_drift_pead", "rsrs")
        assert etf_cfg.resolved_round_trip_cost() == pytest.approx(0.0004)

    def test_invalid_signal_raises(self):
        cfg = SniperConfig(signals=("bias_extreme", "unknown_signal"))
        with pytest.raises(ValueError, match="Unsupported sniper signals"):
            cfg.resolved_signals()


class TestCashYieldAndZeroTrades:
    def test_idle_cash_earns_exact_money_market_yield(self):
        df = _make_flat_df(n=100, price=50.0)
        cfg = SniperConfig(
            asset_type="stock",
            signals=("bias_extreme",),
            hold_days=5,
            cash_annual_yield=0.02,
            initial_capital=1_000_000.0,
            use_vol_gate=False,
        )
        engine = SniperEngine(cfg)
        sim_start = df["date"].iloc[30]
        sim_end = df["date"].iloc[-1]
        res = engine.run_backtest({"000001.SZ": df}, start_date=sim_start, end_date=sim_end)

        n_days = len(res.equity_curve)
        assert n_days == 70
        assert res.total_trades == 0
        assert res.avg_time_in_market == pytest.approx(0.0)
        expected_equity = 1_000_000.0 * (1.0 + 0.02 / 252.0) ** n_days
        assert res.final_equity == pytest.approx(expected_equity, rel=1e-9)
        assert res.cash_yield_contribution == pytest.approx(expected_equity / 1_000_000.0 - 1.0, rel=1e-9)
        assert res.max_drawdown == pytest.approx(0.0)


class TestStrictTPlusOneAndHoldingPeriod:
    def test_strict_t_plus_1_open_entry_and_5d_10d_exit(self):
        df = _make_flat_df(n=80, price=100.0)
        # Inject a sharp BIAS oversold drop on bar 40 (close=90 -> BIAS_6 < -8%)
        sig_idx = 40
        df.loc[sig_idx, "close"] = 90.0
        df.loc[sig_idx, "low"] = 89.5
        # T+1 Open is distinctly different from T close and T+1 close
        df.loc[sig_idx + 1, "open"] = 92.0
        df.loc[sig_idx + 1, "close"] = 95.0
        # Exit bar for 5D hold: sig_idx + 5 (bars held: 41, 42, 43, 44, 45)
        df.loc[sig_idx + 5, "close"] = 101.2
        # Exit bar for 10D hold: sig_idx + 10
        df.loc[sig_idx + 10, "close"] = 105.8

        for hold_days, expected_exit_px in [(5, 101.2), (10, 105.8)]:
            cfg = SniperConfig(
                asset_type="stock",
                signals=("bias_extreme",),
                hold_days=hold_days,
                max_slots=4,
                round_trip_cost=0.0015,
                cash_annual_yield=0.0,
                use_vol_gate=False,
            )
            engine = SniperEngine(cfg)
            res = engine.run_backtest(
                {"000001.SZ": df},
                start_date=df["date"].iloc[30],
                end_date=df["date"].iloc[-1],
            )
            assert res.total_trades == 1
            trade = res.trades[0]
            assert trade.signal_date == df["date"].iloc[sig_idx]
            assert trade.entry_date == df["date"].iloc[sig_idx + 1]
            assert trade.exit_date == df["date"].iloc[sig_idx + hold_days]
            assert trade.entry_price == pytest.approx(92.0)
            assert trade.exit_price == pytest.approx(expected_exit_px)
            assert trade.bars_held == hold_days
            expected_gross = expected_exit_px / 92.0 - 1.0
            assert trade.gross_return == pytest.approx(expected_gross, rel=1e-9)
            # Net return should reflect ~0.15% round-trip cost
            assert trade.net_return < trade.gross_return
            assert trade.gross_return - trade.net_return == pytest.approx(0.0015, abs=0.0003)


class TestDualLayerVolGateAndSlotCaps:
    def test_vol_gate_scales_slots_and_blocks_mean_reversion_in_bear_vol(self):
        bench = _make_bear_high_vol_benchmark(n=300)
        dates = bench["date"]

        # Create 6 stocks that all trigger bias_extreme AND gap_drift_pead on bar 285
        # (well into the high-vol downtrend regime of benchmark)
        sig_idx = 285
        market_data = {}
        for k in range(6):
            sym = f"00000{k + 1}.SZ"
            df = pd.DataFrame(
                {
                    "date": dates,
                    "open": np.full(len(dates), 100.0),
                    "high": np.full(len(dates), 100.5),
                    "low": np.full(len(dates), 99.5),
                    "close": np.full(len(dates), 100.0),
                    "volume": np.full(len(dates), 1_000_000.0),
                }
            )
            if k < 3:
                # Mean-reversion bias drop on bar 285
                df.loc[sig_idx, "close"] = 90.0
            else:
                # Event-driven gap_drift_pead on bar 285
                df.loc[sig_idx, "open"] = 103.0
                df.loc[sig_idx, "high"] = 104.0
                df.loc[sig_idx, "close"] = 103.5
                df.loc[sig_idx, "volume"] = 2_500_000.0
            market_data[sym] = df

        # Verify gate state on sig_idx is indeed bearish + high vol (allow_long_mean_reversion=False)
        engine = SniperEngine(
            SniperConfig(
                asset_type="stock",
                signals=("bias_extreme", "gap_drift_pead"),
                hold_days=5,
                max_slots=4,
                use_vol_gate=True,
                respect_mean_reversion_gate=True,
            )
        )
        gate_st = engine.vol_gate.evaluate(bench["close"].iloc[: sig_idx + 1].to_numpy())
        assert gate_st.trend_direction == -1
        assert gate_st.position_scale < 0.8
        assert gate_st.allow_long_mean_reversion is False

        res = engine.run_backtest(
            market_data,
            benchmark_df=bench,
            start_date=dates.iloc[270],
            end_date=dates.iloc[-1],
        )
        # Only the 3 gap_drift_pead trades should execute; the 3 bias_extreme trades are blocked!
        assert res.total_trades == 3
        assert all(t.signal_name == "gap_drift_pead" for t in res.trades)
        # Each slot's notional should be scaled down by position_scale (< 25% of 1M = 250k)
        for t in res.trades:
            assert t.position_scale == pytest.approx(gate_st.position_scale)
            assert t.notional <= 1_000_000.0 * (gate_st.position_scale / 4.0) * 1.02

    def test_max_slots_enforced(self):
        # 6 stocks all trigger gap_drift_pead on same day; max_slots=4 must cap at 4 concurrent trades
        dates = pd.bdate_range("2025-07-01", periods=80)
        sig_idx = 40
        market_data = {}
        for k in range(6):
            sym = f"60000{k + 1}.SH"
            df = _make_flat_df(n=80, price=50.0, start="2025-07-01")
            df.loc[sig_idx, "open"] = 51.5
            df.loc[sig_idx, "close"] = 51.8
            df.loc[sig_idx, "volume"] = 2_200_000.0
            market_data[sym] = df

        engine = SniperEngine(
            SniperConfig(
                asset_type="stock",
                signals=("gap_drift_pead",),
                hold_days=5,
                max_slots=4,
                use_vol_gate=False,
            )
        )
        res = engine.run_backtest(
            market_data,
            start_date=dates[30],
            end_date=dates[-1],
        )
        assert res.total_trades == 4
        assert int(res.equity_curve["active_slots"].max()) == 4


class TestPanicBreadthFilterAndSignals:
    def test_panic_breadth_filter_blocks_isolated_drop_and_allows_broad_panic(self):
        dates = pd.bdate_range("2025-07-01", periods=80)
        # 4 stocks:
        # Bar 40: only 1/4 (25%) drops -> below 30% threshold -> blocked
        # Bar 55: 2/4 (50%) drop -> above 30% threshold -> allowed
        market_data = {}
        for k in range(4):
            df = _make_flat_df(n=80, price=100.0, start="2025-07-01")
            if k == 0:
                df.loc[40, "close"] = 90.0
            if k in (0, 1):
                df.loc[55, "close"] = 90.0
            market_data[f"S{k}"] = df

        engine = SniperEngine(
            SniperConfig(
                asset_type="stock",
                signals=("bias_extreme",),
                hold_days=3,
                max_slots=4,
                use_vol_gate=False,
                use_panic_breadth_filter=True,
                panic_breadth_threshold=0.30,
            )
        )
        res = engine.run_backtest(market_data, start_date=dates[30], end_date=dates[-1])
        # Bar 40 isolated drop blocked; bar 55 broad panic (2/4=50%) allowed -> 2 trades on bar 56
        assert res.total_trades == 2
        assert all(t.signal_date == dates[55] for t in res.trades)

    def test_rsrs_and_cgo_signals_detect_on_synthetic_data(self):
        # Construct ETF with strong upward high-on-low slope jump for RSRS
        n = 160
        dates = pd.bdate_range("2025-01-01", periods=n)
        rng = np.random.default_rng(7)
        lows = 3.0 + np.cumsum(rng.normal(0.001, 0.015, n))
        # First 120 bars: modest slope ~1.0; last 40 bars: steepened high/low slope ~1.6
        highs = np.empty(n)
        highs[:120] = lows[:120] * 1.00 + 0.04 + rng.normal(0, 0.003, 120)
        highs[120:] = 3.0 + (lows[120:] - 3.0) * 1.8 + 0.08 + rng.normal(0, 0.002, 40)
        closes = (highs + lows) / 2.0
        etf_df = pd.DataFrame(
            {
                "date": dates,
                "open": closes,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": np.full(n, 5e6),
            }
        )
        engine = SniperEngine(SniperConfig(asset_type="etf", signals=("rsrs",), use_vol_gate=False))
        events = engine.detect_symbol_signals("510300.SH", etf_df)
        assert len(events) >= 1
        assert all(e.signal_name == "rsrs" and not e.is_mean_reversion for e in events)

        # Construct stock with deep CGO capitulation (long flat at 100, then -15% drop with low volume)
        cgo_df = _make_flat_df(n=150, price=100.0, start="2025-01-01", volume=1_000_000.0)
        cgo_df.loc[135:142, "close"] = 84.0
        cgo_df.loc[135:142, "open"] = 84.5
        cgo_df.loc[135:142, "volume"] = 500_000.0  # low volume <= 0.95 * MA20
        cgo_engine = SniperEngine(
            SniperConfig(asset_type="stock", signals=("cgo_overhang",), use_vol_gate=False)
        )
        cgo_events = cgo_engine.detect_symbol_signals("000001.SZ", cgo_df)
        assert len(cgo_events) >= 1
        assert all(e.signal_name == "cgo_overhang" and e.is_mean_reversion for e in cgo_events)


class TestBaselineAndResultFormatting:
    def test_equal_weight_buy_and_hold_and_metrics_dict(self):
        dates = pd.bdate_range("2026-01-05", periods=50)
        df_a = _make_flat_df(n=50, price=100.0, start="2026-01-05")
        df_a["close"] = np.linspace(100.0, 120.0, 50)
        df_b = _make_flat_df(n=50, price=100.0, start="2026-01-05")
        df_b["close"] = np.linspace(100.0, 90.0, 50)

        res = run_equal_weight_buy_and_hold(
            {"A": df_a, "B": df_b},
            start_date=dates[0],
            end_date=dates[-1],
            initial_capital=1_000_000.0,
            round_trip_cost=0.0,
        )
        assert isinstance(res, SniperBacktestResult)
        # Equal weight of +20% and -10% = +5%
        assert res.total_return == pytest.approx(0.05, rel=1e-6)
        assert res.avg_time_in_market == pytest.approx(1.0)
        assert res.win_rate == pytest.approx(0.5)
        assert res.payoff_ratio == pytest.approx(2.0, rel=1e-6)
        metrics = res.to_metrics_dict()
        assert metrics["total_return_pct"] == pytest.approx(5.0, rel=1e-5)
        assert metrics["cash_yield_contribution_pct"] == pytest.approx(0.0)


class TestSniperV2Upgrades:
    def test_buy_slippage_saving_and_hard_stop_loss(self):
        df = _make_flat_df(n=80, price=100.0)
        sig_idx = 40
        df.loc[sig_idx, "close"] = 90.0
        df.loc[sig_idx, "low"] = 89.5
        df.loc[sig_idx + 1, "open"] = 100.0
        df.loc[sig_idx + 1, "close"] = 100.0
        # Bar sig_idx + 2 (bars_held == 2) drops intraday to 94.0 -> triggers -4% stop at 96.0
        df.loc[sig_idx + 2, "open"] = 99.0
        df.loc[sig_idx + 2, "low"] = 94.0
        df.loc[sig_idx + 2, "close"] = 95.0
        # Bar sig_idx + 5 stays at 98.0 (above bias threshold) so only 1 trade fires
        df.loc[sig_idx + 5, "close"] = 98.0

        cfg = SniperConfig(
            asset_type="stock",
            signals=("bias_extreme",),
            hold_days=5,
            use_vol_gate=False,
            cash_annual_yield=0.0,
            buy_slippage_saving_bps=10.0,  # entry = 100 * (1 - 0.001) = 99.9
            stop_loss_pct=-0.04,           # stop = 99.9 * 0.96 = 95.904
        )
        res = SniperEngine(cfg).run_backtest(
            {"000001.SZ": df},
            start_date=df["date"].iloc[30],
            end_date=df["date"].iloc[-1],
        )
        assert res.total_trades == 1
        t = res.trades[0]
        assert t.entry_price == pytest.approx(99.9, rel=1e-6)
        assert t.bars_held == 2
        assert t.exit_price == pytest.approx(99.9 * 0.96, rel=1e-6)

    def test_combine_sleeve_equities(self):
        from analysis_v2.timing_engine.sniper_mode import combine_sleeve_equities

        dates = pd.bdate_range("2026-01-05", periods=20)
        s1 = pd.Series(np.linspace(1.0, 1.10, 20), index=dates)
        s2 = pd.Series(np.linspace(1.0, 1.20, 20), index=dates)
        res = combine_sleeve_equities(
            {"sleeve_a": s1, "sleeve_b": s2},
            {"sleeve_a": 0.5, "sleeve_b": 0.5},
            initial_capital=1_000_000.0,
        )
        assert res.total_return == pytest.approx(0.15, rel=1e-6)
        assert res.sleeve_contributions["sleeve_a"] == pytest.approx(0.05, rel=1e-6)
        assert res.sleeve_contributions["sleeve_b"] == pytest.approx(0.10, rel=1e-6)
        assert res.max_drawdown == pytest.approx(0.0, abs=1e-9)


class TestV3PresetsAndCrossAssetMomentum:
    def test_v3_presets_drop_proven_alpha_destroyers(self):
        from analysis_v2.timing_engine.sniper_mode import (
            ETF_SNIPER_V3_MR_SIGNALS,
            ETF_SNIPER_V3_SIGNALS,
            STOCK_SNIPER_V3_SIGNALS,
        )

        etf_mr = SniperConfig.etf_v3_pure_mr()
        assert etf_mr.resolved_signals() == ETF_SNIPER_V3_MR_SIGNALS
        assert "rsrs" not in etf_mr.resolved_signals()
        assert etf_mr.use_panic_breadth_filter is True

        etf_3 = SniperConfig.etf_v3_panic()
        assert etf_3.resolved_signals() == ETF_SNIPER_V3_SIGNALS
        assert "rsrs" not in etf_3.resolved_signals()

        stk_v3 = SniperConfig.stock_v3_clean()
        assert stk_v3.resolved_signals() == STOCK_SNIPER_V3_SIGNALS
        assert "cgo_overhang" not in stk_v3.resolved_signals()

    def test_cross_asset_momentum_causal_t_plus_1_and_cash_filter(self):
        from analysis_v2.timing_engine.sniper_mode import (
            CrossAssetMomentumConfig,
            CrossAssetMomentumEngine,
        )

        dates = pd.bdate_range("2024-01-01", periods=140)
        # ETF A: steady uptrend (eligible), ETF B: downtrend (filtered out by MA60 & mom < 0)
        p_a = 100.0 * np.exp(np.linspace(0.0, 0.35, 140))
        p_b = 100.0 * np.exp(np.linspace(0.0, -0.30, 140))
        etf_a = pd.DataFrame({
            "date": dates, "open": p_a * 0.999, "high": p_a * 1.005,
            "low": p_a * 0.995, "close": p_a, "volume": np.full(140, 1e6),
        })
        etf_b = pd.DataFrame({
            "date": dates, "open": p_b * 1.001, "high": p_b * 1.005,
            "low": p_b * 0.995, "close": p_b, "volume": np.full(140, 1e6),
        })

        cfg = CrossAssetMomentumConfig(rebalance_days=20, top_k=2, ma_filter_window=60)
        eng = CrossAssetMomentumEngine(cfg)
        res = eng.run_backtest(
            {"518880.SH": etf_a, "510300.SH": etf_b},
            start_date=dates[70],
            end_date=dates[-1],
        )
        # Only 1 of 2 slots filled (ETF A); remaining 50% stays in cash
        assert res.total_return > 0.0
        assert res.avg_time_in_market == pytest.approx(0.50, abs=0.08)
        assert int(res.equity_curve["active_slots"].max()) == 1

        # Zero-lookahead check: mutating future bars after bar 110 must NOT alter equity <= bar 110
        etf_a_mut = etf_a.copy()
        etf_a_mut.loc[111:, ["open", "high", "low", "close"]] *= 0.5
        res_mut = eng.run_backtest(
            {"518880.SH": etf_a_mut, "510300.SH": etf_b},
            start_date=dates[70],
            end_date=dates[-1],
        )
        cutoff = dates[110]
        eq1 = res.equity_curve.loc[res.equity_curve["date"] <= cutoff, "equity"].to_numpy()
        eq2 = res_mut.equity_curve.loc[res_mut.equity_curve["date"] <= cutoff, "equity"].to_numpy()
        np.testing.assert_allclose(eq1, eq2, rtol=1e-12, atol=1e-9)


class TestAShareRealismLocksAndLots:
    def test_lot_size_skips_unaffordable_high_price_stock_and_rolls_over(self):
        dates = pd.bdate_range("2025-07-01", periods=80)
        sig_idx = 40
        # Expensive stock: 1500/share -> 1 lot = 150k > 75k slot (on 300k capital / 4 slots)
        df_exp = _make_flat_df(n=80, price=1500.0, start="2025-07-01")
        df_exp.loc[sig_idx, "open"] = 1540.0
        df_exp.loc[sig_idx, "close"] = 1545.0
        df_exp.loc[sig_idx, "volume"] = 2_500_000.0
        # Affordable stock: 20/share -> 1 lot = 2k <= 75k slot
        df_ok = _make_flat_df(n=80, price=20.0, start="2025-07-01")
        df_ok.loc[sig_idx, "open"] = 20.5
        df_ok.loc[sig_idx, "close"] = 20.6
        df_ok.loc[sig_idx, "volume"] = 2_500_000.0

        cfg = SniperConfig(
            asset_type="stock",
            signals=("gap_drift_pead",),
            hold_days=5,
            max_slots=4,
            initial_capital=300_000.0,
            use_vol_gate=False,
            enforce_lot_size=True,
            lot_size=100,
        )
        res = SniperEngine(cfg).run_backtest(
            {"600519.SH": df_exp, "000001.SZ": df_ok},
            start_date=dates[30],
            end_date=dates[-1],
        )
        assert res.total_trades == 1
        assert res.trades[0].symbol == "000001.SZ"
        assert res.trades[0].shares % 100 == pytest.approx(0.0)

    def test_limit_up_blocks_entry_and_limit_down_defers_exit(self):
        dates = pd.bdate_range("2025-07-01", periods=80)
        sig_idx = 40
        # Stock A: triggers gap_drift_pead on bar 40, then opens locked limit-up (+10% flat) on bar 41
        df_a = _make_flat_df(n=80, price=50.0, start="2025-07-01")
        df_a.loc[sig_idx, "open"] = 51.5
        df_a.loc[sig_idx, "close"] = 51.5
        df_a.loc[sig_idx, "volume"] = 2_500_000.0
        df_a.loc[sig_idx + 1, ["open", "high", "low", "close"]] = 56.65  # +10% locked limit-up

        # Stock B: triggers gap_drift_pead on bar 40, enters bar 41, then hits locked limit-down on bar 45 (day 5)
        df_b = _make_flat_df(n=80, price=50.0, start="2025-07-01")
        df_b.loc[sig_idx, "open"] = 51.5
        df_b.loc[sig_idx, "close"] = 51.5
        df_b.loc[sig_idx, "volume"] = 2_500_000.0
        df_b.loc[sig_idx + 5, ["open", "high", "low", "close"]] = 45.0  # -10% locked limit-down on day 5
        df_b.loc[sig_idx + 6, ["open", "high", "low", "close"]] = 44.5  # unlocked on day 6

        cfg = SniperConfig(
            asset_type="stock",
            signals=("gap_drift_pead",),
            hold_days=5,
            max_slots=4,
            use_vol_gate=False,
            enforce_limit_lock=True,
        )
        res = SniperEngine(cfg).run_backtest(
            {"600001.SH": df_a, "600002.SH": df_b},
            start_date=dates[30],
            end_date=dates[-1],
        )
        # Stock A blocked by limit-up; Stock B deferred from bar 45 to bar 46 (bars_held=6)
        assert res.total_trades == 1
        assert res.trades[0].symbol == "600002.SH"
        assert res.trades[0].bars_held == 6
        assert res.trades[0].exit_date == dates[sig_idx + 6]

    def test_close_at_end_false_preserves_live_open_positions(self):
        dates = pd.bdate_range("2025-07-01", periods=50)
        sig_idx = 40
        df = _make_flat_df(n=50, price=50.0, start="2025-07-01")
        df.loc[sig_idx, "open"] = 51.5
        df.loc[sig_idx, "close"] = 51.5
        df.loc[sig_idx, "volume"] = 2_500_000.0
        df.loc[sig_idx + 2, "close"] = 53.0

        eng = SniperEngine(SniperConfig(
            asset_type="stock",
            signals=("gap_drift_pead",),
            hold_days=5,
            max_slots=4,
            use_vol_gate=False,
            close_at_end=False,
        ))
        # End on bar 42 (only 2 bars held < 5)
        res = eng.run_backtest({"000001.SZ": df}, start_date=dates[30], end_date=dates[sig_idx + 2])
        assert res.total_trades == 0
        assert len(eng.last_open_positions) == 1
        pos = eng.last_open_positions[0]
        assert pos["symbol"] == "000001.SZ"
        assert pos["bars_held"] == 2
        assert pos["remaining_days"] == 3
