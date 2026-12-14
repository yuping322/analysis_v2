"""Unit tests for SignalGauntlet and the 5 Frozen Admission Laws."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.base import SignalBase
from analysis_v2.timing_engine.signal_gauntlet import (
    ETF_ROUND_TRIP_COST,
    STOCK_ROUND_TRIP_COST,
    GauntletResult,
    InMemoryDataSource,
    SignalGauntlet,
)


def _make_ohlcv(
    n_days: int = 120,
    start: str = "2026-01-05",
    drift: float = 0.002,
    open_gap: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a deterministic synthetic OHLCV DataFrame."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    close = np.empty(n_days, dtype=float)
    open_ = np.empty(n_days, dtype=float)
    close[0] = 100.0
    open_[0] = 100.0
    for i in range(1, n_days):
        ret = drift + rng.normal(0.0, 0.005)
        open_[i] = close[i - 1] * (1.0 + open_gap)
        close[i] = close[i - 1] * (1.0 + ret)
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    volume = rng.integers(1_000_000, 5_000_000, size=n_days).astype(float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": close * volume,
        }
    )


class _PeriodicBuySignal(SignalBase):
    """Causal signal that triggers 'buy' every `step` bars starting at `offset`."""

    name = "_test_periodic_buy"

    def __init__(self, data_source=None, step: int = 5, offset: int = 2, direction: str = "buy"):
        super().__init__(data_source=data_source)
        self.step = step
        self.offset = offset
        self.direction = direction

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date)
        rows = []
        for idx in range(self.offset, len(df), self.step):
            rows.append(
                {
                    "date": df.iloc[idx]["date"],
                    "type": self.name,
                    "direction": self.direction,
                    "strength": 0.8,
                    "metadata": {},
                }
            )
        return pd.DataFrame(rows)


class _LookaheadSignal(SignalBase):
    """Deliberately non-causal signal using future close `shift(-5)`."""

    name = "_test_lookahead"

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date)
        if len(df) < 10:
            return pd.DataFrame()
        # Lookahead: compares today's close to full-series mean AND future 5-bar close
        future_close = df["close"].shift(-5)
        full_median = df["close"].median()
        rows = []
        for idx in range(len(df)):
            if pd.notna(future_close.iloc[idx]) and future_close.iloc[idx] > df["close"].iloc[idx]:
                if df["close"].iloc[idx] >= full_median * 0.5:
                    rows.append(
                        {
                            "date": df.iloc[idx]["date"],
                            "type": self.name,
                            "direction": "buy",
                            "strength": 1.0,
                            "metadata": {},
                        }
                    )
        return pd.DataFrame(rows)


class _DuplicateDateSignal(SignalBase):
    """Emits conflicting buy/sell rows on the same date to test max-strength dedup."""

    name = "_test_dup_date"

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date)
        if len(df) < 10:
            return pd.DataFrame()
        dt = df.iloc[2]["date"]
        return pd.DataFrame(
            [
                {"date": dt, "type": self.name, "direction": "sell", "strength": 0.3, "metadata": {}},
                {"date": dt, "type": self.name, "direction": "buy", "strength": 0.9, "metadata": {}},
            ]
        )


class _EmptySignal(SignalBase):
    """Never fires any events."""

    name = "_test_empty"

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


class _FixedIndicesSignal(SignalBase):
    """Fires specified `(idx, direction)` pairs causally."""

    name = "_test_fixed"

    def __init__(self, data_source=None, events: list[tuple[int, str]] | None = None):
        super().__init__(data_source=data_source)
        self.events = events or []

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date)
        rows = []
        for idx, direction in self.events:
            if idx < len(df):
                rows.append(
                    {
                        "date": df.iloc[idx]["date"],
                        "type": self.name,
                        "direction": direction,
                        "strength": 0.8,
                        "metadata": {},
                    }
                )
        return pd.DataFrame(rows)


# =========================================================================
# Law 1: Execution (T+1 Open for Buys, Close[i] for Sells)
# =========================================================================


def test_law1_buy_uses_t_plus_1_open_and_sell_uses_close():
    """Verify exact Law 1 formulas: buy = close[i+h]/open[i+1]-1, sell = -(close[i+h]/close[i]-1)."""
    dates = pd.bdate_range("2026-01-05", periods=20)
    close = np.full(20, 100.0)
    open_ = np.full(20, 100.0)
    # Trigger buy at i=2: close[2]=100, open[3]=105 (gap up!), close[7]=115.5 -> gross = 115.5/105 - 1 = +10%
    open_[3] = 105.0
    close[7] = 115.5
    # Trigger sell at i=10: close[10]=100, open[11]=90 (should NOT be used), close[15]=95 -> gross = -(95/100 - 1) = +5%
    open_[11] = 90.0
    close[15] = 95.0

    df = pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": np.full(20, 1_000_000.0),
        }
    )

    sig = _FixedIndicesSignal(events=[(2, "buy"), (10, "sell"), (17, "buy")])  # idx 17 has i+5=22 >= 20 -> skipped
    gauntlet = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="stock",
        eval_start="2026-01-05",
        eval_end="2026-02-05",
        horizon=5,
        min_events=2,
        core_signal_pool=(),
    )
    res = gauntlet.evaluate(sig)

    assert res.n_events == 2
    assert res.buy_events == 1
    assert res.sell_events == 1
    expected_gross = (0.10 + 0.05) / 2.0
    assert res.gross_expectancy == pytest.approx(expected_gross, rel=1e-9)
    assert res.net_expectancy == pytest.approx(expected_gross - STOCK_ROUND_TRIP_COST, rel=1e-9)
    assert res.law1_execution_ok is True


def test_law1_dedup_keeps_highest_strength():
    """Duplicate triggers on the same bar keep the highest strength direction."""
    df = _make_ohlcv(n_days=30, drift=0.01, seed=1)
    gauntlet = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="stock",
        eval_start="2026-01-05",
        eval_end="2026-03-01",
        horizon=5,
        min_events=1,
        core_signal_pool=(),
    )
    res = gauntlet.evaluate(_DuplicateDateSignal())
    assert res.n_events == 1
    assert res.buy_events == 1
    assert res.sell_events == 0


# =========================================================================
# Law 2: Realistic Round-Trip Costs (0.15% Stock vs 0.04% ETF)
# =========================================================================


def test_law2_stock_vs_etf_cost_threshold():
    """A +0.10% gross edge fails on stocks (0.15% cost) but passes on ETFs (0.04% cost)."""
    dates = pd.bdate_range("2026-01-05", periods=100)
    # Construct constant +0.10% 5-day return from open[i+1] to close[i+5]
    # By setting open[i] = 100.0 and close[i] = 100.10 on every bar!
    df = pd.DataFrame(
        {
            "date": dates,
            "open": np.full(100, 100.0),
            "high": np.full(100, 100.2),
            "low": np.full(100, 99.9),
            "close": np.full(100, 100.10),
            "volume": np.full(100, 1_000_000.0),
        }
    )
    sig_factory = lambda ds: _PeriodicBuySignal(ds, step=5, offset=1)

    stock_g = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="stock",
        eval_start="2026-01-05",
        eval_end="2026-06-01",
        horizon=5,
        min_events=15,
        core_signal_pool=(),
        signal_factories={"edge_10bps": sig_factory},
    )
    etf_g = SignalGauntlet(
        {"ETF.SH": df},
        asset_type="etf",
        eval_start="2026-01-05",
        eval_end="2026-06-01",
        horizon=5,
        min_events=15,
        core_signal_pool=(),
        signal_factories={"edge_10bps": sig_factory},
    )

    res_stock = stock_g.evaluate("edge_10bps")
    res_etf = etf_g.evaluate("edge_10bps")

    assert res_stock.round_trip_cost == pytest.approx(0.0015)
    assert res_etf.round_trip_cost == pytest.approx(0.0004)
    assert res_stock.net_expectancy == pytest.approx(0.0010 - 0.0015, abs=1e-9)
    assert res_etf.net_expectancy == pytest.approx(0.0010 - 0.0004, abs=1e-9)
    assert res_stock.passed is False
    assert res_stock.law4_expectancy_pass is False
    assert res_etf.passed is True
    assert res_etf.law4_expectancy_pass is True


def test_law2_invalid_asset_type_raises():
    df = _make_ohlcv(n_days=30)
    with pytest.raises(ValueError, match="Unsupported asset_type"):
        SignalGauntlet({"SYM.SZ": df}, asset_type="crypto")


# =========================================================================
# Law 3: Causality / Anti-Lookahead Check
# =========================================================================


def test_law3_causal_signal_passes_5_snapshots():
    df = _make_ohlcv(n_days=120, drift=0.003, seed=7)
    gauntlet = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="stock",
        eval_start="2026-01-05",
        eval_end="2026-06-30",
        causality_samples=5,
        core_signal_pool=(),
    )
    res = gauntlet.evaluate(_PeriodicBuySignal(step=5, offset=2))
    assert res.law3_causality_pass is True
    assert res.causality is not None
    assert len(res.causality.sampled_dates) == 5
    assert res.causality.mismatches == []


def test_law3_lookahead_signal_is_caught_and_fails():
    df = _make_ohlcv(n_days=120, drift=0.002, seed=11)
    gauntlet = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="stock",
        eval_start="2026-01-05",
        eval_end="2026-06-30",
        causality_samples=5,
        core_signal_pool=(),
    )
    res = gauntlet.evaluate(_LookaheadSignal())
    assert res.law3_causality_pass is False
    assert res.passed is False
    assert res.causality is not None
    assert len(res.causality.mismatches) > 0
    assert any("Law 3 Causality" in r for r in res.fail_reasons)


# =========================================================================
# Law 4: OOS Expectancy, Sample Count, Hit Rate, Payoff Ratio, Sharpe
# =========================================================================


def test_law4_metrics_and_min_events_gate():
    dates = pd.bdate_range("2026-01-05", periods=40)
    open_ = np.full(40, 100.0)
    close = np.full(40, 100.0)
    # 3 events:
    # Event 0 (buy at i=1, exit i=6): open[2]=100, close[6]=104 -> gross=+4%, net=+3.85%
    # Event 1 (buy at i=8, exit i=13): open[9]=100, close[13]=102 -> gross=+2%, net=+1.85%
    # Event 2 (buy at i=15, exit i=20): open[16]=100, close[20]=98 -> gross=-2%, net=-2.15%
    close[6] = 104.0
    close[13] = 102.0
    close[20] = 98.0

    df = pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": np.full(40, 1_000_000.0),
        }
    )
    sig = _FixedIndicesSignal(events=[(1, "buy"), (8, "buy"), (15, "buy")])
    gauntlet = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="stock",
        eval_start="2026-01-05",
        eval_end="2026-03-01",
        horizon=5,
        min_events=15,
        core_signal_pool=(),
    )
    res = gauntlet.evaluate(sig)

    expected_nets = np.array([0.04 - 0.0015, 0.02 - 0.0015, -0.02 - 0.0015])
    assert res.n_events == 3
    assert res.hit_rate_5d == pytest.approx(2 / 3, rel=1e-9)
    assert res.net_expectancy == pytest.approx(float(np.mean(expected_nets)), rel=1e-9)
    expected_payoff = np.mean([0.0385, 0.0185]) / abs(-0.0215)
    assert res.payoff_ratio == pytest.approx(expected_payoff, rel=1e-9)
    expected_sharpe = float(np.mean(expected_nets) / np.std(expected_nets, ddof=1))
    assert res.sharpe == pytest.approx(expected_sharpe, rel=1e-9)

    # Fails Law 4 due to sample count (3 < 15), even though expectancy > 0
    assert res.law4_expectancy_pass is True
    assert res.law4_sample_pass is False
    assert res.law4_oos_pass is False
    assert res.passed is False


def test_law4_empty_signal_fails_cleanly():
    df = _make_ohlcv(n_days=60)
    gauntlet = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="etf",
        eval_start="2026-01-05",
        eval_end="2026-04-01",
        core_signal_pool=(),
    )
    res = gauntlet.evaluate(_EmptySignal())
    assert res.n_events == 0
    assert res.hit_rate_5d == 0.0
    assert res.net_expectancy == 0.0
    assert res.payoff_ratio == 0.0
    assert res.sharpe == 0.0
    assert res.law3_causality_pass is True
    assert res.law4_oos_pass is False
    assert res.passed is False


# =========================================================================
# Law 5: Orthogonality / Correlation Gate (> 0.30)
# =========================================================================


def test_law5_flags_duplicate_and_inverted_signals_and_passes_orthogonal():
    df = _make_ohlcv(n_days=120, drift=0.003, seed=99)
    factories = {
        "core_peer": lambda ds: _PeriodicBuySignal(ds, step=5, offset=1, direction="buy"),
        "clone_sig": lambda ds: _PeriodicBuySignal(ds, step=5, offset=1, direction="buy"),
        "inverted_sig": lambda ds: _PeriodicBuySignal(ds, step=5, offset=1, direction="sell"),
        "ortho_sig": lambda ds: _PeriodicBuySignal(ds, step=5, offset=3, direction="buy"),
    }
    gauntlet = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="etf",
        eval_start="2026-01-05",
        eval_end="2026-06-30",
        min_events=15,
        max_correlation=0.30,
        core_signal_pool=("core_peer",),
        signal_factories=factories,
    )

    res_clone = gauntlet.evaluate("clone_sig")
    assert res_clone.law5_orthogonality_pass is False
    assert res_clone.orthogonality is not None
    assert res_clone.orthogonality.max_correlation == pytest.approx(1.0, abs=1e-9)
    assert res_clone.orthogonality.most_correlated_signal == "core_peer"
    assert res_clone.passed is False

    res_inv = gauntlet.evaluate("inverted_sig")
    assert res_inv.law5_orthogonality_pass is False
    assert res_inv.orthogonality is not None
    assert res_inv.orthogonality.max_pearson == pytest.approx(1.0, abs=1e-9)
    assert res_inv.orthogonality.max_jaccard == pytest.approx(1.0, abs=1e-9)

    res_ortho = gauntlet.evaluate("ortho_sig")
    assert res_ortho.law5_orthogonality_pass is True
    assert res_ortho.orthogonality is not None
    assert res_ortho.orthogonality.max_jaccard == 0.0
    assert res_ortho.orthogonality.max_correlation <= 0.30

    # Evaluating a member of the core pool itself excludes self from correlation
    res_self = gauntlet.evaluate("core_peer")
    assert res_self.law5_orthogonality_pass is True
    assert res_self.orthogonality is not None
    assert res_self.orthogonality.max_correlation == 0.0


# =========================================================================
# Scorecard & Serialization
# =========================================================================


def test_evaluate_many_and_scorecard_formatting():
    df = _make_ohlcv(n_days=120, drift=0.003, seed=5)
    factories = {
        "sig_a": lambda ds: _PeriodicBuySignal(ds, step=5, offset=1),
        "sig_b": lambda ds: _EmptySignal(ds),
    }
    gauntlet = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="stock",
        eval_start="2026-01-05",
        eval_end="2026-06-30",
        min_events=10,
        core_signal_pool=("sig_a",),
        signal_factories=factories,
    )
    results = gauntlet.evaluate_many(["sig_a", "sig_b"])
    assert len(results) == 2
    assert all(isinstance(r, GauntletResult) for r in results)

    d = results[0].to_dict()
    assert d["signal_name"] == "sig_a"
    assert "net_expectancy" in d and "payoff_ratio" in d and "max_correlation" in d

    table = SignalGauntlet.format_scorecard(results)
    assert "| Signal |" in table
    assert "sig_a" in table
    assert "sig_b" in table


def test_law5_gates_on_directional_pearson_not_unsigned_jaccard():
    """Two dense signals with high unsigned date overlap (Jaccard > 0.30) but near-zero
    directional Pearson correlation must PASS Law 5."""
    df = _make_ohlcv(n_days=120, drift=0.003, seed=123)

    class _AlternatingSignal(SignalBase):
        name = "_test_alt"

        def __init__(self, data_source=None, phase: int = 0):
            super().__init__(data_source=data_source)
            self.phase = phase

        def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
            d = self.data_source.get_stock_daily(symbol, end_date=end_date)
            rows = []
            for idx in range(0, len(d), 2):
                # Same active dates (Jaccard = 1.0), but orthogonal signed patterns (+1,+1,-1,-1 vs +1,-1,+1,-1)
                if self.phase == 0:
                    direction = "buy" if (idx // 2) % 2 == 0 else "sell"
                else:
                    direction = "buy" if ((idx // 2) // 2) % 2 == 0 else "sell"
                rows.append(
                    {
                        "date": d.iloc[idx]["date"],
                        "type": self.name,
                        "direction": direction,
                        "strength": 0.8,
                        "metadata": {},
                    }
                )
            return pd.DataFrame(rows)

    factories = {
        "dense_peer": lambda ds: _AlternatingSignal(ds, phase=0),
        "dense_ortho": lambda ds: _AlternatingSignal(ds, phase=1),
    }
    gauntlet = SignalGauntlet(
        {"SYM.SZ": df},
        asset_type="etf",
        eval_start="2026-01-05",
        eval_end="2026-06-30",
        min_events=15,
        max_correlation=0.30,
        core_signal_pool=("dense_peer",),
        signal_factories=factories,
    )
    res = gauntlet.evaluate("dense_ortho")
    assert res.orthogonality is not None
    assert res.orthogonality.max_jaccard == pytest.approx(1.0, abs=1e-9)
    assert res.orthogonality.max_pearson < 0.15
    assert res.law5_orthogonality_pass is True
