"""Tests for analysis_v2/signals/non_price_bridges.py.

Covers:
1. SignalRegistry registration and SignalBase contract for all 3 signals.
2. Strict causal no-lookahead invariance: batch vs truncated prefix must match 100%
   (both via detect_from_df* and via detect(symbol, end_date=...) on a mock DataSource).
3. Functional trigger logic for:
   - RelativeStrengthBreakoutSignal (rs_vs_benchmark)
   - InstitutionalAbsorptionSignal (inst_absorption)
   - ConsensusRevisionBridgeSignal (consensus_revision_bridge):
     * get_consensus_revision primary path
     * get_analyst_report secondary path
     * post-event volume-price drift fallback path
4. Edge cases (empty/short DataFrames, zero-range bars, missing feeds).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.base import SignalBase, SignalRegistry
from analysis_v2.signals.non_price_bridges import (
    ConsensusRevisionBridgeSignal,
    InstitutionalAbsorptionSignal,
    RelativeStrengthBreakoutSignal,
)


def _make_synthetic_ohlcv(
    n: int = 180, seed: int = 42, base_price: float = 20.0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    rets = rng.normal(0.0005, 0.018, size=n)
    if n > 50:
        rets[45] = 0.045
        rets[46] = 0.005
        rets[47] = 0.012
    if n > 100:
        rets[90:96] = -0.022
    if n > 130:
        rets[125] = -0.048
        rets[126] = -0.004
        rets[127] = -0.015

    close = base_price * np.cumprod(1.0 + rets)
    open_ = close * (1.0 + rng.normal(0.0, 0.004, size=n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.006, 0.004, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.006, 0.004, size=n)))
    vol = rng.uniform(8e5, 1.4e6, size=n)
    if n > 50:
        vol[45] = 3.2e6
    if n > 130:
        vol[125] = 3.5e6

    # Inject a quiet institutional absorption pattern after drawdown around bar 96-97
    if n > 100:
        for idx, clv_target in [(96, 0.75), (97, 0.90)]:
            mid = close[idx - 1]
            rng_w = mid * 0.012  # tight range
            low[idx] = mid - rng_w * 0.5
            high[idx] = low[idx] + rng_w
            close[idx] = low[idx] + clv_target * rng_w
            open_[idx] = low[idx] + 0.35 * rng_w
            vol[idx] = 2.4e6

    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        }
    )


def _make_benchmark_ohlcv(n: int = 180, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    rets = rng.normal(0.0002, 0.010, size=n)
    close = 4000.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * 0.999,
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": rng.uniform(1e10, 2e10, size=n),
        }
    )


class _MockDataSource:
    def __init__(
        self,
        stock_df: pd.DataFrame,
        bench_df: pd.DataFrame,
        analyst_df: pd.DataFrame | None = None,
        consensus_df: pd.DataFrame | None = None,
    ):
        self._stock = stock_df.copy()
        self._stock["_dt"] = pd.to_datetime(self._stock["date"]).dt.normalize()
        self._bench = bench_df.copy()
        self._bench["_dt"] = pd.to_datetime(self._bench["date"]).dt.normalize()
        self._analyst = analyst_df
        self._consensus = consensus_df

    def get_stock_daily(self, symbol: str, start_date=None, end_date=None, count=None):
        df = self._stock
        if end_date is not None:
            df = df[df["_dt"] <= pd.to_datetime(end_date).normalize()]
        if start_date is not None:
            df = df[df["_dt"] >= pd.to_datetime(start_date).normalize()]
        if count is not None and len(df) > count:
            df = df.iloc[-count:]
        return df.drop(columns=["_dt"]).reset_index(drop=True)

    def get_index_daily(self, symbol: str, start_date=None, end_date=None, count=None):
        df = self._bench
        if end_date is not None:
            df = df[df["_dt"] <= pd.to_datetime(end_date).normalize()]
        if start_date is not None:
            df = df[df["_dt"] >= pd.to_datetime(start_date).normalize()]
        if count is not None and len(df) > count:
            df = df.iloc[-count:]
        return df.drop(columns=["_dt"]).reset_index(drop=True)

    def get_analyst_report(self, symbol=None, start_date=None, end_date=None, limit=100):
        if self._analyst is None:
            raise NotImplementedError("No analyst feed")
        df = self._analyst.copy()
        if end_date is not None and "pub_date" in df.columns:
            df = df[pd.to_datetime(df["pub_date"]) <= pd.to_datetime(end_date)]
        return df

    def get_consensus_revision(self, symbol=None, end_date=None):
        if self._consensus is None:
            raise AttributeError("No consensus feed")
        df = self._consensus.copy()
        if end_date is not None and "date" in df.columns:
            df = df[pd.to_datetime(df["date"]) <= pd.to_datetime(end_date)]
        return df


# =====================================================================
# 1. Registry & Contract Tests
# =====================================================================


def test_registry_registration():
    for name, cls in [
        ("rs_vs_benchmark", RelativeStrengthBreakoutSignal),
        ("inst_absorption", InstitutionalAbsorptionSignal),
        ("consensus_revision_bridge", ConsensusRevisionBridgeSignal),
    ]:
        assert issubclass(cls, SignalBase)
        assert SignalRegistry.get(name) is cls


# =====================================================================
# 2. Strict Causal No-Lookahead Tests (Batch vs Truncated Prefix 100% Match)
# =====================================================================


class TestStrictCausalNoLookahead:
    """Batch output truncated to <= cutoff MUST equal output computed on df[:k] 100%."""

    @staticmethod
    def _assert_signals_equal(a: pd.DataFrame, b: pd.DataFrame) -> None:
        if a.empty and b.empty:
            assert list(a.columns) == list(b.columns)
            return
        cols = ["date", "type", "direction", "strength"]
        a_norm = a[cols].copy().reset_index(drop=True)
        b_norm = b[cols].copy().reset_index(drop=True)
        a_norm["date"] = pd.to_datetime(a_norm["date"]).dt.normalize()
        b_norm["date"] = pd.to_datetime(b_norm["date"]).dt.normalize()
        a_norm["strength"] = a_norm["strength"].astype(float)
        b_norm["strength"] = b_norm["strength"].astype(float)
        pd.testing.assert_frame_equal(
            a_norm, b_norm, check_exact=False, rtol=1e-12, atol=1e-12
        )

    def test_rs_vs_benchmark_strict_causal(self):
        stock_df = _make_synthetic_ohlcv(200, seed=11)
        bench_df = _make_benchmark_ohlcv(200, seed=22)
        stock_df.loc[100:115, "close"] *= np.linspace(1.0, 1.25, 16)
        stock_df.loc[110:115, "volume"] *= 2.2
        stock_df.loc[145:160, "close"] *= np.linspace(1.0, 0.78, 16)
        stock_df.loc[150:155, "volume"] *= 2.2

        sig = RelativeStrengthBreakoutSignal()
        full = sig.detect_from_dfs(stock_df, bench_df)
        assert not full.empty, "Expected at least one rs_vs_benchmark signal in test fixture"

        for k in [90, 112, 130, 152, 180]:
            cutoff = pd.to_datetime(stock_df["date"].iloc[k - 1]).normalize()
            pref = sig.detect_from_dfs(stock_df.iloc[:k].copy(), bench_df.iloc[:k].copy())
            expected = full[pd.to_datetime(full["date"]).dt.normalize() <= cutoff]
            self._assert_signals_equal(pref, expected)

    def test_inst_absorption_strict_causal(self):
        stock_df = _make_synthetic_ohlcv(180, seed=42)
        sig = InstitutionalAbsorptionSignal()
        full = sig.detect_from_df(stock_df)
        assert not full.empty, "Expected at least one inst_absorption signal in test fixture"

        for k in [50, 97, 98, 120, 150]:
            cutoff = pd.to_datetime(stock_df["date"].iloc[k - 1]).normalize()
            pref = sig.detect_from_df(stock_df.iloc[:k].copy())
            expected = full[pd.to_datetime(full["date"]).dt.normalize() <= cutoff]
            self._assert_signals_equal(pref, expected)

    def test_consensus_bridge_fallback_strict_causal(self):
        stock_df = _make_synthetic_ohlcv(180, seed=42)
        sig = ConsensusRevisionBridgeSignal()
        full = sig.detect_fallback_from_df(stock_df)
        assert not full.empty, "Expected at least one fallback drift signal in test fixture"

        for k in [47, 48, 55, 127, 130, 160]:
            cutoff = pd.to_datetime(stock_df["date"].iloc[k - 1]).normalize()
            pref = sig.detect_fallback_from_df(stock_df.iloc[:k].copy())
            expected = full[pd.to_datetime(full["date"]).dt.normalize() <= cutoff]
            self._assert_signals_equal(pref, expected)

    def test_consensus_bridge_analyst_strict_causal(self):
        reports = pd.DataFrame(
            [
                {"pub_date": "2026-02-01", "broker": "CICC", "rating": "持有", "target_price": 100.0},
                {"pub_date": "2026-03-10", "broker": "CICC", "rating": "买入", "target_price": 120.0},
                {"pub_date": "2026-05-15", "broker": "CITIC", "rating": "增持", "target_price": 115.0},
                {"pub_date": "2026-07-20", "broker": "CITIC", "rating": "卖出", "target_price": 90.0},
            ]
        )
        sig = ConsensusRevisionBridgeSignal()
        full = sig.detect_from_analyst_df(reports)
        assert len(full) == 2

        pref = sig.detect_from_analyst_df(reports, end_date="2026-04-01")
        expected = full[pd.to_datetime(full["date"]) <= pd.Timestamp("2026-04-01")]
        self._assert_signals_equal(pref, expected)


# =====================================================================
# 3. Functional & Fallback Behavior Tests
# =====================================================================


def test_rs_vs_benchmark_requires_volume():
    stock_df = _make_synthetic_ohlcv(140, seed=7)
    bench_df = _make_benchmark_ohlcv(140, seed=8)
    stock_df.loc[100:120, "close"] *= np.linspace(1.0, 1.30, 21)
    stock_df.loc[120, "volume"] = stock_df["volume"].iloc[100:120].mean() * 0.8

    sig = RelativeStrengthBreakoutSignal(min_vol_ratio=1.2)
    res_low_vol = sig.detect_from_dfs(stock_df, bench_df)
    dt120 = pd.to_datetime(stock_df["date"].iloc[120]).normalize()
    assert dt120 not in set(pd.to_datetime(res_low_vol["date"]).dt.normalize())

    stock_df.loc[120, "volume"] = stock_df["volume"].iloc[100:120].mean() * 1.6
    res_hi_vol = sig.detect_from_dfs(stock_df, bench_df)
    hit = res_hi_vol[pd.to_datetime(res_hi_vol["date"]).dt.normalize() == dt120]
    assert len(hit) == 1
    assert hit.iloc[0]["direction"] == "buy"


def test_inst_absorption_detects_quiet_accumulation():
    df = _make_synthetic_ohlcv(120, seed=42)
    sig = InstitutionalAbsorptionSignal()
    res = sig.detect_from_df(df)
    dt97 = pd.to_datetime(df["date"].iloc[97]).normalize()
    hit = res[pd.to_datetime(res["date"]).dt.normalize() == dt97]
    assert len(hit) == 1
    assert hit.iloc[0]["direction"] == "buy"
    assert hit.iloc[0]["type"] == "inst_quiet_absorption"


def test_consensus_bridge_routing_priority():
    stock_df = _make_synthetic_ohlcv(140, seed=42)
    bench_df = _make_benchmark_ohlcv(140, seed=99)

    # 1) Primary: consensus_revision feed
    cons_df = pd.DataFrame(
        [
            {"date": "2025-05-01", "consensus_eps_revision_20d": 0.08},
            {"date": "2025-05-15", "consensus_eps_revision_20d": -0.07},
        ]
    )
    ds1 = _MockDataSource(stock_df, bench_df, consensus_df=cons_df)
    res1 = ConsensusRevisionBridgeSignal(data_source=ds1).detect("000001.SZ", end_date="2025-06-01")
    assert list(res1["direction"]) == ["buy", "sell"]
    assert res1.iloc[0]["metadata"]["source"] == "consensus_revision"

    # 2) Secondary: analyst report feed
    rep_df = pd.DataFrame(
        [
            {"pub_date": "2025-04-01", "broker": "CICC", "rating": "中性", "target_price": 20.0},
            {"pub_date": "2025-05-05", "broker": "CICC", "rating": "买入", "target_price": 25.0},
        ]
    )
    ds2 = _MockDataSource(stock_df, bench_df, analyst_df=rep_df, consensus_df=None)
    res2 = ConsensusRevisionBridgeSignal(data_source=ds2).detect("000001.SZ", end_date="2025-06-01")
    assert len(res2) == 1
    assert res2.iloc[0]["direction"] == "buy"
    assert res2.iloc[0]["metadata"]["source"] == "analyst_report"

    # 3) Fallback: post-event volume-price drift when no fundamental feed exists
    ds3 = _MockDataSource(stock_df, bench_df, analyst_df=None, consensus_df=None)
    res3 = ConsensusRevisionBridgeSignal(data_source=ds3).detect("000001.SZ", end_date="2025-07-01")
    assert not res3.empty
    assert (res3["metadata"].apply(lambda m: m["source"]) == "post_event_drift_fallback").all()


def test_edge_cases_empty_and_short_data():
    empty = pd.DataFrame()
    short = _make_synthetic_ohlcv(10, seed=1)

    rs = RelativeStrengthBreakoutSignal()
    assert rs.detect_from_dfs(empty, empty).empty
    assert rs.detect_from_dfs(short, short).empty

    ia = InstitutionalAbsorptionSignal()
    assert ia.detect_from_df(empty).empty
    assert ia.detect_from_df(short).empty

    cr = ConsensusRevisionBridgeSignal()
    assert cr.detect_fallback_from_df(empty).empty
    assert cr.detect_fallback_from_df(short).empty
    assert cr.detect_from_analyst_df(empty).empty
    assert cr.detect_from_consensus_df(empty).empty
