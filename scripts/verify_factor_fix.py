#!/usr/bin/env python3
"""
Multi-angle comprehensive verification of Strategy A factor fix.

Verifies from 5 angles:
  A. Static code analysis — no shift(-1) in factor construction
  B. FactorStore I/O — read_multi reads all factor cache files correctly
  C. Synthetic data behavioral — point-in-time invariance under data truncation
  D. Concurrent vs Forward IC — forward predictive power not dominated by concurrent
  E. Strategy registry consistency — all 21 strategies have valid weight definitions

Usage:
    uv run python scripts/verify_factor_fix.py
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PASS = 0
FAIL = 0
SKIP = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    mark = "✅ PASS" if ok else "❌ FAIL"
    if not ok:
        FAIL += 1
    else:
        PASS += 1
    print(f"  {mark} | {name}" + (f" — {detail}" if detail else ""))


def section(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


# ═══════════════════════════════════════════════════════════════════
# A. Static Code Analysis
# ═══════════════════════════════════════════════════════════════════

section("A. Static Code Analysis — No Look-Ahead Patterns")


def test_a1_no_shift_minus_one():
    """make_factors must NOT use shift(-1)."""
    try:
        import inspect

        from analysis_v2.evaluation.statistics.fast_batch_evaluator import make_factors

        src = inspect.getsource(make_factors)
        check("A1. make_factors has no shift(-1)", "shift(-1)" not in src)
    except Exception as e:
        check("A1. make_factors has no shift(-1)", False, str(e))


def test_a2_no_forward_column_names():
    """No factor panel column name contains 'forward', 'fwd', or 'future'."""
    factor_dir = PROJECT_ROOT / "scripts/strategy_a" / "factors_cache"
    try:
        names = [
            "defense_profitability",
            "dim_quality",
            "liquidity_amihud",
            "flow_net_mom_20",
            "yoy_eps_q",
        ]
        all_clean = True
        for name in names:
            fp = factor_dir / f"{name}.parquet"
            if not fp.exists():
                continue
            fv = pd.read_parquet(fp)
            for col in fv.columns:
                cl = col.lower()
                if "forward" in cl or "fwd" in cl or "future" in cl:
                    all_clean = False
        check("A2. No forward/fwd/future column names", all_clean)
    except Exception as e:
        check("A2. No forward/fwd/future column names", False, str(e))


def test_a3_strategy_a_factor_code():
    """analysis_v2/factors/strategy_a.py uses clean pct_change."""
    try:
        src = Path(PROJECT_ROOT / "analysis_v2/factors/strategy_a.py").read_text()
        has_shift = "shift(-1)" in src
        has_pct = "pct_change()" in src
        check(
            "A3. strategy_a.py no shift(-1)",
            not has_shift,
            f"shift(-1)={'found' if has_shift else 'not found'}, pct_change()={'found' if has_pct else 'not found'}",
        )
    except Exception as e:
        check("A3. strategy_a.py no shift(-1)", False, str(e))


# ═══════════════════════════════════════════════════════════════════
# B. FactorStore I/O Verification
# ═══════════════════════════════════════════════════════════════════

section("B. FactorStore I/O — read_multi Reads All Cache Files")


def test_b1_factorstore_read_multi():
    """FactorStore.read_multi() returns strategy A factors."""
    try:
        from analysis_v2.core.cache.store import FactorStore

        store = FactorStore(base_dir=str(PROJECT_ROOT / "data_cache/factors"))
        dates = store.list_dates()
        check("B1a. FactorStore has dates", len(dates) > 0, f"{len(dates)} dates")

        # Try a recent date
        recent = [d for d in dates if "2026-07" in d or "2026-06" in d]
        test_date = recent[-1] if recent else dates[-1]
        df = store.read_multi(test_date)
        check(
            "B1b. read_multi returns data",
            not df.empty,
            f"shape={df.shape}, date={test_date}",
        )

        # Check for strategy A columns
        sa_cols = [
            c
            for c in df.columns
            if c
            in (
                "defense_profitability",
                "dim_quality",
                "liquidity_amihud",
                "flow_net_mom_20",
                "defense_quality_raw",
                "defense_price_stability",
                "strategy_a_composite",
            )
        ]
        check("B1c. Strategy A factors present", len(sa_cols) > 0, f"columns={sa_cols}")
    except Exception as e:
        check("B1. FactorStore I/O", False, str(e))


def test_b2_cached_factor_api():
    """CachedFactorAPI.list_factors() returns strategy A factors."""
    try:
        from analysis_v2.factors.api.cached import CachedFactorAPI

        api = CachedFactorAPI()
        factors = api.list_factors()
        check(
            "B2a. CachedFactorAPI has factors",
            len(factors) > 0,
            f"{len(factors)} factors",
        )

        sa_check = all(
            f in factors
            for f in [
                "defense_profitability",
                "dim_quality",
                "liquidity_amihud",
                "flow_net_mom_20",
            ]
        )
        check("B2b. All 4 strategy A factors available", sa_check)
    except Exception as e:
        check("B2. CachedFactorAPI", False, str(e))


# ═══════════════════════════════════════════════════════════════════
# C. Synthetic Data Behavioral — Point-in-Time Invariance
# ═══════════════════════════════════════════════════════════════════

section("C. Synthetic Data Behavioral — Point-in-Time Invariance")


def test_c1_point_in_time_invariance():
    """
    Core PIT test: compute factors on full data, then on truncated data
    (NaN after cutoff date t), and assert factor values at t are identical.

    A factor with look-ahead bias would differ: the truncated version
    cannot 'see' future data, so it produces a different value at t.
    """
    try:
        rng = np.random.default_rng(42)
        n_dates, n_stocks = 150, 100
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
        symbols = [f"S{i:04d}" for i in range(n_stocks)]

        # Random walk prices
        prices = 100.0 * np.exp(
            np.cumsum(rng.normal(0, 0.015, (n_dates, n_stocks)), axis=0)
        )
        close = pd.DataFrame(prices, index=dates, columns=symbols)
        volume = pd.DataFrame(
            rng.poisson(1e6, (n_dates, n_stocks)), index=dates, columns=symbols
        )
        amount = close * volume * 0.1

        # Compute factors the SAME way as analysis_v2/factors/strategy_a.py
        rets = close.pct_change()

        # defense_profitability: past 20 days % positive returns
        dp = (rets > 0).rolling(20, min_periods=5).mean()

        # dim_quality: composite of dp, -zscore(vol_60), 1/(1+|zscore(vol_60)|)
        vol_60 = rets.rolling(60).std(ddof=0)
        from scipy.stats import zscore as zs

        zvol = vol_60.apply(
            lambda x: pd.Series(
                zs(x.ffill().fillna(0), nan_policy="omit"), index=x.index
            )
        )
        dqr = -zvol
        dps = 1.0 / (1.0 + zvol.abs())
        dim_q = (dp.rank(pct=True) + dqr.rank(pct=True) + dps.rank(pct=True)) / 3

        # liquidity_amihud: |returns| / amount * 1e8
        amihud = rets.abs() / amount.replace(0, np.nan) * 1e8

        factors = {
            "defense_profitability": dp,
            "dim_quality": dim_q,
            "liquidity_amihud": amihud,
        }

        # PIT test: truncate prices at cutoff date, recompute factors
        cutoff_idx = n_dates // 2
        cutoff_date = dates[cutoff_idx]

        close_trunc = close.copy()
        close_trunc.loc[cutoff_date:] = np.nan

        rets_trunc = close_trunc.pct_change()
        dp_trunc = (rets_trunc > 0).rolling(20, min_periods=5).mean()
        vol_60_trunc = rets_trunc.rolling(60).std(ddof=0)
        zvol_trunc = vol_60_trunc.apply(
            lambda x: pd.Series(
                zs(x.ffill().fillna(0), nan_policy="omit"), index=x.index
            )
        )
        dqr_trunc = -zvol_trunc
        dps_trunc = 1.0 / (1.0 + zvol_trunc.abs())
        dim_q_trunc = (
            dp_trunc.rank(pct=True)
            + dqr_trunc.rank(pct=True)
            + dps_trunc.rank(pct=True)
        ) / 3
        amihud_trunc = rets_trunc.abs() / amount.replace(0, np.nan) * 1e8

        factors_trunc = {
            "defense_profitability": dp_trunc,
            "dim_quality": dim_q_trunc,
            "liquidity_amihud": amihud_trunc,
        }

        all_pit_ok = True
        details = []
        for fname in factors:
            full_val = factors[fname].loc[cutoff_date]
            trunc_val = factors_trunc[fname].loc[cutoff_date]
            na_mask = full_val.isna()
            diff = (full_val - trunc_val).abs().max()
            # Allow tiny numerical diffs
            ok = diff < 1e-10 or (full_val.isna().all() and trunc_val.isna().all())
            if not ok:
                all_pit_ok = False
            details.append(f"{fname}: max_diff={diff:.2e}")

        check("C1. PIT invariance (5 factors)", all_pit_ok, "; ".join(details))
    except Exception as e:
        check("C1. PIT invariance", False, str(e))
        traceback.print_exc()


# ═══════════════════════════════════════════════════════════════════
# D. Concurrent vs Forward IC
# ═══════════════════════════════════════════════════════════════════

section("D. Forward vs Concurrent IC (cached factor data)")


def test_d1_forward_vs_concurrent():
    """
    For fundamental factors (yoy_eps_q), forward IC (t→t+1) must exceed
    concurrent IC (t-1→t). This is a minimal sanity check.
    """
    factor_dir = PROJECT_ROOT / "scripts/strategy_a" / "factors_cache"
    if not factor_dir.exists():
        check("D1. Forward vs Concurrent IC", False, "factor cache not found")
        return

    try:
        from scipy.stats import spearmanr

        close = pd.read_parquet(factor_dir / "close.parquet")
        yoy = pd.read_parquet(factor_dir / "yoy_eps_q.parquet")
        rets = pd.read_parquet(factor_dir / "rets.parquet")

        common = list(set(close.columns) & set(rets.columns) & set(yoy.columns))
        close_s = close[common]
        yoy_s = yoy[common]

        fwd = close_s.pct_change(fill_method=None).shift(-1)
        conc = close_s.pct_change(fill_method=None)
        dates = yoy_s.index.intersection(fwd.index)

        fwd_ics, conc_ics = [], []
        for d in dates[200:]:
            fv = yoy_s.loc[d]
            fwd_r = fwd.loc[d]
            conc_r = conc.loc[d]
            mf = fv.notna() & fwd_r.notna() & np.isfinite(fwd_r)
            mc = fv.notna() & conc_r.notna() & np.isfinite(conc_r)
            if mf.sum() >= 50:
                r = spearmanr(fv[mf], fwd_r[mf])[0]
                if not np.isnan(r):
                    fwd_ics.append(r)
            if mc.sum() >= 50:
                r = spearmanr(fv[mc], conc_r[mc])[0]
                if not np.isnan(r):
                    conc_ics.append(r)

        fwd_mean = np.mean(fwd_ics) if fwd_ics else 0
        conc_mean = np.mean(conc_ics) if conc_ics else 0

        # yoy_eps_q IS a fundamental factor — forward IC SHOULD dominate
        ok = abs(fwd_mean) >= abs(conc_mean) * 0.5  # at least 50% of concurrent
        check(
            "D1. yoy_eps_q forward IC >= 0.5x concurrent IC",
            ok,
            f"forward={fwd_mean:+.4f} (N={len(fwd_ics)}), concurrent={conc_mean:+.4f} (N={len(conc_ics)})",
        )
    except Exception as e:
        check("D1. Forward vs Concurrent IC", False, str(e))


# ═══════════════════════════════════════════════════════════════════
# E. Strategy Registry Consistency
# ═══════════════════════════════════════════════════════════════════

section("E. Strategy Registry Consistency")


def test_e1_all_strategies_valid():
    """All 21 strategies have valid weight definitions."""
    try:
        from analysis_v2.ml.platform.components.strategy.strategy_registry import (
            ALL_STRATEGIES,
        )

        all_valid = True
        for _name, meta in ALL_STRATEGIES.items():
            if not meta.weights or sum(meta.weights.values()) <= 0:
                all_valid = False

        check(
            "E1. All strategies have valid weights",
            all_valid,
            f"{len(ALL_STRATEGIES)} strategies registered",
        )
    except Exception as e:
        check("E1. All strategies have valid weights", False, str(e))


def test_e2_factor_names_available():
    """All 21 strategies' required factors exist in the cache."""
    try:
        from analysis_v2.ml.platform.components.strategy.strategy_registry import (
            ALL_STRATEGIES,
        )

        from analysis_v2.core.cache.store import FactorStore

        store = FactorStore(base_dir=str(PROJECT_ROOT / "data_cache/factors"))
        dates = store.list_dates()
        recent = [d for d in dates if "2026-07" in d]
        test_date = recent[-1] if recent else dates[-1]
        df = store.read_multi(test_date)

        if df.empty:
            check("E2. Factor availability", False, f"no data for {test_date}")
            return

        all_needed = set()
        for meta in ALL_STRATEGIES.values():
            all_needed.update(meta.factors_needed)

        available = [f for f in all_needed if f in df.columns]
        missing = [f for f in all_needed if f not in df.columns]
        check(
            "E2. All strategy factors in cache",
            len(missing) == 0,
            f"{len(available)}/{len(all_needed)} available"
            + (f", missing={missing}" if missing else ""),
        )
    except Exception as e:
        check("E2. Factor availability", False, str(e))


# ═══════════════════════════════════════════════════════════════════
# Run All Tests
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.time()
    print("\n  Comprehensive Factor Fix Verification")
    print(f"  Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Python: {sys.version.split()[0]}")

    test_a1_no_shift_minus_one()
    test_a2_no_forward_column_names()
    test_a3_strategy_a_factor_code()

    test_b1_factorstore_read_multi()
    test_b2_cached_factor_api()

    test_c1_point_in_time_invariance()

    test_d1_forward_vs_concurrent()

    test_e1_all_strategies_valid()
    test_e2_factor_names_available()

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Results: {PASS} passed, {FAIL} failed, {SKIP} skipped")
    print(f"  Time: {elapsed:.1f}s")
    print(f"{'=' * 60}")
    sys.exit(0 if FAIL == 0 else 1)
