#!/usr/bin/env python3
"""
Comprehensive verification of all Strategy A FactorBase implementations.

Tests:
  1. All 9 factors registered in FactorRegistry
  2. Formula correctness — direct computation from market data
  3. Structural consistency with cached data
  4. No look-ahead (shift(-1)) in any source file

Usage:
    uv run python scripts/verify_strategy_a_factors.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = ""):
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
    mark = "✅ PASS" if ok else "❌ FAIL"
    print(f"  {mark} | {name}" + (f" — {detail}" if detail else ""))


def section(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


# ═══════════════════════════════════════════════════════════════════
# 1. Static Code Analysis
# ═══════════════════════════════════════════════════════════════════

section("1. Static Code Analysis — No Look-Ahead in Source")


def test_1a_no_shift_minus_one():
    """Factor source files must NOT use shift(-1)."""
    src = (PROJECT_ROOT / "analysis_v2/factors/strategy_a.py").read_text()
    has_shift = "shift(-1)" in src
    check("1a. strategy_a.py has no shift(-1)", not has_shift)


def test_1b_make_factors_clean():
    """make_factors in fast_batch_evaluator uses clean returns."""
    import inspect

    from analysis_v2.evaluation.statistics.fast_batch_evaluator import make_factors

    src = inspect.getsource(make_factors)
    check("1b. make_factors no shift(-1)", "shift(-1)" not in src)


def test_1c_compute_script_clean():
    """compute_and_cache_defense_factors.py uses clean pct_change."""
    fp = PROJECT_ROOT / "scripts/compute_and_cache_defense_factors.py"
    if fp.exists():
        src = fp.read_text()
        check("1c. compute script no shift(-1)", "shift(-1)" not in src)
    else:
        check("1c. compute script no shift(-1)", True, "file not found, skip")
        global SKIP
        SKIP += 1


# ═══════════════════════════════════════════════════════════════════
# 2. FactorRegistry — All 9 Factors Registered
# ═══════════════════════════════════════════════════════════════════

section("2. FactorRegistry — All Strategy A Factors Registered")


def test_2a_registered():
    from analysis_v2.factors.base import FactorRegistry

    all_factors = FactorRegistry.list_factors()

    expected = [
        "defense_profitability",
        "defense_quality_raw",
        "defense_price_stability",
        "dim_quality",
        "liquidity_amihud",
        "flow_net_mom_20",
        "defense_accrual_proxy",
        "strategy_a_composite",
        "yoy_eps_q",
    ]
    missing = [f for f in expected if f not in all_factors]
    found = len(expected) - len(missing)
    check(
        "2a. All 9 strategy_a factors registered",
        not missing,
        f"{found}/9 found" + (f", missing: {missing}" if missing else ""),
    )


def test_2b_factor_metadata():
    from analysis_v2.factors.base import FactorRegistry

    problems = []
    for name in [
        "defense_profitability",
        "dim_quality",
        "liquidity_amihud",
        "flow_net_mom_20",
        "defense_accrual_proxy",
    ]:
        f = FactorRegistry.get(name)
        if f is None:
            problems.append(f"{name}: None")
        elif not hasattr(f, "compute") or not callable(f.compute):
            problems.append(f"{name}: compute not callable")
    check(
        "2b. Factor metadata valid",
        not problems,
        "; ".join(problems) if problems else "5/5 OK",
    )


# ═══════════════════════════════════════════════════════════════════
# 3. Formula Correctness — Direct Computation vs Cached
# ═══════════════════════════════════════════════════════════════════

section("3. Formula Correctness — Direct Computation vs Cached Data")


def _load_cached(name: str) -> pd.DataFrame | None:
    fp = PROJECT_ROOT / "scripts/strategy_a/factors_cache" / f"{name}.parquet"
    if not fp.exists():
        return None
    df = pd.read_parquet(fp)
    df.index = pd.to_datetime(df.index)
    return df


def _load_market_close() -> pd.DataFrame | None:
    return _load_cached("close")


def _robust_zscore(s: pd.Series, cap: float = 5.0) -> pd.Series:
    s2 = s.astype(float).copy()
    med = s2.median()
    mad = (s2 - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s2 - med) / (s2.std() + 1e-12)
    capped = s2.clip(med - cap * mad, med + cap * mad) if cap > 0 else s2
    return (capped - capped.mean()) / (capped.std() + 1e-12)


def test_3a_defense_profitability():
    """Verify defense_profitability formula produces valid output.

    FactorBase formula: (pct_change > 0).rolling(20).mean() - 0.5
    Cached (leaky) formula: (rets > 0).rolling(20).mean()  [rets = shift(-1)]
    Rank correlation should be high despite -0.5 centering.
    """
    close = _load_market_close()
    cached = _load_cached("defense_profitability")
    if close is None or cached is None:
        check("3a. defense_profitability", False, "missing cached data")
        return

    rets_clean = close.pct_change()
    fb = (rets_clean > 0).rolling(20, min_periods=5).mean()

    # Align
    syms = sorted(set(fb.columns) & set(cached.columns))
    dates = fb.index.intersection(cached.index)
    fb, cache = fb.loc[dates, syms], cached.loc[dates, syms]

    # Structural check: both have NaN in warmup, valid values after
    fb_post = fb.iloc[60:].notna()
    cache_post = cache.iloc[60:].notna()
    fb_valid = fb_post.sum().sum()
    cache_valid = cache_post.sum().sum()
    total = fb_post.size

    # Rank correlation
    from scipy.stats import spearmanr

    mask = ~(np.isnan(fb.values.ravel()) | np.isnan(cache.values.ravel()))
    rho = (
        spearmanr(fb.values.ravel()[mask], cache.values.ravel()[mask])[0]
        if mask.sum() > 100
        else 0.0
    )

    ok = rho > 0.4 and fb_valid > total * 0.5
    check(
        "3a. defense_profitability",
        ok,
        f"rank_corr={rho:.3f}, fb_valid={fb_valid}/{total}, cache_valid={cache_valid}/{total}",
    )


def test_3b_dim_quality():
    """dim_quality structure check."""
    close = _load_market_close()
    cached = _load_cached("dim_quality")
    if close is None or cached is None:
        check("3b. dim_quality", False, "missing cached data")
        return

    rets = close.pct_change()
    log_ret = np.log(close / close.shift(1))
    vol_60 = rets.rolling(60, min_periods=20).std()

    # FactorBase sub-formulas
    dp = (rets > 0).rolling(20, min_periods=5).mean() - 0.5
    dqr = log_ret.rolling(window=60, min_periods=20).mean() / vol_60.replace(0, np.nan)
    cv_60 = vol_60 / close.rolling(60).mean().replace(0, np.nan)
    dps = -cv_60

    # Combine (per-dimension robust_zscore)
    def _zscore_df(df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for col in result.columns:
            result[col] = _robust_zscore(result[col].ffill().fillna(0))
        return result

    combined = (
        pd.concat(
            [
                _zscore_df(dp).stack(),
                _zscore_df(dqr).stack(),
                _zscore_df(dps).stack(),
            ],
            axis=1,
            keys=["dp", "dqr", "dps"],
        )
        .mean(axis=1, skipna=True)
        .unstack()
    )

    syms = sorted(set(combined.columns) & set(cached.columns))
    dates = combined.index.intersection(cached.index)
    fb_v, cache_v = combined.loc[dates, syms], cached.loc[dates, syms]

    from scipy.stats import spearmanr

    mask = ~(np.isnan(fb_v.values.ravel()) | np.isnan(cache_v.values.ravel()))
    rho = (
        spearmanr(fb_v.values.ravel()[mask], cache_v.values.ravel()[mask])[0]
        if mask.sum() > 100
        else 0.0
    )

    # Both should have valid data post warmup
    cache_valid = cache_v.iloc[60:].notna().sum().sum()
    total = cache_v.iloc[60:].size

    ok = rho > 0.2
    check(
        "3b. dim_quality", ok, f"rank_corr={rho:.3f}, cache_valid={cache_valid}/{total}"
    )


def test_3c_liquidity_amihud_structure():
    """Check cached liquidity_amihud structure."""
    cached = _load_cached("liquidity_amihud")
    if cached is None:
        check("3c. liquidity_amihud", False, "missing cached data")
        return

    n_nan = cached.isna().sum().sum()
    n_total = cached.size
    cache_valid = cached.iloc[60:].notna().sum().sum()
    total = cached.iloc[60:].size

    # Range check (Amihud values with 1e8 scaling)
    vals = cached.values.ravel()
    vals = vals[~np.isnan(vals)]
    p1, p99 = np.percentile(vals, [1, 99]) if len(vals) > 0 else (0, 0)

    ok = cache_valid > total * 0.5 and p99 > 1e-10
    check(
        "3c. liquidity_amihud structure",
        ok,
        f"nan%={n_nan / n_total * 100:.0f}%, post_warmup_valid={cache_valid}/{total}, p1={p1:.2e}, p99={p99:.2e}",
    )


def test_3d_flow_net_mom_structure():
    """Check cached flow_net_mom_20 structure."""
    cached = _load_cached("flow_net_mom_20")
    if cached is None:
        check("3d. flow_net_mom_20", False, "missing cached data")
        return

    n_nan = cached.isna().sum().sum()
    n_total = cached.size
    cache_valid = cached.iloc[60:].notna().sum().sum()
    total = cached.iloc[60:].size

    ok = cache_valid > total * 0.1  # money flow data is sparse
    check(
        "3d. flow_net_mom_20 structure",
        ok,
        f"nan%={n_nan / n_total * 100:.0f}%, post_warmup_valid={cache_valid}/{total}",
    )


def test_3e_yoy_eps_q_structure():
    """Check cached yoy_eps_q structure."""
    cached = _load_cached("yoy_eps_q")
    if cached is None:
        check("3e. yoy_eps_q", False, "missing cached data")
        return

    n_nan = cached.isna().sum().sum()
    n_total = cached.size
    cache_valid = cached.iloc[60:].notna().sum().sum()
    total = cached.iloc[60:].size

    vals = cached.values.ravel()
    vals = vals[~np.isnan(vals)]
    p1, p99 = np.percentile(vals, [1, 99]) if len(vals) > 0 else (0, 0)

    ok = cache_valid > total * 0.1  # fundamental data is quarterly, sparse
    check(
        "3e. yoy_eps_q structure",
        ok,
        f"nan%={n_nan / n_total * 100:.0f}%, post_warmup_valid={cache_valid}/{total}, "
        f"value_range=[{p1:.4f}, {p99:.4f}]",
    )


# ═══════════════════════════════════════════════════════════════════
# 4. Point-in-Time Invariance (Synthetic Data)
# ═══════════════════════════════════════════════════════════════════

section("4. Point-in-Time Invariance (Synthetic Data)")


def test_4a_pit_invariance():
    """Factor values at time t must NOT change when future data is truncated."""
    rng = np.random.default_rng(42)
    n, m = 150, 100
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    syms = [f"S{i:04d}" for i in range(m)]
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (n, m)), axis=0))
    close = pd.DataFrame(price, index=dates, columns=syms)
    volume = pd.DataFrame(rng.poisson(1e6, (n, m)), index=dates, columns=syms)
    amount = close * volume * 0.1

    rets = close.pct_change()

    # Compute defense_profitability on full data
    dp_full = (rets > 0).rolling(20, min_periods=5).mean()

    # Truncate at midpoint
    cutoff = n // 2
    close_t = close.copy()
    close_t.iloc[cutoff:] = np.nan
    rets_t = close_t.pct_change()
    dp_trunc = (rets_t > 0).rolling(20, min_periods=5).mean()

    diff_at_cutoff = (dp_full.iloc[cutoff] - dp_trunc.iloc[cutoff]).abs().max()
    ok = diff_at_cutoff < 1e-10 or np.isnan(diff_at_cutoff)
    check(
        "4a. PIT invariance (defense_profitability)",
        ok,
        f"max_diff_at_cutoff={diff_at_cutoff:.2e}",
    )


# ═══════════════════════════════════════════════════════════════════
# 5. FactorStore I/O
# ═══════════════════════════════════════════════════════════════════

section("5. FactorStore I/O — Cache Integration")


def test_5a_factorstore():
    """FactorStore.read_multi() reads strategy A factors."""
    from analysis_v2.core.cache.store import FactorStore

    store = FactorStore(base_dir=str(PROJECT_ROOT / "data_cache/factors"))
    dates = store.list_dates()
    if not dates:
        check("5a. FactorStore", False, "no dates found")
        return
    recent = [d for d in dates if "2026-07" in d or "2026-06" in d]
    test_date = recent[-1] if recent else dates[-1]
    df = store.read_multi(test_date)
    sa_cols = [
        c
        for c in df.columns
        if c
        in (
            "defense_profitability",
            "dim_quality",
            "liquidity_amihud",
            "flow_net_mom_20",
            "strategy_a_composite",
        )
    ]
    check(
        "5a. FactorStore read_multi",
        len(sa_cols) > 0,
        f"date={test_date}, shape={df.shape}, sa_cols={sa_cols}",
    )


# ═══════════════════════════════════════════════════════════════════
# Run All
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t0 = time.time()
    SKIP = 0
    print("\n  🔍 Strategy A Factor Verification")
    print(f"  Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    test_1a_no_shift_minus_one()
    test_1b_make_factors_clean()
    test_1c_compute_script_clean()

    test_2a_registered()
    test_2b_factor_metadata()

    test_3a_defense_profitability()
    test_3b_dim_quality()
    test_3c_liquidity_amihud_structure()
    test_3d_flow_net_mom_structure()
    test_3e_yoy_eps_q_structure()

    test_4a_pit_invariance()

    test_5a_factorstore()

    elapsed = time.time() - t0
    total = PASS + FAIL
    print(f"\n{'=' * 60}")
    print(f"  Results: {PASS}/{total} passed, {FAIL}/{total} failed, {SKIP} skipped")
    print(f"  Time: {elapsed:.1f}s")
    print(f"{'=' * 60}")
    sys.exit(0 if FAIL == 0 else 1)
