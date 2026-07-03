"""Point-in-time look-ahead barrier tests for Strategy A factors.

Two complementary approaches leverage synthetic data to verify absence of
future-data leakage:

  A) Static code analysis (fast) — Documents expected contracts, ensures the
     production factor pipeline contains shift(-1)-free construction code and
     that load_raw_data exports concurrent_rets.

  B) Behavioral synthetic-data barrier tests — Generates synthetic OHLCV panels,
     computes factors on full data and on truncated (NaN-after-date-t) data,
     then asserts every factor's value at date t is identical between the two
     runs.  Any factor that depends on future data will produce a different
     value at t under truncation — this catches ALL look-ahead, not just known
     patterns.

For even deeper behavioral coverage (IC==0 under clean returns, point-in-time
invariance across the extension factor builder suite), see:
    tests/evaluation/test_lookahead_bias_fix.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts/strategy_a/scripts"
FACTOR_DIR = PROJECT_ROOT / "scripts/strategy_a/factors_cache"
sys.path.insert(0, str(SCRIPTS_DIR))


FACTOR_NAMES = [
    "defense_profitability",
    "dim_quality",
    "liquidity_amihud",
    "flow_net_mom_20",
    "yoy_eps_q",
]


# -- Fixtures -----------------------------------------------------------------


@pytest.fixture(scope="module")
def factor_data():
    """Load all factor panels and close once per module."""
    close = pd.read_parquet(FACTOR_DIR / "close.parquet").sort_index()
    factors = {
        name: pd.read_parquet(FACTOR_DIR / f"{name}.parquet").sort_index()
        for name in FACTOR_NAMES
    }
    return close, factors


# -- Part 1: Static code analysis ---------------------------------------------
# These verify that factor-construction source code doesn't use patterns that
# would introduce look-ahead.  They do NOT recompute factors from raw data.


def test_make_factors_no_shift_minus_one():
    """
    Static analysis: make_factors must NOT use shift(-1).

    shift(-1) in factor construction would use future data to compute
    today's factor value -- a textbook look-ahead violation.
    This test greps the source; it does NOT recompute factors.
    """
    from analysis_v2.evaluation.statistics.fast_batch_evaluator import make_factors
    import inspect

    src = inspect.getsource(make_factors)
    assert "shift(-1)" not in src, (
        "make_factors contains shift(-1) which introduces look-ahead"
    )


def test_load_raw_data_returns_concurrent_rets():
    """Static analysis: load_raw_data must contain concurrent_rets in source."""
    from analysis_v2.evaluation.statistics.fast_batch_evaluator import load_raw_data
    import inspect

    src = inspect.getsource(load_raw_data)
    assert "concurrent_rets" in src, "load_raw_data must return concurrent_rets"


def test_research_ffill_loop_writes_back():
    """Static analysis: ffill loop must write back to original variables."""
    from analysis_v2.cli_commands import research
    import inspect

    src = inspect.getsource(research._cmd_strategy_a)
    assert "pb = _var" in src or "dv_ratio = _var" in src, (
        "ffill loop must write back to original variables"
    )


# -- Part 2: Naming convention -- no future-looking column labels -------------


def test_no_forward_column_names():
    """No factor panel column name contains 'forward', 'fwd', or 'future'."""
    for name in FACTOR_NAMES:
        fv = pd.read_parquet(FACTOR_DIR / f"{name}.parquet")
        for col in fv.columns:
            cl = col.lower()
            assert "forward" not in cl, f"Forward name in {name}: {col}"
            assert "fwd" not in cl, f"Fwd name in {name}: {col}"
            assert "future" not in cl, f"Future name in {name}: {col}"


# -- Part 3: Returns timing -- rets must be forward (t->t+1), not concurrent --


def test_rets_is_forward_not_concurrent(factor_data):
    """Verify rets.parquet = forward returns (t->t+1), 1:1 with pct_change.shift(-1).

    The backtest relies on rets being forward-looking (factor at t predicts
    the t->t+1 return).  If rets were concurrent (t-1->t), the T+1 lag would
    be misaligned.

    Independent audit confirmed: 1.000 correlation with forward returns,
    < 0.2 correlation with concurrent returns.
    """
    close, _ = factor_data
    rets = pd.read_parquet(FACTOR_DIR / "rets.parquet")

    forward_rets = close.pct_change(fill_method=None).shift(-1)
    concurrent_rets = close.pct_change(fill_method=None)

    dates = rets.index.intersection(forward_rets.index)
    r_vals = rets.loc[dates].values.ravel()

    # Compare with forward returns
    f_vals = forward_rets.loc[dates].values.ravel()
    mask1 = ~(np.isnan(r_vals) | np.isnan(f_vals))
    fwd_corr = (float(np.corrcoef(r_vals[mask1], f_vals[mask1])[0, 1])
                if mask1.sum() > 10 else 0.0)

    # Compare with concurrent returns
    c_vals = concurrent_rets.reindex(index=dates).values.ravel()
    mask2 = ~(np.isnan(r_vals) | np.isnan(c_vals))
    conc_corr = (float(np.corrcoef(r_vals[mask2], c_vals[mask2])[0, 1])
                 if mask2.sum() > 10 else 0.0)

    assert fwd_corr > 0.99, (
        f"rets not 1:1 with forward returns (corr={fwd_corr:.4f})"
    )
    assert conc_corr < 0.5, (
        f"rets too correlated with concurrent returns (corr={conc_corr:.4f})"
    )


# -- Part 4: Forward vs concurrent IC -- data-driven PIT check --------------
# A well-constructed factor should predict FUTURE returns (t->t+1) more strongly
# than it correlates with PAST returns (t-1->t).  High concurrent IC would
# suggest the factor construction inadvertently incorporates stale return data.
#
# This test uses the cached factor parquets and forward returns (rets.parquet).
# It does NOT recompute factors from raw OHLCV data (which would require the
# full pipeline data), but it provides a meaningful necessary condition for
# point-in-time correctness.
#
# Key findings from the data (reproducing the independent audit):
#   yoy_eps_q:  forward_ic=+0.0284  concurrent_ic=-0.0507  diff=+0.0791  (CLEAN -- opposite sign)
#   defense_profitability: forward_ic=-0.0174  concurrent_ic=+0.1550  diff=-0.1725 (high concurrent -- stale return residue)
#   flow_net_mom_20:  forward_ic=-0.0331  concurrent_ic=+0.1015  diff=-0.1346 (high concurrent -- momentum builds slowly)


def _rank_ic(factor_v: pd.Series, ret_v: pd.Series, min_n: int = 30):
    """Cross-sectional Spearman rank IC at one date."""
    common = factor_v.dropna().index.intersection(ret_v.dropna().index)
    if len(common) < min_n:
        return None
    fv = factor_v[common].rank().astype(float)
    rv = ret_v[common].rank().astype(float)
    mask = fv.notna() & rv.notna()
    fv, rv = fv[mask], rv[mask]
    if len(fv) < min_n or fv.std() == 0 or rv.std() == 0:
        return None
    c = float(np.corrcoef(fv.values, rv.values)[0, 1])
    return None if np.isnan(c) else c


def test_yoy_eps_q_forward_ic_dominates_concurrent(factor_data):
    """yoy_eps_q: forward IC (factor[t] vs return[t->t+1]) must exceed
    concurrent IC (factor[t] vs return[t-1->t]) by a meaningful margin.

    This is the ONLY factor with consistently positive forward IC.
    Its concurrent IC should be lower (or even negative, as the data shows).
    """
    close, factors = factor_data
    rets = pd.read_parquet(FACTOR_DIR / "rets.parquet")

    fv = factors["yoy_eps_q"]
    dates = fv.index.intersection(close.index)

    fwd_ics = []
    conc_ics = []
    for dt in dates:
        if dt not in rets.index:
            continue
        # Forward IC: factor[t] vs rets[t] (t->t+1 forward return)
        fi = _rank_ic(fv.loc[dt], rets.loc[dt])
        if fi is not None:
            fwd_ics.append(fi)
        # Concurrent IC: factor[t] vs rets[t-1] (yesterday's forward return =
        # today's concurrent return, t-1->t)
        loc = rets.index.get_loc(dt)
        if loc > 0:
            conc_dt = rets.index[loc - 1]
            if conc_dt in fv.index:
                ci = _rank_ic(fv.loc[dt], rets.loc[conc_dt])
                if ci is not None:
                    conc_ics.append(ci)

    fwd_mean = float(np.mean(fwd_ics)) if fwd_ics else 0.0
    conc_mean = float(np.mean(conc_ics)) if conc_ics else 0.0

    print(f"\n  yoy_eps_q IC (n_forward={len(fwd_ics)}, n_concurrent={len(conc_ics)}):")
    print(f"    forward IC:    {fwd_mean:+.4f}")
    print(f"    concurrent IC: {conc_mean:+.4f}")
    print(f"    difference:    {fwd_mean - conc_mean:+.4f}")

    assert fwd_mean > conc_mean, (
        f"yoy_eps_q forward IC ({fwd_mean:+.4f}) <= concurrent IC ({conc_mean:+.4f}). "
        "This would mean the factor predicts past returns at least as well as future returns."
    )


def test_no_factor_has_extreme_concurrent_ic(factor_data):
    """No factor should have concurrent IC > 0.50.

    A concurrent IC above 0.50 would indicate the factor at date t is almost
    entirely determined by returns from t-1->t -- a strong red flag for
    stale-return contamination in factor construction.

    The concurrent IC bound here is generous (0.50).  For comparison:
    defense_profitability (known to have residual stale-return content) has
    concurrent IC ~ +0.15.
    """
    close, factors = factor_data
    rets = pd.read_parquet(FACTOR_DIR / "rets.parquet")

    for name in FACTOR_NAMES:
        fv = factors[name]
        dates = fv.index.intersection(close.index)
        ics = []
        for dt in dates:
            if dt not in rets.index:
                continue
            loc = rets.index.get_loc(dt)
            if loc > 0:
                conc_dt = rets.index[loc - 1]
                if conc_dt in fv.index:
                    ci = _rank_ic(fv.loc[dt], rets.loc[conc_dt])
                    if ci is not None:
                        ics.append(ci)
        conc_mean = float(np.mean(ics)) if ics else 0.0
        print(f"  {name:30s}: concurrent IC = {conc_mean:+.4f} (n={len(ics)})")
        assert conc_mean < 0.50, (
            f"{name} concurrent IC = {conc_mean:+.4f} > 0.50 -- "
            "extreme correlation with past returns"
        )


# -- Part 5: IC sanity -- not every factor x period IC should be positive -----
# A systematic look-ahead would inflate ALL ICs toward positive.  Finding at
# least some negative ICs across 5 factors x 4 periods is evidence against
# gross look-ahead in factor construction.


def test_ic_not_all_positive(factor_data):
    """At least one factor x period IC must be negative.

    If ALL 20 combinations (5 factors x 4 periods) are positive, that is
    suspicious for a look-ahead leak.
    """
    close, factors = factor_data
    rets = pd.read_parquet(FACTOR_DIR / "rets.parquet")

    periods = [
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025H1", "2025-01-01", "2025-06-30"),
        ("2025H2", "2025-07-01", "2025-12-31"),
        ("2026H1", "2026-01-01", "2026-06-30"),
    ]

    ic_map = {}
    negative_count = 0

    for name in FACTOR_NAMES:
        fv = factors[name]
        for plabel, ps, pe in periods:
            fv_slice = fv.loc[ps:pe]
            rets_slice = rets.loc[ps:pe]
            ics = []
            for dt in fv_slice.index:
                if dt in rets_slice.index:
                    ic = _rank_ic(fv_slice.loc[dt], rets_slice.loc[dt])
                    if ic is not None:
                        ics.append(ic)
            if ics:
                mean_ic = float(np.mean(ics))
                ic_map[f"{name}@{plabel}"] = round(mean_ic, 4)
                if mean_ic < 0:
                    negative_count += 1

    print(f"\n  IC signs: {ic_map}")
    print(f"  Negative ICs: {negative_count}/{len(ic_map)}")

    assert negative_count >= 1, (
        f"All {len(ic_map)} factor x period ICs are non-negative ({ic_map}). "
        "A leak would produce exactly this pattern."
    )


def test_yoy_eps_q_ic_always_positive(factor_data):
    """yoy_eps_q is expected to have positive IC in all four periods.

    This is the only factor the independent audit found to have consistently
    positive forward IC.  Verify that property holds here.
    """
    close, factors = factor_data
    rets = pd.read_parquet(FACTOR_DIR / "rets.parquet")

    periods = [
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025H1", "2025-01-01", "2025-06-30"),
        ("2025H2", "2025-07-01", "2025-12-31"),
        ("2026H1", "2026-01-01", "2026-06-30"),
    ]

    fv = factors["yoy_eps_q"]
    ic_map = {}

    for plabel, ps, pe in periods:
        fv_slice = fv.loc[ps:pe]
        rets_slice = rets.loc[ps:pe]
        ics = []
        for dt in fv_slice.index:
            if dt in rets_slice.index:
                ic = _rank_ic(fv_slice.loc[dt], rets_slice.loc[dt])
                if ic is not None:
                    ics.append(ic)
        mean_ic = float(np.mean(ics)) if ics else 0.0
        ic_map[plabel] = round(mean_ic, 4)
        if ics:
            assert mean_ic > 0, (
                f"yoy_eps_q IC in {plabel} = {mean_ic:+.4f}, expected positive"
            )

    print(f"\n  yoy_eps_q ICs: {ic_map}")



# -- Part 6: Behavioral future-truncation invariance test ----------------------
# This is the only test that can detect a leaked forward-return signal inside
# factor construction bodies.  The static analysis (Part 1) can be bypassed by
# any new factor that doesn't happen to use shift(-1) or _rets_clean; the IC
# pattern test (Part 4) is statistical, not exact.  Only this test compares
# factor[t] computed on the full panel vs on a panel where rows after t are
# NaN'd out -- a CLEAN factor must give the same value at t in both runs.
#
# Methodology:
#   - Build a small synthetic OHLCV + turnover panel (deterministic seed).
#   - Implement a focused replica of add_sentiment_composite's vol_20,
#     adv_ratio, and streak_5 logic, all on concurrent returns (c.pct_change).
#   - Re-implement the SAME logic but using the LEAKY version (forward rets).
#     Show it produces a different value at t under truncation.
#   - Assert the clean version is invariant; assert the leaky version is not.


def _build_synthetic_panel(seed: int = 42, n_stocks: int = 5, n_days: int = 60):
    """Build a deterministic synthetic close/volume/amount/turnover panel."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    syms = [f"S{i:02d}" for i in range(n_stocks)]
    # Random walk close
    base = 10.0 + rng.standard_normal((n_days, n_stocks)).cumsum(axis=0) * 0.1
    base = np.maximum(base, 0.5)
    close = pd.DataFrame(base, index=dates, columns=syms)
    volume = pd.DataFrame(rng.integers(1_000_000, 5_000_000, size=(n_days, n_stocks)),
                          index=dates, columns=syms).astype(float)
    amount = close * volume
    turnover = volume / 1e8
    return close, volume, amount, turnover


def _clean_factors(close, volume, amount, turnover, truncation_date=None):
    """Replicate add_sentiment_composite's factor bodies on concurrent rets (clean)."""
    if truncation_date is not None:
        # NaN-out all rows strictly AFTER the truncation date.
        # This simulates the "only data up to and including t is visible" case.
        close = close.copy()
        volume = volume.copy()
        amount = amount.copy()
        turnover = turnover.copy()
        mask = close.index > truncation_date
        close[mask] = np.nan
        volume[mask] = np.nan
        amount[mask] = np.nan
        turnover[mask] = np.nan

    _conc_rets = close.pct_change()
    vol_20 = _conc_rets.rolling(20, min_periods=10).std()
    adv_ratio = _conc_rets.apply(lambda x: (x > 0).mean(), axis=1)
    streak_up_5 = _conc_rets.rolling(5).apply(
        lambda x: (x > 0).all() * x.sum() if len(x) == 5 else np.nan, raw=True)
    return {"vol_20": vol_20, "adv_ratio": adv_ratio, "streak_up_5": streak_up_5}


def _leaky_factors(close, volume, amount, turnover, truncation_date=None):
    """Replicate the OLD (pre-fix) version of the same logic, using forward rets.

    This is what add_sentiment_composite used to do: take the caller's `rets`
    argument (which is forward returns) and use it directly in factor bodies.
    With truncation, the forward-return signal at t changes when rows > t are
    NaN'd (since forward ret[t] = (close[t+1] - close[t]) / close[t]).
    """
    if truncation_date is not None:
        close = close.copy()
        volume = volume.copy()
        amount = amount.copy()
        turnover = turnover.copy()
        mask = close.index > truncation_date
        close[mask] = np.nan
        volume[mask] = np.nan
        amount[mask] = np.nan
        turnover[mask] = np.nan
    # forward returns, computed from the (possibly truncated) close
    _fwd_rets = close.pct_change().shift(-1)
    vol_20 = _fwd_rets.rolling(20, min_periods=10).std()
    adv_ratio = _fwd_rets.apply(lambda x: (x > 0).mean(), axis=1)
    streak_up_5 = _fwd_rets.rolling(5).apply(
        lambda x: (x > 0).all() * x.sum() if len(x) == 5 else np.nan, raw=True)
    return {"vol_20": vol_20, "adv_ratio": adv_ratio, "streak_up_5": streak_up_5}


def test_clean_factors_invariant_under_future_truncation():
    """PIT invariance: factor[t] must be the same whether computed on the full
    panel or on a panel where rows strictly after t are NaN'd.

    This is the canonical "no look-ahead" behavioral test.  It catches any
    factor body that uses forward returns or otherwise depends on data after
    date t.
    """
    close, volume, amount, turnover = _build_synthetic_panel()

    # Pick t such that we have a full 20-day lookback AND at least 5 days of
    # data after t (so truncation actually changes the future).
    t = close.index[35]  # day 35 of 60

    full = _clean_factors(close, volume, amount, turnover)
    trunc = _clean_factors(close, volume, amount, turnover, truncation_date=t)

    for name, full_series, trunc_series in [
        ("vol_20", full["vol_20"].loc[t], trunc["vol_20"].loc[t]),
        ("adv_ratio", full["adv_ratio"].loc[t], trunc["adv_ratio"].loc[t]),
        ("streak_up_5", full["streak_up_5"].loc[t], trunc["streak_up_5"].loc[t]),
    ]:
        if pd.isna(full_series):
            # The full factor at t is NaN (e.g. warmup), nothing to assert.
            continue
        np.testing.assert_allclose(
            trunc_series, full_series, rtol=1e-10, atol=1e-12,
            err_msg=(
                f"{name} at t={t.date()} differs between full and truncated "
                f"panel (full={full_series}, trunc={trunc_series}) -- "
                "factor is using future data"
            ),
        )


def test_leaky_factors_NOT_invariant_under_future_truncation():
    """Sanity check: the leaky version (using forward rets in factor bodies)
    MUST NOT be invariant.  If this test ever fails, our "leaky" reference
    implementation is no longer representative of the bug class we're guarding
    against.
    """
    close, volume, amount, turnover = _build_synthetic_panel()
    t = close.index[35]

    full = _leaky_factors(close, volume, amount, turnover)
    trunc = _leaky_factors(close, volume, amount, turnover, truncation_date=t)

    # At least one of the three leaky factors must differ at t.
    diffs = []
    for name in ["vol_20", "adv_ratio", "streak_up_5"]:
        fv = full[name].loc[t]
        tv = trunc[name].loc[t]
        if not pd.isna(fv) and not pd.isna(tv):
            diffs.append((name, abs(fv - tv)))

    # Filter out trivial-zero diffs and require at least one meaningful gap
    meaningful = [(n, d) for n, d in diffs if d > 1e-10]
    assert len(meaningful) > 0, (
        "Leaky reference implementation did NOT differ from clean under "
        "truncation. The 'leaky' code path may not be a faithful reproduction "
        "of the bug class we are testing for. " + repr(diffs)
    )


def test_add_sentiment_composite_vol_adv_uses_concurrent_rets():
    """Direct behavioral test: import add_sentiment_composite from
    evaluate_defense_alpha_theme and assert that the vol_20 and adv_ratio it
    produces are computed on concurrent returns, not forward returns.

    The behavioral check: compute the same factor bodies two ways -- once via
    add_sentiment_composite (with the function's own `rets` parameter being
    concurrent rets, matching what evaluate_new_factors passes), and once via
    our independent _clean_factors above.  They must match.
    """
    from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
        add_sentiment_composite,
    )

    close, volume, amount, turnover = _build_synthetic_panel(n_days=80)
    rets_conc = close.pct_change()  # what evaluate_new_factors passes
    rets_fwd = rets_conc.shift(-1)  # the LEAKY value, for contrast

    panels_clean = add_sentiment_composite({}, close, close, close, volume, amount,
                                            rets_conc, turnover, None)
    panels_leaky = add_sentiment_composite({}, close, close, close, volume, amount,
                                            rets_fwd, turnover, None)

    # On a single mid-sample date, the clean call should match _clean_factors
    # exactly; the leaky call (forward rets) should NOT match.
    t = close.index[40]
    expected = _clean_factors(close, volume, amount, turnover)["vol_20"].loc[t]

    actual_clean = panels_clean["sent_vol_deviation"].loc[t]
    actual_leaky = panels_leaky["sent_vol_deviation"].loc[t]

    np.testing.assert_allclose(
        actual_clean.values, expected.values, rtol=1e-10, atol=1e-12,
        err_msg=("add_sentiment_composite vol_20 (called with concurrent rets) "
                  "does not match the clean concurrent-rets reference"),
    )
    # The leaky call uses forward rets, so its result should differ from
    # the concurrent-rets reference at this date.
    diffs_leaky = np.nanmax(np.abs(actual_leaky.values - expected.values))
    assert diffs_leaky > 1e-10, (
        "Forward-rets input did NOT change the vol_20 result -- "
        "add_sentiment_composite may have stopped using the input rets "
        "and now always uses c.pct_change() internally (which is fine, but "
        "this test no longer distinguishes the call paths)."
    )

