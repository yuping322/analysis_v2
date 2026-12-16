"""Tests for the M5 ``factor-evaluation`` bridge in ``analysis_v2.evaluation``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.api import evaluate_factors
from analysis_v2.evaluation.statistics import (
    evaluate_factor_batch,
    evaluate_factor_panel,
    is_factor_evaluation_available,
    run_canonical_portfolios,
    shadow_compare_with_legacy,
)

pytestmark = pytest.mark.skipif(
    not is_factor_evaluation_available(),
    reason="factor-evaluation package not installed in this environment",
)


def _make_synthetic_panels(
    n_dates: int = 35,
    n_symbols: int = 20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_dates)
    symbols = [f"{i:06d}.SZ" for i in range(1, n_symbols + 1)]

    # Build synthetic close prices with slight signal-linked drift so IC is non-zero
    factor_vals = rng.normal(0.0, 1.0, size=(n_dates, n_symbols))
    noise = rng.normal(0.0, 0.015, size=(n_dates, n_symbols))
    daily_ret = np.zeros((n_dates, n_symbols), dtype=float)
    daily_ret[1:] = 0.002 * factor_vals[:-1] + noise[1:]
    prices = 10.0 * np.cumprod(1.0 + daily_ret, axis=0)

    factor = pd.DataFrame(factor_vals, index=dates, columns=symbols)
    close = pd.DataFrame(prices, index=dates, columns=symbols)
    eligible = pd.DataFrame(True, index=dates, columns=symbols, dtype=bool)
    bench = pd.Series(
        rng.normal(0.0002, 0.008, size=n_dates), index=dates, name="benchmark"
    )
    return factor, close, eligible, bench


def test_evaluate_factor_panel_and_batch_with_close_panel():
    factor, close, eligible, _ = _make_synthetic_panels()
    factor2 = -factor

    res = evaluate_factor_panel(
        factor,
        close_panel=close,
        eligible=eligible,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=10,
        min_dates=10,
        groups=5,
    )
    assert res.parameters.method_version == "1.0"
    assert res.summary.ic_reason is None
    assert res.summary.spread_reason is None
    assert res.summary.n_ic == len(factor) - 1
    assert np.isfinite(res.summary.ic_mean)
    assert np.isfinite(res.summary.nw_t)

    batch = evaluate_factor_batch(
        {"pos": factor, "neg": factor2},
        close_panel=close,
        eligible=eligible,
        entry_shift=0,
        horizon=1,
        min_observations=10,
        min_dates=10,
        groups=5,
    )
    assert list(batch.index) == ["pos", "neg"]
    assert np.isclose(batch.loc["pos", "ic_mean"], -batch.loc["neg", "ic_mean"], atol=1e-12)
    assert (batch["method_version"] == "1.0").all()


def test_run_canonical_portfolios_returns_result_and_summary():
    factor, close, eligible, bench = _make_synthetic_panels(n_dates=40, n_symbols=20)
    decision_dates = factor.index[1:-2:5]

    port_res, summary_df = run_canonical_portfolios(
        factor,
        close_panel=close,
        eligible=eligible,
        decision_dates=decision_dates,
        entry_shift=1,
        groups=4,
        min_members=3,
        direction="high",
        benchmark_returns=bench,
        buy_cost_bps=5.0,
        sell_cost_bps=10.0,
        min_periods=10,
    )
    assert not port_res.groups.empty
    assert list(summary_df.index) == [1, 2, 3, 4]
    assert (summary_df["path_reason"] == "OK").all()
    assert np.isfinite(summary_df["total_return"]).all()
    assert "selected_active" in port_res.relative.columns


def test_shadow_compare_with_legacy_zero_unknown_and_explains_ties_and_missing():
    factor, close, eligible, _ = _make_synthetic_panels(n_dates=20, n_symbols=20, seed=7)
    from quant_core.evaluation import forward_returns

    fwd = forward_returns(close, 1, entry_shift=0)

    # 1. Clean continuous data: every valid day should MATCH
    diff_clean = shadow_compare_with_legacy(
        factor,
        fwd,
        eligible=eligible,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=10,
        min_dates=5,
        groups=5,
        nw_lags=0,
    )
    assert (diff_clean["reason"] == "MATCH").all()

    # 2. Inject ties on day 2 and missing label on day 3: both must be attributed, 0 UNKNOWN
    factor_tied = factor.copy()
    factor_tied.iloc[2, :10] = 0.0
    fwd_missing = fwd.copy()
    top_sym = factor.iloc[3].idxmax()
    fwd_missing.loc[factor.index[3], top_sym] = np.nan

    diff_edge = shadow_compare_with_legacy(
        factor_tied,
        fwd_missing,
        eligible=eligible,
        entry_shift=0,
        horizon=1,
        method="rank",
        min_observations=10,
        min_dates=5,
        groups=5,
        nw_lags=0,
    )
    assert (diff_edge["reason"] != "UNKNOWN").all()
    assert diff_edge.iloc[3]["reason"] == "MISSING_LABEL"
    assert diff_edge.iloc[2]["reason"] in {"MATCH", "TIE_RULE"}


def test_evaluate_factors_api_opt_in_does_not_alter_legacy_default():
    factor, close, _, _ = _make_synthetic_panels(n_dates=30, n_symbols=20, seed=99)
    panels = {"f1": factor, "f2": -factor}

    legacy = evaluate_factors(panels, close_panel=close, min_dates=10)
    assert "factor_evaluation" not in legacy

    opt_in = evaluate_factors(
        panels,
        close_panel=close,
        min_dates=10,
        use_factor_evaluation=True,
        entry_shift=0,
        horizon=1,
        groups=5,
        min_observations=10,
    )
    assert "factor_evaluation" in opt_in
    fe_df = opt_in["factor_evaluation"]
    assert list(fe_df.index) == ["f1", "f2"]
    assert fe_df["ic_reason"].isna().all()
    assert np.isclose(fe_df.loc["f1", "ic_mean"], -fe_df.loc["f2", "ic_mean"], atol=1e-12)
