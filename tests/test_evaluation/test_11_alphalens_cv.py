"""Cross-validate evaluation module against alphalens-reloaded.

Compares IC, quantile returns, and turnover between the two libraries
using synthetic data with known predictive power.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("alphalens", reason="alphalens-reloaded not installed")
import alphalens as al  # noqa: E402

from analysis_v2.evaluation import QualityGate, panel_to_multiindex, quantize_factor
from analysis_v2.evaluation.quality_gate import quantile_turnover as eval_quantile_turnover


@pytest.fixture(scope="module")
def synth():
    np.random.seed(42)
    n_dates, n_stocks = 252, 100
    dates = pd.date_range("2023-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]

    log_rets = np.random.randn(n_dates, n_stocks) * 0.02
    log_prices = np.cumsum(log_rets, axis=0)
    price = 100 * np.exp(log_prices)
    price = pd.DataFrame(price, index=dates, columns=symbols)

    fwd_ret = price.pct_change().shift(-1)
    np.random.seed(42)
    factor_arr = 2.0 * fwd_ret.values + np.random.randn(n_dates, n_stocks) * 0.01
    factor = pd.DataFrame(factor_arr, index=dates, columns=symbols)
    return {"price": price, "factor": factor, "fwd_ret": fwd_ret}


@pytest.fixture(scope="module")
def eval_result(synth):
    factor, price = synth["factor"], synth["price"]
    ret = price.pct_change().shift(-1).iloc[:-1].dropna(how="all")
    qg = QualityGate(config={"min_periods": 10})
    return qg.validate_factor(factor, {1: ret}, factor_name="test")


@pytest.fixture(scope="module")
def al_result(synth):
    factor, price = synth["factor"], synth["price"]
    factor_series = panel_to_multiindex(factor, "test")
    clean = al.utils.get_clean_factor_and_forward_returns(
        factor_series, prices=price, quantiles=5, periods=(1,), max_loss=1
    )
    ic = al.performance.factor_information_coefficient(clean)
    mean_ret, _ = al.performance.mean_return_by_quantile(clean, by_group=False)
    factor_ret = al.performance.factor_returns(clean)
    return {"ic": ic, "mean_ret": mean_ret, "factor_ret": factor_ret, "clean": clean}


def test_ic_mean_matches_alphalens(eval_result, al_result):
    al_ic_mean = al_result["ic"].mean().iloc[0]
    ev_ic_mean = eval_result.ic_analysis.ic_mean
    assert abs(ev_ic_mean - al_ic_mean) < 0.02, (
        f"IC mean diff too large: ev={ev_ic_mean:.4f}, al={al_ic_mean:.4f}"
    )


def test_ic_sign_matches(eval_result, al_result):
    al_ic_mean = al_result["ic"].mean().iloc[0]
    ev_ic_mean = eval_result.ic_analysis.ic_mean
    assert ev_ic_mean * al_ic_mean > 0, (
        f"IC sign mismatch: ev={ev_ic_mean:.4f}, al={al_ic_mean:.4f}"
    )


def test_ic_timeseries_correlation(eval_result, al_result):
    al_ic = al_result["ic"].iloc[:, 0].dropna()
    ev_ic = eval_result.ic_analysis.rolling_ic
    common = ev_ic.index.intersection(al_ic.index)
    if len(common) < 10:
        pytest.skip("Too few common dates for correlation")
    corr = ev_ic.loc[common].corr(al_ic.loc[common])
    assert corr > 0.8, f"IC timeseries correlation too low: {corr:.3f}"


def test_quantile_returns_monotonic(eval_result, al_result):
    al_col = al_result["mean_ret"].columns[0]
    al_vals = [al_result["mean_ret"].loc[q, al_col] for q in range(1, 6)]
    ev_vals = [eval_result.group_analysis.q_returns[f"Q{q}"] for q in range(1, 6)]

    al_mono = np.corrcoef(al_vals, range(1, 6))[0, 1]
    ev_mono = np.corrcoef(ev_vals, range(1, 6))[0, 1]

    assert abs(al_mono) > 0.5, f"Alphalens not monotonic: {al_mono:.3f}"
    assert abs(ev_mono) > 0.5, f"Evaluation not monotonic: {ev_mono:.3f}"
    assert al_mono * ev_mono > 0, (
        f"Monotonicity direction mismatch: al={al_mono:.3f}, ev={ev_mono:.3f}"
    )


def test_long_short_sign(eval_result, al_result):
    al_col = al_result["factor_ret"].columns[0]
    al_ls_mean = al_result["factor_ret"][al_col].mean()
    ev_spread = eval_result.group_analysis.spread_return
    assert ev_spread * al_ls_mean > 0, (
        f"Long-short sign mismatch: ev={ev_spread:.6f}, al={al_ls_mean:.6f}"
    )


def test_turnover_range(synth):
    factor = synth["factor"]
    qf = quantize_factor(factor, quantiles=5)
    for q in range(1, 6):
        to = eval_quantile_turnover(qf, quantile=q)
        mean_to = to.mean()
        assert 0 <= mean_to <= 1, (
            f"Q{q} turnover out of range: {mean_to:.4f}"
        )
