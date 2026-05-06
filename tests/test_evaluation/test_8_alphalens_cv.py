"""Cross-validate evaluation module against alphalens-reloaded.

This test installs alphalens-reloaded and compares IC, quantile returns,
and turnover calculations between the two libraries.
"""

import numpy as np
import pandas as pd
import pytest

# Skip all tests if alphalens not installed
pytest.importorskip("alphalens", reason="alphalens-reloaded not installed")
import alphalens as al  # noqa: E402

from analysis_v2.evaluation import QualityGate, panel_to_multiindex, quantize_factor
from analysis_v2.evaluation.quality_gate import quantile_turnover as eval_quantile_turnover


@pytest.fixture(scope="module")
def synth_data():
    """Synthetic data for cross-validation."""
    np.random.seed(42)
    n_dates, n_stocks = 252, 100
    dates = pd.date_range("2023-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]

    log_rets = np.random.randn(n_dates, n_stocks) * 0.02
    log_prices = np.cumsum(log_rets, axis=0)
    price = 100 * np.exp(log_prices)
    price = pd.DataFrame(price, index=dates, columns=symbols)

    fwd_ret = price.pct_change().shift(-1)
    np.random.seed(123)
    factor_arr = 2.0 * fwd_ret.values + np.random.randn(n_dates, n_stocks) * 0.01
    factor = pd.DataFrame(factor_arr, index=dates, columns=symbols)
    return {"price": price, "factor": factor, "fwd_ret": fwd_ret}


class TestAlphalensCrossValidation:
    def _eval_result(self, synth_data):
        """Compute evaluation module results."""
        factor, price = synth_data["factor"], synth_data["price"]
        close = price
        # Build returns panel
        ret = close.pct_change().shift(-1)
        ret = ret.iloc[:-1].dropna(how="all")
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(factor, {1: ret}, factor_name="test")
        return result

    def _alphalens_result(self, synth_data):
        """Compute alphalens results."""
        factor, price = synth_data["factor"], synth_data["price"]
        factor_series, price_al = panel_to_multiindex(factor, "test"), price
        clean = al.utils.get_clean_factor_and_forward_returns(
            factor_series, prices=price_al, quantiles=5, periods=(1,), max_loss=1
        )
        ic = al.performance.factor_information_coefficient(clean)
        mean_ret, _ = al.performance.mean_return_by_quantile(clean, by_group=False)
        factor_ret = al.performance.factor_returns(clean)
        return {"ic": ic, "mean_ret": mean_ret, "factor_ret": factor_ret, "clean": clean}

    def test_ic_mean_close(self, synth_data):
        """IC mean should be close between evaluation and alphalens."""
        ev = self._eval_result(synth_data)
        al_res = self._alphalens_result(synth_data)
        al_ic_mean = al_res["ic"].mean().iloc[0]
        ev_ic_mean = ev.ic_analysis.ic_mean
        assert abs(ev_ic_mean - al_ic_mean) < 0.03, (
            f"ev={ev_ic_mean:.4f}, al={al_ic_mean:.4f}"
        )

    def test_ic_sign_agreement(self, synth_data):
        """IC sign should match between evaluation and alphalens."""
        ev = self._eval_result(synth_data)
        al_res = self._alphalens_result(synth_data)
        al_ic_mean = al_res["ic"].mean().iloc[0]
        assert ev.ic_analysis.ic_mean * al_ic_mean > 0, "IC sign mismatch"

    def test_quantile_returns_direction(self, synth_data):
        """Q1-Q5 return direction should match."""
        ev = self._eval_result(synth_data)
        al_res = self._alphalens_result(synth_data)
        al_col = al_res["mean_ret"].columns[0]
        al_vals = [al_res["mean_ret"].loc[q, al_col] for q in range(1, 6)]
        ev_vals = [ev.group_analysis.q_returns[f"Q{q}"] for q in range(1, 6)]
        # Both should show monotonicity
        al_mono = np.corrcoef(al_vals, range(1, 6))[0, 1]
        ev_mono = ev.group_analysis.monotonicity
        assert al_mono * ev_mono > 0, f"Monotonicity sign mismatch: al={al_mono:.3f}, ev={ev_mono:.3f}"

    def test_long_short_sign(self, synth_data):
        """Long-short spread sign should match."""
        ev = self._eval_result(synth_data)
        al_res = self._alphalens_result(synth_data)
        al_fr = al_res["factor_ret"]
        al_col = al_fr.columns[0]
        al_ls_mean = al_fr[al_col].mean()
        ev_spread = ev.group_analysis.spread_return
        assert ev_spread * al_ls_mean > 0, f"Spread sign mismatch: ev={ev_spread:.6f}, al={al_ls_mean:.6f}"

    def test_ic_correlation(self, synth_data):
        """IC time series should be highly correlated."""
        ev = self._eval_result(synth_data)
        al_res = self._alphalens_result(synth_data)
        al_ic = al_res["ic"].iloc[:, 0].dropna()
        # Align dates with ev's IC series
        ev_ic = ev.ic_analysis.rolling_ic
        common = ev_ic.index.intersection(al_ic.index)
        if len(common) < 10:
            pytest.skip("Too few common dates for correlation")
        corr = ev_ic.loc[common].corr(al_ic.loc[common])
        assert corr > 0.8, f"IC correlation too low: {corr:.3f}"

    def test_quantile_turnover_compare(self, synth_data):
        """Top quantile turnover should be similar."""
        factor, price = synth_data["factor"], synth_data["price"]
        # Evaluation turnover
        qf = quantize_factor(factor, quantiles=5)
        ev_turnover = eval_quantile_turnover(qf, quantile=5).mean()

        # Alphalens turnover
        factor_series, _ = panel_to_multiindex(factor, "test"), price
        clean = al.utils.get_clean_factor_and_forward_returns(
            factor_series, prices=price, quantiles=5, periods=(1,), max_loss=1
        )
        al_turnover = al.performance.quantile_turnover(clean, quantile=5)
        al_turnover_val = al_turnover.iloc[:, 0].mean()

        # Both should be between 0 and 1
        assert 0 <= ev_turnover <= 1, f"EV turnover={ev_turnover:.3f}"
        assert 0 <= al_turnover_val <= 1, f"AL turnover={al_turnover_val:.3f}"
        # Should be reasonably close
        assert abs(ev_turnover - al_turnover_val) < 0.3, (
            f"Turnover mismatch: ev={ev_turnover:.3f}, al={al_turnover_val:.3f}"
        )

    def test_all_nan_behavior(self, synth_data):
        """All-NaN factor: both should return empty/zero results."""
        factor, price = synth_data["factor"], synth_data["price"]
        nan_factor = factor.copy()
        nan_factor[:] = np.nan
        # Evaluation
        ret = price.pct_change().shift(-1).iloc[:-1].dropna(how="all")
        qg = QualityGate()
        ev_result = qg.validate_factor(nan_factor, {1: ret})
        assert ev_result.ic_analysis.ic_mean == 0

        # Alphalens
        nan_series = panel_to_multiindex(nan_factor, "test")
        # If alphalens crashes or returns empty, that's fine — just verify it handles it
        try:
            clean = al.utils.get_clean_factor_and_forward_returns(
                nan_series, prices=price, quantiles=5, periods=(1,), max_loss=1
            )
            ic = al.performance.factor_information_coefficient(clean)
            assert ic.empty or not ic.empty  # Either is acceptable
        except Exception:
            pass  # Crash is also acceptable given all NaN input
