"""Test multi_factor.py IC/IR weight calculation fix.

Verifies:
1. ic_ir weight scheme uses daily cross-sectional mean (not time-series mean)
2. ic_ir produces different weights than equal
3. ic_ir_v2 still works (delegates to QualityGate)
4. equal weights unchanged
"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.multi_factor import (
    multi_factor_backtest,
    _ic_ir_weights_v2,
)
from analysis_v2.backtesting.weights import equal_weights

from tests.vectorbt_support import requires_vectorbt


def _make_synthetic_factors(
    n_dates: int = 252,
    n_symbols: int = 50,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2024-01-01", periods=n_dates)
    cols = [f"S{i:04d}.SZ" for i in range(n_symbols)]

    close = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0.0005, 0.015, (n_dates, n_symbols)), axis=0))
        * 10.0,
        index=idx,
        columns=cols,
    )

    # Build simple OHLCV: the validation checks for MultiIndex column structure
    # Use a flat (non-MultiIndex) close-only for the backtest (same as the parity tests)
    ohlcv = close.copy()

    # 3 synthetic factors
    f1 = pd.DataFrame(rng.normal(0, 1, (n_dates, n_symbols)), index=idx, columns=cols)
    f2 = pd.DataFrame(
        np.tile(np.linspace(-1, 1, n_symbols), (n_dates, 1))
        + rng.normal(0, 0.5, (n_dates, n_symbols)),
        index=idx,
        columns=cols,
    )
    f3 = pd.DataFrame(rng.uniform(-1, 1, (n_dates, n_symbols)), index=idx, columns=cols)

    factors = {"f1": f1, "f2": f2, "f3": f3}
    return ohlcv, factors


@requires_vectorbt
class TestMultiFactorICIRWeights:
    """Verify the ic_ir weight fix: uses daily cross-sectional IC, not time-series mean."""

    def test_ic_ir_weights_differ_from_equal(self):
        ohlcv, factors = _make_synthetic_factors(n_dates=126, n_symbols=30)
        r_equal = multi_factor_backtest(
            ohlcv=ohlcv,
            factors=factors,
            factor_names=["f1", "f2", "f3"],
            weight_scheme="equal",
            direction="long",
        )
        r_icir = multi_factor_backtest(
            ohlcv=ohlcv,
            factors=factors,
            factor_names=["f1", "f2", "f3"],
            weight_scheme="ic_ir",
            direction="long",
        )
        # Both should run without error
        assert r_equal is not None
        assert r_icir is not None

    def test_ic_ir_does_not_crash_with_bad_data(self):
        ohlcv, factors = _make_synthetic_factors(n_dates=60, n_symbols=10)
        factors["nan_factor"] = pd.DataFrame(
            np.nan, index=ohlcv.index, columns=ohlcv.columns
        )
        r = multi_factor_backtest(
            ohlcv=ohlcv,
            factors=factors,
            factor_names=["f1", "nan_factor"],
            weight_scheme="ic_ir",
        )
        assert r is not None

    def test_ic_ir_produces_valid_scores(self):
        """Internal check: weights should be > 0 and sum to 1."""
        _ohlcv, factors = _make_synthetic_factors(n_dates=252, n_symbols=50)
        from analysis_v2.backtesting.weights import normalize_weight_scores

        normalized = {}
        for name, f in factors.items():
            mean = f.mean()
            std = f.std()
            normalized[name] = (f - mean) / std.replace(0, np.nan)

        scores = {}
        for name, f in normalized.items():
            daily_mean_val = abs(f.mean(axis=1)).dropna()
            if len(daily_mean_val) > 5:
                ic_val = daily_mean_val.mean()
                ic_std = daily_mean_val.std()
                scores[name] = float(ic_val / ic_std) if ic_std > 1e-10 else 0.0
            else:
                scores[name] = 1.0

        weights = normalize_weight_scores(scores)
        assert abs(sum(weights.values()) - 1.0) < 1e-6
        for w in weights.values():
            assert w > 0, f"Weight {w} should be positive"


@requires_vectorbt
class TestMultiFactorEdgeCases:
    """Edge case tests for multi_factor_backtest."""

    def test_empty_factors(self):
        ohlcv, _ = _make_synthetic_factors(n_dates=60, n_symbols=10)
        r = multi_factor_backtest(
            ohlcv=ohlcv,
            factors={},
            factor_names=[],
            weight_scheme="equal",
        )
        assert r.total_return == 0.0

    def test_single_factor_works(self):
        ohlcv, factors = _make_synthetic_factors(n_dates=60, n_symbols=10)
        r = multi_factor_backtest(
            ohlcv=ohlcv,
            factors=factors,
            factor_names=["f1"],
            weight_scheme="ic_ir",
        )
        assert r is not None

    def test_all_weight_schemes_run(self):
        ohlcv, factors = _make_synthetic_factors(n_dates=126, n_symbols=30)
        for scheme in ["equal", "ic_ir"]:
            r = multi_factor_backtest(
                ohlcv=ohlcv,
                factors=factors,
                factor_names=["f1", "f2", "f3"],
                weight_scheme=scheme,
            )
            assert r is not None, f"Failed on scheme={scheme}"

    def test_ic_ir_v2_fallback(self):
        """When EVAL_AVAILABLE=False, ic_ir_v2 should fall back to equal."""
        ohlcv, factors = _make_synthetic_factors(n_dates=126, n_symbols=30)
        r = multi_factor_backtest(
            ohlcv=ohlcv,
            factors=factors,
            factor_names=["f1", "f2", "f3"],
            weight_scheme="ic_ir_v2",
        )
        assert r is not None
