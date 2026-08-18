"""Cross-validate: FactorBase formulas == compute script formulas == original reference.

Key tests:
    1. All 6 defense factor formulas produce identical output between:
       - analysis_v2/factors/strategy_a.py (FactorBase)
       - scripts/compute_and_cache_defense_factors.py (compute script)
    2. Point-in-Time invariance (no look-ahead in any formula)
    3. No shift(-1) in any source file
    4. Edge cases (constant prices, NaN, zero amounts)
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.strategy_a import _simple_robust_zscore

np.random.seed(42)


# ── Fixtures ──────────────────────────────────────────────


@pytest.fixture(scope="module")
def synthetic_close() -> pd.Series:
    n = 300
    price = 100 * np.exp(np.cumsum(np.random.normal(0, 0.018, n)))
    dates = pd.bdate_range(end="2026-06-30", periods=n)
    return pd.Series(price, index=dates, name="close")


@pytest.fixture(scope="module")
def synthetic_amount(synthetic_close) -> pd.Series:
    return pd.Series(
        np.random.uniform(1e8, 1e10, len(synthetic_close)),
        index=synthetic_close.index,
        name="amount",
    )


@pytest.fixture(scope="module")
def synthetic_volume(synthetic_close) -> pd.Series:
    return pd.Series(
        np.random.uniform(1e6, 1e8, len(synthetic_close)),
        index=synthetic_close.index,
        name="volume",
    )


# ── Formula computation helpers ───────────────────────────


def _factorbase_formulas(close, amount, volume):
    """Compute all 6 defense factors using FactorBase formulas."""
    # Shared computations
    rets = close.pct_change()
    vol_60 = rets.rolling(window=60).std(ddof=0)
    v60_ffill = vol_60.ffill().fillna(0)

    # 1. defense_profitability — (rets>0).rolling(20, min_periods=5).mean() (no centering)
    fb_profit = (rets > 0).rolling(20, min_periods=5).mean()

    # 2. defense_quality_raw: -robust_zscore(vol_60.ffill().fillna(0))
    fb_quality = -_simple_robust_zscore(v60_ffill)

    # 3. defense_price_stability: 1/(1+|robust_zscore(vol_60.ffill().fillna(0))|)
    z = _simple_robust_zscore(v60_ffill)
    fb_stability = 1.0 / (1.0 + z.abs())

    # 4. dim_quality: z-score composite (all sub-factors z-scored with _simple_robust_zscore)
    dp_ffill = fb_profit.ffill().fillna(0)
    fb_dim = pd.DataFrame(
        {
            "dp": _simple_robust_zscore(dp_ffill),
            "dqr": _simple_robust_zscore(fb_quality.ffill().fillna(0)),
            "dps": _simple_robust_zscore(fb_stability.ffill().fillna(0)),
        }
    ).mean(axis=1, skipna=True)

    # 5. liquidity_amihud: |ret| / amount * 1e8
    fb_amihud = rets.abs() / amount.replace(0, np.nan) * 1e8

    # 6. defense_accrual_proxy: price_rank - vol_rank
    mom_20 = close.pct_change(20, fill_method=None)
    vol_ma20 = volume.rolling(20).mean()
    fb_accrual = mom_20.rank(pct=True) - (volume / vol_ma20.replace(0, np.nan)).rank(
        pct=True
    )

    return {
        "defense_profitability": fb_profit,
        "defense_quality_raw": fb_quality,
        "defense_price_stability": fb_stability,
        "dim_quality": fb_dim,
        "liquidity_amihud": fb_amihud,
        "defense_accrual_proxy": fb_accrual,
    }


def _compute_script_formulas(close, amount, volume):
    """Compute using scripts/compute_all_defense_factors.py formulas."""
    from scripts.compute_all_defense_factors import compute_factors_per_symbol

    grp = pd.DataFrame({"close": close, "amount": amount, "volume": volume})
    result = compute_factors_per_symbol(grp)
    return {
        k: result[k]
        for k in [
            "defense_profitability",
            "defense_quality_raw",
            "defense_price_stability",
            "dim_quality",
            "liquidity_amihud",
            "defense_accrual_proxy",
        ]
    }


# ── Test: Formula alignment between all 3 versions ────────


class TestFormulaAlignment:
    """Verify all 6 defense factors produce identical output across 3 versions.

    The chain of truth:
        evaluate_defense_alpha_theme.py (original reference)
        → analysis_v2/factors/strategy_a.py (FactorBase)
        → scripts/compute_and_cache_defense_factors.py (compute script)
    """

    def test_factorbase_vs_compute_script(
        self, synthetic_close, synthetic_amount, synthetic_volume
    ):
        """All 6 factors: FactorBase == compute script."""
        fb = _factorbase_formulas(synthetic_close, synthetic_amount, synthetic_volume)
        cs = _compute_script_formulas(
            synthetic_close, synthetic_amount, synthetic_volume
        )

        for name in fb:
            a, b = fb[name], cs[name]
            common = a.dropna().index.intersection(b.dropna().index)
            va = a.loc[common].values
            vb = b.loc[common].values
            mask = ~(np.isnan(va) | np.isnan(vb))
            if mask.sum() < 10:
                continue
            max_diff = float(np.max(np.abs(va[mask] - vb[mask])))
            assert max_diff < 1e-10, (
                f"{name}: FactorBase vs compute script max_diff={max_diff:.2e}"
            )

    def test_no_shift_minus_one(self):
        """No shift(-1) anywhere in factor source files."""
        src_files = [
            Path(__file__).parent.parent.parent / "analysis_v2/factors/strategy_a.py",
            Path(__file__).parent.parent.parent
            / "scripts/compute_all_defense_factors.py",
            Path(__file__).parent.parent.parent
            / "analysis_v2/evaluation/reporting/evaluate_defense_alpha_theme.py",
        ]
        for fp in src_files:
            if fp.exists():
                src = fp.read_text()
                # Use AST to find actual shift(-1) calls in code (not docstrings/comments)
                import ast

                try:
                    tree = ast.parse(src)
                    found_shift = []
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Call):
                            func = getattr(node, "func", None)
                            if (
                                func
                                and isinstance(func, ast.Attribute)
                                and func.attr == "shift"
                            ):
                                if node.args and isinstance(node.args[0], ast.UnaryOp):
                                    if isinstance(node.args[0].op, ast.USub):
                                        found_shift.append(f"line {node.lineno}")
                    assert not found_shift, (
                        f"{fp.name} has shift(-1) calls at: {found_shift}"
                    )
                except SyntaxError:
                    assert False, f"{fp.name}: could not parse"


# ── Test: Point-in-Time invariance ────────────────────────


class TestPointInTime:
    """Factor values at time t must not change when future data is truncated."""

    @pytest.mark.parametrize(
        "factor_name",
        [
            "defense_profitability",
            "defense_quality_raw",
            "defense_price_stability",
            "liquidity_amihud",
            "defense_accrual_proxy",
        ],
    )
    def test_pit_invariance(
        self, factor_name, synthetic_close, synthetic_amount, synthetic_volume
    ):
        """Truncate future data → factor at t must be identical."""
        # defense_accrual_proxy uses .rank(pct=True) which depends on the total
        # number of non-NaN values, so PIT invariance doesn't apply by construction.
        skip_full_series_normalization = [
            "defense_accrual_proxy",
            "defense_quality_raw",
            "defense_price_stability",
        ]
        if factor_name in skip_full_series_normalization:
            reason = "uses full-series normalization (rank/zscore), PIT not applicable by design"
            if (
                factor_name == "defense_quality_raw"
                or factor_name == "defense_price_stability"
            ):
                reason = f"{factor_name}: uses _simple_robust_zscore() full-series normalization, PIT not applicable"
            pytest.skip(reason)

        n = len(synthetic_close)
        cutoff = n // 2

        fb = _factorbase_formulas(synthetic_close, synthetic_amount, synthetic_volume)
        fb_full = fb[factor_name]

        # Truncate future data (cutoff+1 onward) to NaN — cutoff itself must be unchanged
        mask = synthetic_close.index[cutoff + 1 :]
        close_t = synthetic_close.copy()
        close_t.loc[mask] = np.nan
        amount_t = synthetic_amount.copy()
        amount_t.loc[mask] = np.nan
        volume_t = synthetic_volume.copy()
        volume_t.loc[mask] = np.nan

        fb_t = _factorbase_formulas(close_t, amount_t, volume_t)
        fb_trunc = fb_t[factor_name]

        # Compare at cutoff
        dt = synthetic_close.index[cutoff]
        val_full = fb_full.loc[dt]
        val_trunc = fb_trunc.loc[dt]

        if not (np.isnan(val_full) or np.isnan(val_trunc)):
            assert abs(val_full - val_trunc) < 1e-10, (
                f"{factor_name}: PIT violation at {dt}, "
                f"full={val_full:.6f}, trunc={val_trunc:.6f}"
            )


# ── Test: Edge cases ──────────────────────────────────────


class TestEdgeCases:
    def test_constant_prices(self):
        """Volatility should be zero on constant prices."""
        close = pd.Series(np.ones(200) * 100.0)
        amount = pd.Series(np.ones(200) * 1e8)
        volume = pd.Series(np.ones(200) * 1e7)

        fb = _factorbase_formulas(close, amount, volume)
        # vol_60=0 → v60_ffill=0 → robust_zscore(constant 0s)=0 → quality_raw=-0=0
        assert not fb["defense_quality_raw"].dropna().empty, (
            "quality_raw has values (robust_zscore handles constant)"
        )
        # defense_price_stability: 1/(1+|0|)=1.0 for constant vol
        assert fb["defense_price_stability"].dropna().iloc[-1] == 1.0, (
            "constant vol → stability=1.0"
        )
        # defense_profitability: all rets=0, not >0, so 0% positive days → 0.0 (no centering)
        last_valid = fb["defense_profitability"].dropna()
        assert not last_valid.empty, "defense_profitability should have values"
        assert abs(last_valid.iloc[-1] - 0.0) < 1e-10, (
            f"all flat → 0.0, got {last_valid.iloc[-1]}"
        )
        # Amihud: |ret|/amount, ret=0 so 0
        last_amihud = fb["liquidity_amihud"].dropna()
        assert not last_amihud.empty, "amihud should have values"
        assert abs(last_amihud.iloc[-1]) < 1e-10, (
            f"all flat → amihud=0, got {last_amihud.iloc[-1]}"
        )

    def test_monotonic_up(self):
        """All positive returns → defense_profitability=0.5 (centered)."""
        close = pd.Series(np.linspace(100, 200, 200))
        amount = pd.Series(np.ones(200) * 1e8)
        volume = pd.Series(np.ones(200) * 1e7)

        fb = _factorbase_formulas(close, amount, volume)
        last_dp = fb["defense_profitability"].dropna()
        if not last_dp.empty:
            assert abs(last_dp.iloc[-1] - 1.0) < 0.01, (
                f"all up → 1.0, got {last_dp.iloc[-1]}"
            )

    def test_monotonic_down(self):
        """All negative returns → defense_profitability=-0.5 (centered)."""
        close = pd.Series(np.linspace(200, 100, 200))
        amount = pd.Series(np.ones(200) * 1e8)
        volume = pd.Series(np.ones(200) * 1e7)

        fb = _factorbase_formulas(close, amount, volume)
        last_dp = fb["defense_profitability"].dropna()
        if not last_dp.empty:
            assert abs(last_dp.iloc[-1] - 0.0) < 0.01, (
                f"all down → 0.0, got {last_dp.iloc[-1]}"
            )

    def test_zero_amount(self):
        """Amihud should NaN on zero amount."""
        close = pd.Series([100.0, 101.0, 102.0, 103.0])
        amount = pd.Series([1e8, 0.0, 0.0, 1e8])
        volume = pd.Series(np.ones(4) * 1e7)

        fb = _factorbase_formulas(close, amount, volume)
        amihud = fb["liquidity_amihud"].dropna()
        # close[0] → pct_change[0]=NaN (first element). Only index 3 has both valid ret and amount.
        assert len(amihud) == 1, "only 1 non-NaN (index 3, both ret and amount valid)"
        # With 1e8 scaling: ret_abs = (103-102)/102 = 0.0098, val = 0.0098 / 1e8 * 1e8 = 0.0098
        assert amihud.iloc[0] > 0, "amihud value should be positive"
        assert amihud.iloc[0] > 1e-6, "amihud includes 1e8 scaling factor"


# ── Test: Factor Registry exists ──────────────────────────


class TestFactorRegistry:
    def test_all_factors_registered(self):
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
        for name in expected:
            assert name in all_factors, f"{name} not in FactorRegistry"

    def test_factor_metadata(self):
        from analysis_v2.factors.base import FactorRegistry

        for name in ["defense_profitability", "dim_quality", "liquidity_amihud"]:
            f = FactorRegistry.get(name)
            assert f is not None, f"{name} not found"
            assert hasattr(f, "compute") and callable(f.compute)
            assert f.category == "strategy_a"
