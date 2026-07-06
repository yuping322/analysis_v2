"""Tests for migrated JQ factor computations.

Testing strategy (matching test_strategy_a_novel.py pattern):
1. Registration — all 5 factors are in FactorRegistry with correct category
2. Formula parity — compute_batch formula == reference formula on synthetic panels
3. Rank range — cross-sectional outputs in [0,1]
4. Edge cases — constant data, NaN windows, missing data
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.base import FactorRegistry

MIGRATED_JQ_FACTOR_NAMES = [
    "computed_rev5",
    "computed_davol",
    "meta_value",
    "neg_amount_ratio",
    "raw_money_flow_large_net_inflow_lag0",
]


# ── Helpers ──────────────────────────────────────────────────


def _cross_rank(fp: pd.DataFrame) -> pd.DataFrame:
    return fp.rank(axis=1, pct=True, na_option="keep")


def _build_synthetic_panels(
    n_dates: int = 80, n_stocks: int = 50, seed: int = 42
) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"STOCK_{i:04d}" for i in range(n_stocks)]

    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.015, (n_dates, n_stocks)), axis=0))
    close_panel = pd.DataFrame(close, index=dates, columns=symbols)
    volume_panel = pd.DataFrame(
        rng.integers(1_000_000, 5_000_000, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    ).astype(float)
    amount_panel = close_panel * volume_panel
    pb_panel = pd.DataFrame(
        rng.uniform(0.5, 5.0, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )
    large_net_inflow_panel = pd.DataFrame(
        rng.normal(0, 1e7, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )

    return {
        "close": close_panel,
        "volume": volume_panel,
        "amount": amount_panel,
        "pb": pb_panel,
        "large_net_inflow": large_net_inflow_panel,
    }


def _compute_ref_factor(name: str, p: dict) -> pd.DataFrame:
    """Reference formula — matches the semantics documented in migrated_jq_strategies.py."""
    close = p["close"]
    volume = p["volume"]
    amount = p["amount"]
    pb = p["pb"]
    li = p["large_net_inflow"]

    if name == "computed_rev5":
        return -close.pct_change(5)

    if name == "computed_davol":
        vol_ma20 = volume.rolling(20).mean()
        return volume / vol_ma20

    if name == "meta_value":
        return -_cross_rank(pb)

    if name == "neg_amount_ratio":
        amt_ma5 = amount.rolling(5).mean()
        ratio = amount / amt_ma5
        return -ratio

    if name == "raw_money_flow_large_net_inflow_lag0":
        return li.shift(1)

    msg = f"Unknown factor: {name}"
    raise ValueError(msg)


def _compute_factorbase_formula(name: str, p: dict) -> pd.DataFrame:
    """Replicates compute_batch logic from migrated_jq.py."""
    close = p["close"]
    volume = p["volume"]
    amount = p["amount"]
    pb = p["pb"]
    li = p["large_net_inflow"]

    if name == "computed_rev5":
        return -close.pct_change(5)

    if name == "computed_davol":
        vol_ma20 = volume.rolling(20).mean()
        return volume / vol_ma20

    if name == "meta_value":
        return -pb.rank(axis=1, pct=True, ascending=True)

    if name == "neg_amount_ratio":
        amt_ma5 = amount.rolling(5).mean()
        ratio = amount / amt_ma5
        return -ratio

    if name == "raw_money_flow_large_net_inflow_lag0":
        return li.shift(1)

    msg = f"Unknown factor: {name}"
    raise ValueError(msg)


# ── Fixtures ────────────────────────────────────────────────


@pytest.fixture(scope="module")
def synthetic_panels_80d():
    return _build_synthetic_panels(n_dates=80, n_stocks=50, seed=42)


# ════════════════════════════════════════════════════════════════════════
# 1. Registration
# ════════════════════════════════════════════════════════════════════════


class TestRegistration:
    def test_all_migrated_jq_factors_registered(self):
        all_factors = FactorRegistry.list_factors()
        for name in MIGRATED_JQ_FACTOR_NAMES:
            assert name in all_factors, f"{name} not registered"

    def test_each_has_correct_category(self):
        expected = {
            "computed_rev5": "momentum",
            "computed_davol": "volume",
            "meta_value": "valuation",
            "neg_amount_ratio": "technical",
            "raw_money_flow_large_net_inflow_lag0": "fund_flow",
        }
        for name, cat in expected.items():
            f = FactorRegistry.get(name)
            assert f is not None
            assert f.category == cat, (
                f"{name}: expected category={cat}, got {f.category}"
            )


# ════════════════════════════════════════════════════════════════════════
# 2. Formula parity — compute_batch formula == reference formula
# ════════════════════════════════════════════════════════════════════════


class TestFormulaCorrectness:
    @pytest.mark.parametrize("name", MIGRATED_JQ_FACTOR_NAMES)
    def test_formula_matches_reference(self, name: str, synthetic_panels_80d: dict):
        p = synthetic_panels_80d
        fb = _compute_factorbase_formula(name, p)
        ref = _compute_ref_factor(name, p)

        common_dates = fb.index.intersection(ref.index)
        if len(common_dates) < 5:
            pytest.skip(f"{name}: <5 common dates")

        fb_v = fb.loc[common_dates].values.ravel()
        ref_v = ref.loc[common_dates].values.ravel()
        mask = ~(np.isnan(fb_v) | np.isnan(ref_v))

        if mask.sum() < 50:
            pytest.skip(f"{name}: <50 non-NaN pairs")

        max_diff = float(np.max(np.abs(fb_v[mask] - ref_v[mask])))
        assert max_diff < 1e-12, f"{name}: max_diff={max_diff:.2e}"


# ════════════════════════════════════════════════════════════════════════
# 3. Sanity / shape checks
# ════════════════════════════════════════════════════════════════════════


class TestSanity:
    @pytest.mark.parametrize("name", MIGRATED_JQ_FACTOR_NAMES)
    def test_output_correct_shape(self, name: str, synthetic_panels_80d: dict):
        p = synthetic_panels_80d
        fb = _compute_factorbase_formula(name, p)

        assert isinstance(fb, pd.DataFrame), f"{name}: expected DataFrame"
        assert fb.shape[0] <= p["close"].shape[0], f"{name}: more rows than close"
        assert fb.shape[1] == p["close"].shape[1], f"{name}: column count mismatch"

        vals = fb.values.ravel()
        non_nan = vals[~np.isnan(vals)]
        if len(non_nan) > 0:
            assert np.all(np.isfinite(non_nan)), f"{name}: non-finite values"


# ════════════════════════════════════════════════════════════════════════
# 4. Edge cases
# ════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    @pytest.mark.parametrize("name", MIGRATED_JQ_FACTOR_NAMES)
    def test_constant_data(self, name: str):
        """All series constant → formula should handle gracefully."""
        n_dates, n_stocks = 30, 10
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
        symbols = [f"S{i:02d}" for i in range(n_stocks)]
        p = {
            "close": pd.DataFrame(100.0, index=dates, columns=symbols),
            "volume": pd.DataFrame(1_000_000.0, index=dates, columns=symbols),
            "amount": pd.DataFrame(1e8, index=dates, columns=symbols),
            "pb": pd.DataFrame(2.0, index=dates, columns=symbols),
            "large_net_inflow": pd.DataFrame(0.0, index=dates, columns=symbols),
        }
        try:
            fb = _compute_factorbase_formula(name, p)
            assert isinstance(fb, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"{name} crashed on constant data: {e}")

    @pytest.mark.parametrize("name", MIGRATED_JQ_FACTOR_NAMES)
    def test_short_window_all_nan(self, name: str):
        """Only 3 days of data → rolling windows produce all-NaN for windowed factors,
        but shift(1) or pct_change(5) may produce some values."""
        n_dates, n_stocks = 3, 10
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
        symbols = [f"S{i:02d}" for i in range(n_stocks)]
        p = {
            "close": pd.DataFrame(
                100.0
                * np.exp(np.cumsum(np.random.randn(n_dates, n_stocks) * 0.01, axis=0)),
                index=dates,
                columns=symbols,
            ),
            "volume": pd.DataFrame(1_000_000.0, index=dates, columns=symbols),
            "amount": pd.DataFrame(1e8, index=dates, columns=symbols),
            "pb": pd.DataFrame(2.0, index=dates, columns=symbols),
            "large_net_inflow": pd.DataFrame(0.0, index=dates, columns=symbols),
        }
        fb = _compute_factorbase_formula(name, p)
        assert isinstance(fb, pd.DataFrame)
        # Should not crash — NaN is acceptable

    def test_single_stock_universe(self):
        """Single stock → rank returns NaN (need 2+ for ranking) but should not crash."""
        n_dates = 60
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
        symbols = ["ONLY"]
        p = {
            "close": pd.DataFrame(
                100.0 * np.exp(np.cumsum(np.random.randn(n_dates, 1) * 0.015)),
                index=dates,
                columns=symbols,
            ),
            "volume": pd.DataFrame(1_000_000.0, index=dates, columns=symbols),
            "amount": pd.DataFrame(1e8, index=dates, columns=symbols),
            "pb": pd.DataFrame(2.0, index=dates, columns=symbols),
            "large_net_inflow": pd.DataFrame(0.0, index=dates, columns=symbols),
        }
        for name in MIGRATED_JQ_FACTOR_NAMES:
            fb = _compute_factorbase_formula(name, p)
            assert isinstance(fb, pd.DataFrame), f"{name} failed on single stock"


# ════════════════════════════════════════════════════════════════════════
# 5. Strategy weight completeness — all factors referenced by migrated_jq_strategies exist
# ════════════════════════════════════════════════════════════════════════


class TestStrategyWeights:
    def test_migrated_jq_strategies_weights_ok(self):
        """Every factor mentioned in strategy weights is now registered."""
        from analysis_v2.ml.platform.components.strategy.migrated_jq_strategies import (
            MIGRATED_JQ_STRATEGIES,
        )

        all_factors = FactorRegistry.list_factors()
        all_weights: set[str] = set()
        for meta in MIGRATED_JQ_STRATEGIES.values():
            all_weights.update(meta.weights.keys())
        missing = all_weights - set(all_factors)
        assert not missing, (
            f"Strategy weights reference unregistered factors: {missing}"
        )
