"""Tests for migrated evaluation modules (Phase 2).

These modules were migrated from:
- analysis_v2.ml.v3.evaluation → platform/evaluators/
- analysis_v2.ml.v2.evaluation → platform/evaluators/
- analysis_v2.ml.v2.family → platform/evaluators/
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.evaluators.bootstrap import block_bootstrap_ic_test
from analysis_v2.ml.platform.evaluators.capacity import estimate_capacity_decay
from analysis_v2.ml.platform.evaluators.freshness import FreshnessDecayModule
from analysis_v2.ml.platform.evaluators.metrics_daily import (
    compute_all_metrics,
    compute_annualized_return,
    compute_annualized_vol,
    compute_calmar,
    compute_ic_series,
    compute_max_consecutive_loss,
    compute_max_drawdown,
    compute_sharpe,
    compute_sortino,
    compute_win_rate,
)
from analysis_v2.ml.platform.evaluators.redundancy import (
    FactorAdmissionManager,
    compute_effective_dimension,
    compute_family_effective_dimensions,
    detect_redundant_pairs,
)
from analysis_v2.ml.platform.evaluators.v2_metrics import (
    compute_decile_spread,
    compute_icir,
    compute_rank_ic,
)


# =========================================================================
# metrics_daily — daily return-based metrics
# =========================================================================


class TestComputeAnnualizedReturn:
    def test_positive_returns(self) -> None:
        ret = pd.Series([0.001] * 252)
        r = compute_annualized_return(ret)
        assert r > 0.0

    def test_empty(self) -> None:
        assert compute_annualized_return(pd.Series([], dtype=float)) == 0.0

    def test_zero(self) -> None:
        ret = pd.Series([0.0] * 100)
        assert compute_annualized_return(ret) == 0.0


class TestComputeSharpe:
    def test_positive(self) -> None:
        ret = pd.Series([0.001] * 252)
        assert compute_sharpe(ret) > 0.0

    def test_zero_vol(self) -> None:
        assert compute_sharpe(pd.Series([0.0] * 10)) == 0.0

    def test_negative(self) -> None:
        ret = pd.Series([-0.001] * 252)
        assert compute_sharpe(ret) < 0.0


class TestComputeMaxDrawdown:
    def test_no_drawdown(self) -> None:
        ret = pd.Series([0.001] * 100)
        mdd = compute_max_drawdown(ret)
        assert mdd >= -1e-10  # near zero

    def test_known_drawdown(self) -> None:
        ret = pd.Series([0.01, -0.02, 0.005])  # cum: 1.01, 0.9898, 0.994749... — drawdown from 1.01
        mdd = compute_max_drawdown(ret)
        assert mdd < 0.0

    def test_empty(self) -> None:
        assert compute_max_drawdown(pd.Series([], dtype=float)) == 0.0


class TestComputeSortino:
    def test_positive(self) -> None:
        ret = pd.Series([0.001] * 252)
        assert compute_sortino(ret) >= 0.0

    def test_no_downside_returns_zero(self) -> None:
        ret = pd.Series([0.001] * 100)
        assert compute_sortino(ret) >= 0.0


class TestComputeCalmar:
    def test_positive(self) -> None:
        ret = pd.Series([0.001] * 252)
        assert compute_calmar(ret) >= 0.0

    def test_zero_dd(self) -> None:
        ret = pd.Series([0.0] * 100)
        assert compute_calmar(ret) == 0.0


class TestComputeWinRate:
    def test_all_positive(self) -> None:
        ret = pd.Series([0.001] * 100)
        assert compute_win_rate(ret) == 1.0

    def test_mixed(self) -> None:
        ret = pd.Series([0.001, -0.002, 0.003, -0.001, 0.002])
        assert 0.4 <= compute_win_rate(ret) <= 0.6

    def test_empty(self) -> None:
        assert compute_win_rate(pd.Series([], dtype=float)) == 0.0


class TestComputeMaxConsecutiveLoss:
    def test_no_losses(self) -> None:
        ret = pd.Series([0.001] * 10)
        assert compute_max_consecutive_loss(ret) == 0

    def test_consecutive_losses(self) -> None:
        ret = pd.Series([-0.001, -0.002, -0.003, 0.001, -0.001])
        assert compute_max_consecutive_loss(ret) == 3

    def test_empty(self) -> None:
        assert compute_max_consecutive_loss(pd.Series([], dtype=float)) == 0


class TestComputeAllMetrics:
    def test_basic(self) -> None:
        ret = pd.Series([0.001] * 252)
        m = compute_all_metrics(ret)
        assert "sharpe" in m
        assert "ann_return" in m
        assert "max_drawdown" in m
        assert m["n_days"] == 252

    def test_with_benchmark(self) -> None:
        ret = pd.Series([0.001] * 100)
        bench = pd.Series([0.0005] * 100)
        m = compute_all_metrics(ret, benchmark_returns=bench)
        assert "information_ratio" in m
        assert "beta" in m
        assert "alpha" in m

    def test_empty(self) -> None:
        m = compute_all_metrics(pd.Series([], dtype=float))
        assert "error" in m


# =========================================================================
# stability — rolling stability analysis
# =========================================================================


class TestStabilityAnalysis:
    @pytest.fixture
    def factor_panel(self) -> pd.DataFrame:
        dates = pd.bdate_range("2024-01-01", periods=60)
        symbols = ["A", "B"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        rng = np.random.RandomState(42)
        return pd.DataFrame({
            "factor_col_1": rng.randn(len(idx)),
            "close": 100 + np.cumsum(rng.randn(len(idx)) * 0.01),
        }, index=idx)

    @pytest.fixture
    def close_panel(self, factor_panel: pd.DataFrame) -> pd.DataFrame:
        return factor_panel[["close"]]

    def test_rolling_metrics(self, factor_panel: pd.DataFrame, close_panel: pd.DataFrame) -> None:
        from analysis_v2.ml.platform.evaluators.stability import rolling_metrics
        dates = pd.bdate_range("2024-01-01", periods=252)
        ret = pd.Series(np.random.randn(252) * 0.01, index=dates)
        result = rolling_metrics(ret)
        assert isinstance(result, pd.DataFrame), f"Expected DataFrame, got {type(result)}"
        assert "ann_return" in result.columns, f"Columns: {list(result.columns)}"
        assert len(result) > 0, "Expected non-empty result"

    def test_compute_stability_score(self) -> None:
        from analysis_v2.ml.platform.evaluators.stability import compute_stability_score
        rolling_df = pd.DataFrame({
            "ann_return": [0.05, 0.04, 0.06, 0.03, 0.05],
            "sharpe": [1.2, 1.0, 1.5, 0.8, 1.3],
            "max_drawdown": [-0.02, -0.03, -0.01, -0.04, -0.02],
        })
        score = compute_stability_score(rolling_df)
        assert isinstance(score, dict)
        assert "stability_score" in score
        assert "consistency" in score

    def test_year_by_year_analysis(self) -> None:
        from analysis_v2.ml.platform.evaluators.stability import year_by_year_analysis
        dates = pd.date_range("2024-01-01", periods=252, freq="D")
        returns = pd.Series(np.random.randn(252) * 0.01, index=dates)
        result = year_by_year_analysis(returns)
        assert isinstance(result, pd.DataFrame)
        assert 2024 in result["year"].values


# =========================================================================
# attribution — return attribution
# =========================================================================


class TestAttribution:
    def test_attribute_by_sector(self) -> None:
        from analysis_v2.ml.platform.evaluators.attribution import attribute_by_sector
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        symbols = ["A", "B", "C"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])

        weights = pd.DataFrame({"weight": [0.4, 0.3, 0.3] * 5}, index=idx)
        market = pd.DataFrame({
            "future_return_1d": [0.01, 0.02, 0.015] * 5,
            "industry": ["tech", "finance", "tech"] * 5,
        }, index=idx)

        # Flatten so we have trade_date / instrument as columns
        weights = weights.reset_index().rename(columns={"date": "trade_date", "symbol": "instrument"})
        market = market.reset_index().rename(columns={"date": "trade_date", "symbol": "instrument"})
        result = attribute_by_sector(weights, market, sector_col="industry")
        assert isinstance(result, pd.DataFrame)
        assert "contribution" in result.columns or "sector" in result.columns

    def test_no_market_data(self) -> None:
        from analysis_v2.ml.platform.evaluators.attribution import attribute_by_sector
        weights = pd.DataFrame({"weight": [0.5, 0.5]})
        result = attribute_by_sector(weights, pd.DataFrame())
        assert isinstance(result, pd.DataFrame)


# =========================================================================
# bootstrap — block-bootstrap significance testing
# =========================================================================


class TestBootstrap:
    def test_block_bootstrap_ic_test(self) -> None:
        rng = np.random.RandomState(42)
        ic = pd.Series(rng.randn(100) * 0.1 + 0.02)
        result = block_bootstrap_ic_test(ic, n_bootstrap=100)
        assert isinstance(result, dict)
        assert "p_value" in result
        assert "mean_ic" in result
        assert 0.0 <= result["p_value"] <= 1.0

    def test_block_bootstrap_short_series(self) -> None:
        ic = pd.Series([0.01, 0.02])
        result = block_bootstrap_ic_test(ic, n_bootstrap=10)
        assert isinstance(result, dict)
        assert "p_value" in result

    def test_block_bootstrap_empty(self) -> None:
        result = block_bootstrap_ic_test(pd.Series([], dtype=float), n_bootstrap=10)
        assert result.get("error") is not None or "p_value" in result


# =========================================================================
# capacity — alpha decay capacity estimation
# =========================================================================


class TestCapacity:
    def test_estimate_capacity_decay(self) -> None:
        rng = np.random.RandomState(42)
        n = 1000
        alpha = pd.Series(rng.randn(n) * 0.1 + 0.02, index=[f"s{i}" for i in range(n)])
        adv = pd.Series(rng.uniform(1e7, 1e9, n), index=alpha.index)
        result = estimate_capacity_decay(alpha, adv)
        assert isinstance(result, dict)
        assert "decay_ratio" in result
        assert "passes" in result
        assert "alpha_base" in result

    def test_no_overlap(self) -> None:
        alpha = pd.Series([0.01], index=["s1"])
        adv = pd.Series([1e8], index=["s2"])
        result = estimate_capacity_decay(alpha, adv)
        assert result.get("error") is not None

    def test_empty_alpha(self) -> None:
        result = estimate_capacity_decay(pd.Series([], dtype=float), pd.Series([], dtype=float))
        assert result.get("error") is not None


# =========================================================================
# freshness — freshness decay module
# =========================================================================


class TestFreshnessDecayModule:
    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        rows = []
        for stock in ["A", "B"]:
            for d in dates:
                rows.append({"date": d, "stock_id": stock, "factor_val": 1.0})
        return pd.DataFrame(rows)

    def test_compute_age(self, sample_df: pd.DataFrame) -> None:
        module = FreshnessDecayModule()
        age = module.compute_age_in_days(sample_df, factor_col="factor_val")
        assert isinstance(age, pd.Series)
        assert len(age) == len(sample_df)

    def test_freshness_weight(self) -> None:
        module = FreshnessDecayModule(tau_map={"momentum": 30})
        age = pd.Series([0, 10, 30, 90])
        weight = module.compute_freshness_weight(age, "momentum")
        assert all(weight <= 1.0)
        assert all(weight > 0.0)

    def test_freshness_weight_unknown_family(self) -> None:
        module = FreshnessDecayModule()
        age = pd.Series([0.0])
        weight = module.compute_freshness_weight(age, "unknown")
        assert weight.iloc[0] == pytest.approx(1.0, rel=1e-3)


# =========================================================================
# redundancy — factor redundancy & admission management
# =========================================================================


class TestComputeEffectiveDimension:
    def test_identity_matrix(self) -> None:
        corr = np.eye(5)
        n_eff = compute_effective_dimension(corr)
        assert n_eff == pytest.approx(5.0, abs=0.01)

    def test_perfect_correlation(self) -> None:
        corr = np.ones((5, 5))
        n_eff = compute_effective_dimension(corr)
        assert n_eff == pytest.approx(1.0, abs=0.01)

    def test_partial_redundancy(self) -> None:
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        n_eff = compute_effective_dimension(corr)
        assert 1.0 < n_eff < 2.0

    def test_non_square_raises(self) -> None:
        with pytest.raises(ValueError, match="方阵"):
            compute_effective_dimension(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    def test_nan_raises(self) -> None:
        with pytest.raises(ValueError, match="NaN"):
            compute_effective_dimension(np.array([[1.0, np.nan], [np.nan, 1.0]]))


class TestComputeFamilyEffectiveDimensions:
    def test_basic(self) -> None:
        df = pd.DataFrame({
            "date": ["2024-01-01"] * 10 + ["2024-01-02"] * 10,
            "factor_a": np.random.randn(20),
            "factor_b": np.random.randn(20),
            "factor_c": np.random.randn(20),
        })
        family_map = {"test": ["factor_a", "factor_b", "factor_c"]}
        result = compute_family_effective_dimensions(df, family_map, min_periods=1)
        assert isinstance(result, dict)
        assert "test" in result
        assert result["test"] > 0

    def test_missing_factor_raises(self) -> None:
        df = pd.DataFrame({"date": ["2024-01-01"], "factor_a": [1.0]})
        family_map = {"test": ["factor_a", "factor_missing"]}
        with pytest.raises(ValueError):
            compute_family_effective_dimensions(df, family_map, min_periods=1)


class TestDetectRedundantPairs:
    def test_high_correlation(self) -> None:
        rng = np.random.RandomState(42)
        n = 100
        x = rng.randn(n)
        df = pd.DataFrame({
            "date": ["2024-01-01"] * n,
            "fac_a": x,
            "fac_b": x + rng.randn(n) * 0.01,  # very close to fac_a
        })
        pairs = detect_redundant_pairs(df, ["fac_a", "fac_b"], threshold=0.9, min_periods=1)
        assert len(pairs) >= 1

    def test_no_redundant(self) -> None:
        rng = np.random.RandomState(42)
        n = 100
        df = pd.DataFrame({
            "date": ["2024-01-01"] * n,
            "fac_a": rng.randn(n),
            "fac_b": rng.randn(n),  # independent
        })
        pairs = detect_redundant_pairs(df, ["fac_a", "fac_b"], threshold=0.9, min_periods=1)
        assert len(pairs) == 0

    def test_missing_factor_raises(self) -> None:
        df = pd.DataFrame({"date": ["2024-01-01"], "fac_a": [1.0]})
        with pytest.raises(ValueError):
            detect_redundant_pairs(df, ["fac_a", "fac_missing"])


class TestFactorAdmissionManager:
    def test_add_to_shadow_pool(self) -> None:
        mgr = FactorAdmissionManager()
        mgr.add_to_shadow_pool("factor_1", "fast")
        assert "factor_1" in mgr.factors
        assert mgr.factors["factor_1"].stage == "shadow_pool"

    def test_duplicate_raises(self) -> None:
        mgr = FactorAdmissionManager()
        mgr.add_to_shadow_pool("factor_1", "fast")
        with pytest.raises(ValueError):
            mgr.add_to_shadow_pool("factor_1", "fast")

    def test_update_shadow_to_observation(self) -> None:
        mgr = FactorAdmissionManager()
        mgr.add_to_shadow_pool("f1", "fast")
        mgr.update(0, {"f1": 0.05})
        assert mgr.factors["f1"].stage == "observation"

    def test_observation_to_active(self) -> None:
        mgr = FactorAdmissionManager()
        # Override observation periods to 1
        mgr.observation_periods_map["fast"] = (1, 6)
        mgr.add_to_shadow_pool("f1", "fast")
        mgr.update(0, {"f1": 0.05})  # → observation
        mgr.update(1, {"f1": 0.05})  # → active (observation_periods=1 >= 1, cumulative > 0)
        assert mgr.factors["f1"].stage == "active"

    def test_retirement(self) -> None:
        mgr = FactorAdmissionManager()
        mgr.retirement_streak_threshold = 2
        mgr.observation_periods_map["fast"] = (1, 6)  # fast track through observation
        mgr.add_to_shadow_pool("f1", "fast")
        mgr.update(0, {"f1": 0.05})  # → observation
        mgr.update(1, {"f1": 0.05})  # → active (cumulative positive, observation_periods=1)
        mgr.update(2, {"f1": -0.01})
        mgr.update(3, {"f1": -0.01})
        assert mgr.factors["f1"].stage == "retired"

    def test_get_active_factors(self) -> None:
        mgr = FactorAdmissionManager()
        mgr.observation_periods_map["fast"] = (1, 6)
        mgr.add_to_shadow_pool("f1", "fast")
        mgr.add_to_shadow_pool("f2", "fast")
        mgr.update(0, {"f1": 0.05, "f2": 0.05})  # both → observation
        active = mgr.get_active_factors()
        assert len(active) == 2

    def test_get_status_report(self) -> None:
        mgr = FactorAdmissionManager()
        mgr.add_to_shadow_pool("f1", "fast")
        mgr.add_to_shadow_pool("f2", "medium")
        report = mgr.get_status_report()
        assert "stage_counts" in report
        assert report["stage_counts"]["shadow_pool"] == 2
