"""Tests for industry_rotation.py — IndustryRotationV1 strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.industry_rotation import IndustryRotationV1


class TestIndustryRotationV1:
    @pytest.fixture
    def strategy(self):
        return IndustryRotationV1()

    @pytest.fixture
    def sample_panels(self):
        """Minimal factor/close panels for testing."""
        dates = pd.date_range("2025-01-01", periods=120, freq="B")
        np.random.seed(42)
        rng = np.random.default_rng(42)

        symbols = [f"S{i:04d}" for i in range(50)]
        close = pd.DataFrame(
            rng.lognormal(0, 0.02, (len(dates), len(symbols))).cumprod(axis=0),
            index=dates,
            columns=symbols,
        )
        dmi = pd.DataFrame(
            np.abs(rng.normal(0.5, 0.15, (len(dates), len(symbols)))),
            index=dates,
            columns=symbols,
        )
        eps = pd.DataFrame(
            rng.normal(0.1, 0.3, (len(dates), len(symbols))),
            index=dates,
            columns=symbols,
        )
        # momentum: 50 industries
        inds = [f"I{i:04d}" for i in range(31)]
        mom60 = pd.DataFrame(
            rng.normal(0, 0.02, (len(dates), len(inds))),
            index=dates,
            columns=inds,
        )
        crowd = pd.DataFrame(
            rng.uniform(0.8, 1.2, (len(dates), len(inds))),
            index=dates,
            columns=inds,
        )
        pros = pd.DataFrame(
            rng.normal(0.05, 0.1, (len(dates), len(inds))),
            index=dates,
            columns=inds,
        )
        return {
            "dmi": dmi,
            "yoy_eps": eps,
            "momentum_60d": mom60,
            "crowding_davol20": crowd,
            "prosperity_yoy": pros,
        }, close

    def test_name(self, strategy):
        assert strategy.name == "industry_rotation_v1"

    def test_default_params(self, strategy):
        assert strategy.N_INDUSTRIES == 4
        assert strategy.K_STOCKS_PER_INDUSTRY == 5
        assert strategy.REBAL_DAYS == 10
        assert strategy.W_EPS == 0.5

    def test_generate_returns_dataframe(self, strategy, sample_panels):
        factor_panels, close_panel = sample_panels
        weights = strategy.generate(factor_panels, close_panel)
        assert isinstance(weights, pd.DataFrame)
        # Should have some rebal dates
        assert len(weights) > 0

    def test_generate_weights_sum_to_one(self, strategy, sample_panels):
        factor_panels, close_panel = sample_panels
        weights = strategy.generate(factor_panels, close_panel)
        if len(weights) > 0:
            for idx in weights.index:
                row_sum = weights.loc[idx].sum()
                # Allow for floating point
                if row_sum > 0:
                    assert abs(row_sum - 1.0) < 1e-9

    def test_generate_respects_rebal_days(self, strategy, sample_panels):
        factor_panels, close_panel = sample_panels
        weights = strategy.generate(factor_panels, close_panel)
        if len(weights) > 2:
            # Check that rebalance period is ~10 days
            diff = pd.Series(weights.index).diff().dropna()
            # Trading days, so 10 bus days ~ 14 calendar days
            median_diff = diff.median()
            assert 7 <= median_diff.total_seconds() / 86400 <= 16  # loose bound

    def test_generate_missing_factors_returns_empty(self, strategy, sample_panels):
        _factor_panels, close_panel = sample_panels
        empty_result = strategy.generate({}, close_panel)
        assert empty_result.empty

    def test_generate_short_history_returns_empty(self, strategy):
        dates = pd.date_range("2025-01-01", periods=30, freq="B")
        close = pd.DataFrame(index=dates, columns=["S0001"])
        dmi = pd.DataFrame(index=dates, columns=["S0001"])
        eps = pd.DataFrame(index=dates, columns=["S0001"])
        result = strategy.generate({"dmi": dmi, "yoy_eps": eps}, close)
        assert result.empty

    def test_generate_with_kwargs_override(self, strategy, sample_panels):
        factor_panels, close_panel = sample_panels
        w1 = strategy.generate(
            factor_panels, close_panel, n_industries=2, top_k_per_industry=3
        )
        if len(w1) > 0:
            max_pos = w1.iloc[0][w1.iloc[0] > 0].count()
            assert max_pos <= 2 * 3  # 2 industries * 3 stocks
