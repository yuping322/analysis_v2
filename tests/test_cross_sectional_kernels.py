"""Golden tests for cs_regress_residual and cs_neutralize in _cross_sectional_kernels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch._cross_sectional_kernels import (
    cs_demean,
    cs_neutralize,
    cs_rank,
    cs_regress_residual,
    cs_winsorize,
    cs_zscore,
)


def _make_panel(
    n_sym: int = 50, n_dates: int = 20
) -> pd.MultiIndex:
    symbols = [f"S{i:04d}" for i in range(n_sym)]
    dates = pd.date_range("2024-01-02", periods=n_dates, freq="B")
    return pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])


class TestRegressResidual:
    """Verify cs_regress_residual matches np.linalg.lstsq per date."""

    def test_simple_ols(self):
        idx = _make_panel(50, 20)
        rng = np.random.default_rng(42)
        n = len(idx)

        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        noise = rng.normal(0, 0.01, n)
        y = 1.5 + 2.0 * x1 - 0.75 * x2 + noise

        series = pd.Series(y, index=idx)
        reg_df = pd.DataFrame({"x1": x1, "x2": x2}, index=idx)

        result = cs_regress_residual(series, reg_df)

        for d in idx.get_level_values("date").unique()[:5]:
            mask = idx.get_level_values("date") == d
            y_d = y[mask]
            X_d = np.column_stack([np.ones(len(y_d)), x1[mask], x2[mask]])
            beta, _, _, _ = np.linalg.lstsq(X_d, y_d, rcond=None)
            expected = y_d - X_d @ beta
            np.testing.assert_allclose(result[mask], expected, rtol=1e-9)

    def test_no_intercept(self):
        idx = _make_panel(30, 10)
        rng = np.random.default_rng(7)
        n = len(idx)

        x1 = rng.normal(0, 1, n)
        y = 0.5 * x1 + rng.normal(0, 0.01, n)

        series = pd.Series(y, index=idx)
        reg_df = pd.DataFrame({"x1": x1}, index=idx)

        result = cs_regress_residual(series, reg_df, intercept=False)

        for d in idx.get_level_values("date").unique()[:3]:
            mask = idx.get_level_values("date") == d
            X_d = x1[mask].reshape(-1, 1)
            beta, _, _, _ = np.linalg.lstsq(X_d, y[mask], rcond=None)
            expected = y[mask] - X_d @ beta
            np.testing.assert_allclose(result[mask], expected, rtol=1e-9)

    def test_with_nans(self):
        idx = _make_panel(30, 10)
        rng = np.random.default_rng(99)
        n = len(idx)

        x1 = rng.normal(0, 1, n)
        y = 2.0 + 1.5 * x1 + rng.normal(0, 0.01, n)

        # inject NaNs in y
        y[5] = np.nan
        y[42] = np.nan
        # inject NaN in regressor
        x1[12] = np.nan

        series = pd.Series(y, index=idx)
        result = cs_regress_residual(series, pd.DataFrame({"x1": x1}, index=idx))

        # NaN y/regressor → NaN residual
        assert np.isnan(result.iloc[5])
        assert np.isnan(result.iloc[42])
        assert np.isnan(result.iloc[12])

    def test_empty_category(self):
        """All symbols same industry → skip neutralization."""
        idx = _make_panel(10, 5)
        series = pd.Series(np.arange(len(idx)), index=idx, dtype=float)
        by = pd.Series("Same", index=idx)
        result = cs_neutralize(series, by)
        # all NaN because only one group
        assert result.isna().all()


class TestNeutralize:
    """Verify cs_neutralize removes industry mean."""

    def test_industry_neutralize(self):
        idx = _make_panel(60, 15)
        rng = np.random.default_rng(123)
        n = len(idx)

        ind = rng.choice(["Tech", "Finance", "Health", "Energy"], n)
        base = np.where(ind == "Tech", 0.3, np.where(ind == "Finance", -0.1, 0.0))
        noise = rng.normal(0, 0.02, n)
        y = base + noise

        series = pd.Series(y, index=idx)
        by = pd.Series(ind, index=idx)

        result = cs_neutralize(series, by)

        # Tech mean within each date should be ~0 after neutralization
        for d in idx.get_level_values("date").unique()[:5]:
            mask = idx.get_level_values("date") == d
            tech_mask = mask & (by == "Tech")
            tech_mean = result[tech_mask].mean()
            assert abs(float(tech_mean)) < 0.01, f"{d}: Tech mean {tech_mean} not close to 0"


class TestExistingKernels:
    """Smoke tests for existing kernels to prevent regressions."""

    def test_cs_rank_range(self):
        idx = _make_panel(20, 5)
        rng = np.random.default_rng(1)
        series = pd.Series(rng.normal(0, 1, len(idx)), index=idx)
        result = cs_rank(series)
        valid = result.dropna()
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_cs_zscore_std(self):
        idx = _make_panel(20, 5)
        rng = np.random.default_rng(2)
        series = pd.Series(rng.normal(0, 1, len(idx)), index=idx)
        result = cs_zscore(series)
        for d in idx.get_level_values("date").unique():
            d_mask = idx.get_level_values("date") == d
            d_vals = result[d_mask].dropna()
            if len(d_vals) > 2:
                assert abs(float(d_vals.std() - 1.0)) < 0.15

    def test_cs_winsorize_clips(self):
        idx = _make_panel(20, 5)
        rng = np.random.default_rng(3)
        raw = rng.normal(0, 1, len(idx))
        raw[0] = 100.0  # extreme outlier
        series = pd.Series(raw, index=idx)
        result = cs_winsorize(series, n=3.0)
        assert result.max() < 20.0
        assert result.min() > -20.0

    def test_cs_demean_zero_mean(self):
        idx = _make_panel(20, 5)
        rng = np.random.default_rng(4)
        series = pd.Series(rng.normal(0, 1, len(idx)), index=idx)
        # Per-symbol groups (same group for a symbol across all dates)
        syms = idx.get_level_values("symbol")
        unique_syms = syms.unique()
        sym_to_grp = {s: rng.choice(["A", "B", "C"]) for s in unique_syms}
        ind = pd.Series([sym_to_grp[s] for s in syms], index=idx)
        result = cs_demean(series, ind)
        for d in idx.get_level_values("date").unique()[:3]:
            for grp in ["A", "B", "C"]:
                mask = (idx.get_level_values("date") == d) & (ind == grp)
                grp_vals = result[mask].dropna()
                if len(grp_vals) > 1:
                    assert abs(float(grp_vals.mean())) < 0.01
