"""Unit tests for grading module."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.alpha_lab.grading.anti_overfit_wrap import run_anti_overfit
from analysis_v2.ml.alpha_lab.grading.grade_thresholds import (
    A_PLUS_THRESHOLD,
    get_grade,
)
from analysis_v2.ml.alpha_lab.grading.multi_period import compute_period_stats
from analysis_v2.ml.alpha_lab.grading.pool_grader import evaluate_pools

logging.basicConfig(level=logging.WARNING)


def _make_panel(n_dates: int = 60, n_stocks: int = 100, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成随机 panel + returns。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_dates, freq="D")
    syms = [f"{i:06d}.XSHE" for i in range(n_stocks)]
    factor_vals = rng.normal(size=(n_dates * n_stocks, 1)).reshape(n_dates, n_stocks)
    ret_vals = rng.normal(loc=0.001, scale=0.02, size=(n_dates, n_stocks))
    f_w = pd.DataFrame(factor_vals, index=dates, columns=syms)
    r_w = pd.DataFrame(ret_vals, index=dates, columns=syms)
    return f_w, r_w


def test_get_grade_a_plus():
    assert get_grade(95.0) == "A+"
    assert get_grade(99.0) == "A+"
    assert get_grade(100.0) == "A+"


def test_get_grade_other_levels():
    assert get_grade(85.0) == "A-"
    assert get_grade(75.0) == "B+"
    assert get_grade(50.0) == "B-"
    assert get_grade(10.0) == "D"


def test_a_plus_threshold_value():
    # 与 APlusCriteria.from_preset("balanced").min_total_score 对齐
    from analysis_v2.ml.alpha_lab.config import APlusCriteria
    assert A_PLUS_THRESHOLD == APlusCriteria.from_preset("balanced").min_total_score


def test_compute_period_stats_random():
    f_w, r_w = _make_panel(n_dates=60, n_stocks=100)
    stats = compute_period_stats(f_w, r_w, period="all", min_dates=10)
    assert stats.n_dates == 60
    assert isinstance(stats.ic_mean, float)
    assert isinstance(stats.ic_ir, float)


def test_compute_period_stats_specific_year():
    f_w, r_w = _make_panel(n_dates=60, n_stocks=100)
    stats = compute_period_stats(f_w, r_w, period="2025", min_dates=10)
    assert stats.n_dates == 60
    assert stats.period == "2025"


def test_compute_period_stats_empty():
    f_w = pd.DataFrame()
    r_w = pd.DataFrame()
    stats = compute_period_stats(f_w, r_w, period="all")
    assert stats.n_dates == 0


def test_evaluate_pools_returns_dict():
    f_w, r_w = _make_panel(n_dates=60, n_stocks=200)
    panel_mi = pd.DataFrame(
        np.random.default_rng(0).normal(size=(60 * 200, 1)),
        index=pd.MultiIndex.from_product(
            [pd.date_range("2025-01-01", periods=60), f_w.columns],
            names=["date", "instrument"],
        ),
        columns=["market_cap"],
    )
    pools = evaluate_pools(f_w, r_w, pools=["ALL"], panel_for_universe=panel_mi, min_ir=0.01)
    assert "ALL" in pools
    ps = pools["ALL"]
    assert ps.n_dates == 60
    assert ps.n_stocks == 200


def test_run_anti_overfit_basic():
    f_w, r_w = _make_panel(n_dates=80, n_stocks=100)
    summary = run_anti_overfit(f_w, r_w, random_state=42)
    assert summary.score >= 0
    assert summary.score <= 100
    assert isinstance(summary.passed_count, int)
    assert len(summary.test_results) == 4


def test_run_anti_overfit_handles_edge():
    dates = pd.date_range("2025-01-01", periods=20, freq="D")
    syms = [f"{i:06d}.XSHE" for i in range(30)]
    f_w = pd.DataFrame(np.random.default_rng(1).normal(size=(20, 30)), index=dates, columns=syms)
    r_w = pd.DataFrame(np.random.default_rng(2).normal(size=(20, 30)), index=dates, columns=syms)
    summary = run_anti_overfit(f_w, r_w)
    assert summary is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
