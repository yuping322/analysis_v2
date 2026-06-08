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


# ─────────────────────────────────────────────────────────────────────────
# Fix 4: pool_grader 重复实现 + 死 import 已清理
# ─────────────────────────────────────────────────────────────────────────


class TestPoolGraderRefactor:
    """验证 Fix 4: pool_grader 不再有重复的 _denorm_to_factorall 和死 import _denorm。"""

    def test_no_duplicate_denorm_function(self):
        """pool_grader 不应再定义 _denorm_to_factorall(universe.py 已有)。"""
        from analysis_v2.ml.alpha_lab.grading import pool_grader

        assert not hasattr(pool_grader, "_denorm_to_factorall"), (
            "pool_grader 不应再重复实现 _denorm_to_factorall(universe.py 已有 _denormalize_to_factorall)"
        )

    def test_no_dead_import(self):
        """pool_grader 不应再有 ``_denormalize_for_panel as _denorm`` 的死 import。"""
        import inspect

        from analysis_v2.ml.alpha_lab.grading import pool_grader

        src = inspect.getsource(pool_grader)
        assert "_denormalize_for_panel as _denorm" not in src, (
            "死 import 仍未清理"
        )
        # 实际导入应是 _denormalize_to_factorall
        assert "_denormalize_to_factorall" in src, (
            "应从 universe.py 导入 _denormalize_to_factorall"
        )

    def test_match_pool_to_factor_columns_basic(self):
        """_match_pool_to_factor_columns: .SH/.SZ → .XSHG/.XSHE 桥接。"""
        from analysis_v2.ml.alpha_lab.grading.pool_grader import (
            _match_pool_to_factor_columns,
        )

        factor_cols = pd.Index(
            ["000001.XSHE", "600000.XSHG", "300750.XSHE"]
        )
        # pool 内部 .SH/.SZ 格式
        pool_syms = {"000001.SZ", "600000.SH", "300750.SZ"}
        matched = _match_pool_to_factor_columns(pool_syms, factor_cols)
        assert set(matched) == {
            "000001.XSHE",
            "600000.XSHG",
            "300750.XSHE",
        }

    def test_match_pool_to_factor_columns_no_duplicates(self):
        """同一 symbol 的两个候选格式不应重复匹配。"""
        from analysis_v2.ml.alpha_lab.grading.pool_grader import (
            _match_pool_to_factor_columns,
        )

        factor_cols = pd.Index(["000001.XSHE"])
        # 同一个 000001 同时给 .SZ 和 .XSHE → 不应重复
        pool_syms = {"000001.SZ", "000001.XSHE"}
        matched = _match_pool_to_factor_columns(pool_syms, factor_cols)
        assert len(matched) == 1
        assert matched[0] == "000001.XSHE"

    def test_match_pool_to_factor_columns_no_match(self):
        """无交集时返回空。"""
        from analysis_v2.ml.alpha_lab.grading.pool_grader import (
            _match_pool_to_factor_columns,
        )

        factor_cols = pd.Index(["000001.XSHE", "600000.XSHG"])
        pool_syms = {"999999.SZ", "888888.SH"}  # 都不在 factor_cols
        matched = _match_pool_to_factor_columns(pool_syms, factor_cols)
        assert matched == []

    def test_match_pool_to_factor_columns_case_insensitive(self):
        """大小写不敏感匹配。"""
        from analysis_v2.ml.alpha_lab.grading.pool_grader import (
            _match_pool_to_factor_columns,
        )

        factor_cols = pd.Index(["000001.XSHE"])
        # 故意大小写错乱
        pool_syms = {"000001.sz", "000001.SZ"}
        matched = _match_pool_to_factor_columns(pool_syms, factor_cols)
        assert len(matched) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
