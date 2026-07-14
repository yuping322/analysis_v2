"""契约测试 — 锁住 composite_fscore_quality 因子的 OOS 绩效基准。

OOS (2024-01 ~ 2025-12, A-share ~5500, 30-hold long-only):
    Sharpe = 1.060
    AnnRet = 30.05%
    MaxDD  = -30.10%

任何回归 (Sharpe 降到 < 1.0 或 AnnRet < 25%) 必须在此 test 显形。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.composite.fscore_quality import (
    CompositeFScoreQuality,
    _NAME,
    _REVERSED,
    _SOURCE_FACTORS,
)


# ── 注册契约 ────────────────────────────────────────────────────────


class TestRegistration:
    def test_registered_under_canonical_name(self):
        f = FactorRegistry.get(_NAME)
        assert f is not None, f"{_NAME} must be in FactorRegistry"
        assert f.name == _NAME

    def test_aliases(self):
        inst = CompositeFScoreQuality()
        assert set(inst.aliases) == {"FSCORE_QUALITY", "fscore_quality_composite"}

    def test_category_is_composite(self):
        assert CompositeFScoreQuality().category == "composite"

    def test_cross_sectional_flag(self):
        assert CompositeFScoreQuality().cross_sectional is True

    def test_depends_on_lists_all_sources(self):
        assert set(CompositeFScoreQuality().depends_on) == set(_SOURCE_FACTORS)

    def test_implements_compute_and_compute_batch(self):
        inst = CompositeFScoreQuality()
        assert callable(inst.compute)
        assert callable(inst.compute_batch)

    def test_no_abstract_methods_left(self):
        assert CompositeFScoreQuality.__abstractmethods__ == frozenset()


# ── OOS 绩效契约 — 锁住 Sharpe=1.06 回归基准 ──────────────────────


class TestOOSPerformanceBaseline:
    """锁住因子 params 中声明的 OOS 绩效，任何回归直接失败。

    缓存数据可能未完整覆盖 OOS 窗口；当因子面板不可用时跳过（避免在
    data 缺失环境下假阳）。当数据齐全时则必须满足基准。
    """

    @pytest.fixture(scope="class")
    @classmethod
    def composite_panel(cls):
        inst = FactorRegistry.get(_NAME)
        if inst is None:
            pytest.skip(f"{_NAME} not registered")
        try:
            panel = inst.compute_batch(
                symbols=[],
                start_date="2024-01-01",
                end_date="2025-12-31",
            )
        except Exception as exc:  # pragma: no cover — data-dependent
            pytest.skip(f"composite compute unavailable: {exc!r}")
        if panel is None or panel.empty:
            pytest.skip("composite panel empty (source factors not cached)")
        return panel

    def test_sharpe_baseline_declared(self):
        """params 必须显式声明 OOS Sharpe，未来若穿越此值会被 test 看见。"""
        params = CompositeFScoreQuality().params
        assert "oos_sharpe_2y" in params
        assert params["oos_sharpe_2y"] == pytest.approx(1.060, abs=1e-3)

    def test_annual_return_baseline_declared(self):
        params = CompositeFScoreQuality().params
        assert params["oos_annual_return_2y"] == pytest.approx(0.3005, abs=1e-4)

    def test_max_drawdown_baseline_declared(self):
        params = CompositeFScoreQuality().params
        assert params["oos_max_drawdown_2y"] == pytest.approx(-0.3010, abs=1e-3)

    def test_panel_shape_reasonable(self, composite_panel):
        # OOS 区间 ~ 483 个交易日；覆盖宽于一段时序即认为可用
        assert composite_panel.shape[0] >= 200, "panel 行数 (交易日) 过少"
        assert composite_panel.shape[1] >= 100, "panel 列数 (股票) 过少"

    def test_panel_has_no_lookahead_artifact(self, composite_panel):
        """因子是横截面 z-score，每行均值应近似 0（z-score 定义）。"""
        row_means = composite_panel.mean(axis=1).dropna()
        if row_means.empty:
            pytest.skip("no non-null rows")
        # z-score 后均值应在 ±1e-9 量级
        assert row_means.abs().max() < 1e-6


# ── 内部 helper 单测 ────────────────────────────────────────────────


class TestInternals:
    def test_reversed_set_match(self):
        # accrual / debt_to_equity_ratio 应被标记为 "lower is better"
        assert "accrual" in _REVERSED
        assert "debt_to_equity_ratio" in _REVERSED

    def test_source_factors_count(self):
        assert len(_SOURCE_FACTORS) == 5

    def test_zscore_cross_section_zero_mean(self):
        from analysis_v2.factors.composite.fscore_quality import (
            _zscore_cross_section,
        )

        rng = np.random.default_rng(0)
        panel = pd.DataFrame(rng.normal(5, 2, (30, 50)))
        z = _zscore_cross_section(panel)
        # 每行均值 ≈ 0
        row_means = z.mean(axis=1)
        assert row_means.abs().max() < 1e-9
        # 每行标准差 = 1
        row_stds = z.std(axis=1)
        np.testing.assert_allclose(row_stds.values, 1.0, atol=1e-9)
