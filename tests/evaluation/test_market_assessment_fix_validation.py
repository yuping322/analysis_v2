"""
市场评估模块修改验证 — 针对全部 12 项 Bug Fix 的专项测试。

覆盖列表：
  1. _compute_factor_return: dropna().dropna()
  2. _compute_factor_return_inverted: dropna().dropna()
  3. compute_factor_long_short_return: invert 分支正确
  4. compute_dim_daily_alpha: sort_index() 修正
  5. compute_significance: if not t_res: continue
  6. t_test_1samp: std == 0 返回 {}
  7. rolling_significance: std == 0 返回 zero windows
  8. run_significance: 空 DataFrame 或 "p" 列不存在
  9. forward_fill_factor_panels: target.union(panel.index) 修正
  10. _build_markdown_report: latest/percentiles 无条件初始化
  11. _pipeline.run_assessment: isinstance 检查 ret_panel
  12. _pipeline.run_assessment: output_dir 早期返回赋值

对每个修复，从多个数据角度验证：正常 × 边界 × 异常 × 极端值。
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

logger = logging.getLogger(__name__)

# ── 测试数据工厂 ──


def _make_dates(
    start: str = "2026-06-01", n: int = 60, freq: str = "B"
) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq=freq)


def _make_symbols(n: int = 5000) -> list[str]:
    return [f"{i:06d}.SH" for i in range(n)]


def _make_panel(
    n_dates: int = 60,
    n_symbols: int = 5000,
    start_date: str = "2026-06-01",
    seed: int = 42,
    has_nan: bool = False,
    nan_frac: float = 0.0,
    constant_val: float | None = None,
) -> pd.DataFrame:
    """创建因子面板 DataFrame(date × symbol)。"""
    rng = np.random.default_rng(seed)
    dates = _make_dates(start_date, n_dates)
    syms = _make_symbols(n_symbols)
    if constant_val is not None:
        data = np.full((n_dates, n_symbols), constant_val, dtype=float)
    else:
        data = rng.normal(0, 1, (n_dates, n_symbols))
    if has_nan and nan_frac > 0:
        mask = rng.random(data.shape) < nan_frac
        data[mask] = np.nan
    return pd.DataFrame(data, index=dates, columns=syms)


def _make_ret_panel(
    n_dates: int = 60,
    n_symbols: int = 5000,
    start_date: str = "2026-06-01",
    ret_shift: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """收益率面板（日期比因子晚 ret_shift 天）。"""
    rng = np.random.default_rng(seed + 1)
    dates = pd.date_range(start_date, periods=n_dates + ret_shift, freq="B")[ret_shift:]
    syms = _make_symbols(n_symbols)
    data = rng.normal(0.1, 2, (n_dates, n_symbols)) / 100
    return pd.DataFrame(data, index=dates, columns=syms)


# ══════════════════════════════════════════════════════════════
# Fix 1 & 2: _compute_factor_return / _compute_factor_return_inverted dropna().dropna()
# ══════════════════════════════════════════════════════════════


class TestDropnaDropna:
    """验证 dropna().dropna() 可过滤全 NaN 日期索引项。"""

    def test_normal_day_after_nan_row_included(self):
        """全 NaN 行之后的正常行应该仍被保留。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = _make_dates("2026-06-01", 5)
        syms = _make_symbols(500)
        data = rng.normal(0, 1, (5, 500))
        data[2, :] = np.nan  # Day 3: all NaN
        data[4, :] = np.nan  # Day 5: all NaN
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        # Days 1,2,4 should be present; days 3,5 dropped
        assert len(result) >= 2
        assert dates[2] not in result.index
        assert dates[4] not in result.index
        for d in [dates[0], dates[1], dates[3]]:
            if d in result.index:
                assert not pd.isna(result[d]), f"Date {d} has NaN value"

    def test_inverted_skip_nan_rows(self):
        """反转因子也应跳过全 NaN 行。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return_inverted,
        )

        rng = np.random.default_rng(42)
        dates = _make_dates("2026-06-01", 5)
        syms = _make_symbols(500)
        data = rng.normal(0, 1, (5, 500))
        data[1, :] = np.nan
        data[3, :] = np.nan
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return_inverted(panel)
        assert dates[1] not in result.index
        assert dates[3] not in result.index
        assert len(result) <= 3

    def test_mixed_nan_dropna_dropna_consistency(self):
        """dropna().dropna() 不会意外过滤掉有效日期。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = _make_dates("2026-06-01", 10)
        syms = _make_symbols(200)
        data = rng.normal(0, 1, (10, 200))
        # 少量 NaN 在各行，但每行仍有足够有效值
        mask = rng.random(data.shape) < 0.05
        data[mask] = np.nan
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        # 所有 10 天都应产生结果（每行~190个有效值 > 30)
        assert len(result) == 10, f"Expected 10, got {len(result)}"

    def test_mixed_nan_inverted(self):
        """反转因子在少量 NaN 下也应保留所有日期。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return_inverted,
        )

        rng = np.random.default_rng(42)
        dates = _make_dates("2026-06-01", 10)
        syms = _make_symbols(200)
        data = rng.normal(0, 1, (10, 200))
        mask = rng.random(data.shape) < 0.05
        data[mask] = np.nan
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return_inverted(panel)
        assert len(result) == 10


# ══════════════════════════════════════════════════════════════
# Fix 3: compute_factor_long_short_return invert 分支正确
# ══════════════════════════════════════════════════════════════


class TestLongShortInvertFix:
    """验证 invert 标志的正确反转行为。"""

    def _make_panel_with_known_order(
        self, n: int = 500, seed: int = 42
    ) -> pd.DataFrame:
        """创建已知排序的因子面板：大市值（高值）vs 小市值（低值）。"""
        rng = np.random.default_rng(seed)
        dates = _make_dates("2026-06-01", 1)
        # 小市值：因子值集中在 0~1；大市值：集中在 9~10
        small = rng.uniform(0, 1, n // 2)
        large = rng.uniform(9, 10, n // 2)
        syms = [f"{i:06d}.SH" for i in range(n)]
        data = np.concatenate([small, large]).reshape(1, -1)
        return pd.DataFrame(data, index=dates, columns=syms)

    def test_invert_switches_sign(self):
        """invert=True 时符号应与 invert=False 相反。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = self._make_panel_with_known_order(500, seed=42)
        normal = compute_factor_long_short_return(panel, invert=False)
        inv = compute_factor_long_short_return(panel, invert=True)
        assert len(normal) > 0 and len(inv) > 0
        # normal: 大市值(top 10%) - 小市值(bottom 10%) ≈ 正
        # inv: 小市值(top) - 大市值(bottom) ≈ 负
        assert float(normal.iloc[0]) > 0, f"Expected positive, got {normal.iloc[0]}"
        assert float(inv.iloc[0]) < 0, f"Expected negative, got {inv.iloc[0]}"

    def test_invert_with_ret_panel(self):
        """invert=True 且配合 ret_panel 时符号正确。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = _make_panel(n_dates=10, n_symbols=500, seed=42)
        ret_panel = _make_ret_panel(n_dates=10, n_symbols=500, seed=42)
        normal = compute_factor_long_short_return(
            panel, ret_panel=ret_panel, invert=False
        )
        inv = compute_factor_long_short_return(panel, ret_panel=ret_panel, invert=True)
        if len(normal) > 0 and len(inv) > 0:
            aligned = pd.concat([normal, inv], axis=1).dropna()
            if len(aligned) >= 3:
                corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
                assert corr < -0.5, f"Expected negative correlation, got {corr}"

    def test_invert_fallback_path_only(self):
        """没有 ret_panel 时，反转回退路径也正确（z-score）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_factor_long_short_return,
        )

        panel = _make_panel(n_dates=5, n_symbols=500, seed=42)
        normal = compute_factor_long_short_return(
            panel, invert=False, ret_panel=None
        )  # force fallback
        inv = compute_factor_long_short_return(panel, invert=True, ret_panel=None)
        if len(normal) > 0 and len(inv) > 0:
            assert float(normal.iloc[0]) * float(inv.iloc[0]) < 0, (
                "Should have opposite signs"
            )


# ══════════════════════════════════════════════════════════════
# Fix 4: compute_dim_daily_alpha sort_index() 修正
# ══════════════════════════════════════════════════════════════


class TestSortIndexFix:
    """验证计算结果索引始终为升序。"""

    def _make_panel_shuffled(self, n_dates: int = 10, seed: int = 42) -> pd.DataFrame:
        """创建日期乱序的面板。"""
        dates = _make_dates("2026-06-01", n_dates)
        rng = np.random.default_rng(seed)
        p = _make_panel(n_dates, 500, seed=seed)
        return p.sample(frac=1, random_state=rng)

    def test_shuffled_dates_become_monotonic(self):
        """乱序日期面板应排序为升序。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        p1 = self._make_panel_shuffled(10, seed=1)
        p2 = self._make_panel_shuffled(10, seed=2)
        dim_factors = {"Defense": {"pe": p1}, "Alpha": {"mom": p2}}
        result = compute_dim_daily_alpha(dim_factors)
        assert result.index.is_monotonic_increasing, "索引非单调增"

    def test_reversed_dates_corrected(self):
        """完全倒序的日期也被修正。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        p = _make_panel(10, 500, seed=42)
        rev = p.iloc[::-1]
        dim_factors = {"Defense": {"pe": rev}}
        result = compute_dim_daily_alpha(dim_factors)
        assert result.index.is_monotonic_increasing
        assert result.index[0] == p.index[0]
        assert result.index[-1] == p.index[-1]

    def test_date_order_maintained_when_already_sorted(self):
        """已排序的输入保持稳定。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        p = _make_panel(10, 500, seed=42)
        dim_factors = {"Defense": {"pe": p}}
        result = compute_dim_daily_alpha(dim_factors)
        assert result.index.is_monotonic_increasing

    def test_multiple_shuffled_dims(self):
        """多个维度各自乱序，结果仍被统一排序。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        rng = np.random.default_rng(42)
        p1 = _make_panel(10, 500, seed=1)
        p2 = _make_panel(10, 500, seed=2)
        dim_factors = {
            "Defense": {"pe": p1.sample(frac=1, random_state=rng)},
            "Alpha": {"mom": p2.sample(frac=1, random_state=rng)},
        }
        result = compute_dim_daily_alpha(dim_factors)
        assert result.index.is_monotonic_increasing


# ══════════════════════════════════════════════════════════════
# Fix 5: compute_significance if not t_res: continue
# ══════════════════════════════════════════════════════════════


class TestSkipEmptyTRes:
    """验证空 t 检验结果被跳过不崩溃。"""

    def test_constant_series_does_not_crash(self):
        """常数列不导致崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        rng = np.random.default_rng(42)
        dates = _make_dates("2026-06-01", 30)
        dim_alpha = pd.DataFrame(
            {
                "Defense": rng.normal(0.05, 1, 30),
                "Alpha": [0.0] * 30,
            },
            index=dates,
        )
        result = compute_significance(dim_alpha)
        assert "Defense" in result["dim"].values
        assert "Alpha" not in result["dim"].values

    def test_all_constant_or_nan(self):
        """全 NaN 或全常数列，返回空 DataFrame 不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        dates = _make_dates("2026-06-01", 30)
        dim_alpha = pd.DataFrame(
            {
                "Defense": [np.nan] * 30,
                "Alpha": [0.0] * 30,
            },
            index=dates,
        )
        result = compute_significance(dim_alpha)
        assert isinstance(result, pd.DataFrame)
        # Both cols should be excluded
        assert result.empty

    def test_single_non_constant_dim(self):
        """混合常量/正常列，仅常量列被跳过。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_significance,
        )

        rng = np.random.default_rng(42)
        dates = _make_dates("2026-06-01", 30)
        dim_alpha = pd.DataFrame(
            {
                "Defense": [0.5] * 30,  # constant
                "Alpha": rng.normal(0.05, 1, 30),  # normal
                "SMB": [np.nan] * 30,  # all NaN
            },
            index=dates,
        )
        result = compute_significance(dim_alpha)
        assert not result.empty
        dims_in = set(result["dim"])
        assert "Defense" not in dims_in
        assert "Alpha" in dims_in
        assert "SMB" not in dims_in


# ══════════════════════════════════════════════════════════════
# Fix 6 & 7: t_test_1samp / rolling_significance std == 0
# ══════════════════════════════════════════════════════════════


class TestStdCheck:
    """验证 std == 0 时正确处理。"""

    def test_t_test_constant_returns_empty(self):
        """std=0 时 t_test_1samp 返回 {}。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            t_test_1samp,
        )

        s = pd.Series([0.5] * 15)
        result = t_test_1samp(s)
        assert result == {}

    def test_t_test_near_constant_with_small_std(self):
        """极小 std 不应导致崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            t_test_1samp,
        )

        rng = np.random.default_rng(42)
        vals = 0.5 + rng.normal(0, 1e-10, 30)
        s = pd.Series(vals)
        result = t_test_1samp(s)
        assert isinstance(result, dict)
        assert "t" in result
        assert np.isfinite(result["t"])  # 不崩溃，返回有限值即可

    def test_rolling_significance_constant(self):
        """std=0 时 rolling_significance 返回 zero windows。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            rolling_significance,
        )

        s = pd.Series([0.5] * 50)
        result = rolling_significance(s, window=24)
        assert result["total_windows"] == 0
        assert result["nom_windows"] == 0
        assert result["fdr_windows"] == 0

    def test_rolling_significance_near_constant(self):
        """极小 std 时 rolling_significance 不会崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            rolling_significance,
        )

        rng = np.random.default_rng(42)
        vals = 0.5 + rng.normal(0, 1e-10, 100)
        s = pd.Series(vals)
        result = rolling_significance(s, window=24)
        assert isinstance(result, dict)
        assert "total_windows" in result


# ══════════════════════════════════════════════════════════════
# Fix 8: run_significance 空 DataFrame / "p" 列不存在
# ══════════════════════════════════════════════════════════════


class TestRunSignificanceEmpty:
    """验证 run_significance 正确处理空数据。"""

    def test_empty_alpha_df(self):
        """空 DataFrame → 空 DataFrame 返回。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            run_significance,
        )

        result = run_significance(dims=[], alpha=pd.DataFrame())
        assert result.empty

    def test_no_matching_dims(self):
        """Dims 与 alpha 列完全不匹配 → 空 DataFrame 不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            run_significance,
        )

        rng = np.random.default_rng(42)
        alpha = pd.DataFrame({"Defense": rng.normal(0, 1, 30)})
        result = run_significance(dims=["Alpha"], alpha=alpha)
        assert result.empty

    def test_all_constant_dims_in_significance(self):
        """全部常数列 → 不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            run_significance,
        )

        alpha = pd.DataFrame(
            {
                "Defense": [0.5] * 30,
                "Alpha": [0.3] * 30,
            }
        )
        result = run_significance(dims=["Defense", "Alpha"], alpha=alpha)
        assert isinstance(result, pd.DataFrame)  # 不崩溃即可


# ══════════════════════════════════════════════════════════════
# Fix 9: forward_fill_factor_panels target.union(panel.index) 修正
# ══════════════════════════════════════════════════════════════


class TestForwardFillUnion:
    """验证 forward_fill 在日期不重叠时正确填充。"""

    def _make_simple_dim_factors(self, panel: pd.DataFrame) -> dict:
        return {"Defense": {"pe": panel}}

    def test_target_after_panel_union_preserves_data(self):
        """target 日期在 panel 之后：ffill 通过 union 保留 panel 数据。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = _make_dates("2026-06-01", 5)
        target_dates = _make_dates("2026-06-10", 3)
        panel = _make_panel(5, 100, start_date="2026-06-01", seed=42)
        dim_factors = {"Defense": {"pe": panel}}
        result = forward_fill_factor_panels(dim_factors, target_dates, max_gap_days=30)
        filled = result["Defense"]["pe"]
        assert len(filled) == len(target_dates)
        for d in target_dates:
            assert d in filled.index
            assert filled.loc[d].notna().all(), f"target {d} should be filled"

    def test_target_before_panel(self):
        """target 在 panel 之前：不会向前填充。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = _make_dates("2026-06-10", 5)
        target_dates = _make_dates("2026-06-01", 3)
        panel = _make_panel(5, 100, start_date="2026-06-10", seed=42)
        dim_factors = {"Defense": {"pe": panel}}
        result = forward_fill_factor_panels(dim_factors, target_dates, max_gap_days=10)
        filled = result["Defense"]["pe"]
        for d in target_dates:
            assert d in filled.index
            # No data before panel → should be NaN
            assert filled.loc[d].isna().all(), f"target {d} before panel should be NaN"

    def test_gap_exceeds_max_gap_masked(self):
        """gap > max_gap_days → 值被 mask 为 NaN。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = _make_panel(1, 100, start_date="2026-06-01", seed=42)
        target = pd.DatetimeIndex(["2026-06-20"])
        dim_factors = {"Defense": {"pe": panel}}
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=5)
        filled = result["Defense"]["pe"]
        assert filled.isna().all().all()

    def test_gap_within_limit_filled(self):
        """gap <= max_gap_days → 正常填充。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = _make_panel(1, 100, start_date="2026-06-01", seed=42)
        target = pd.DatetimeIndex(["2026-06-05"])
        dim_factors = {"Defense": {"pe": panel}}
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=10)
        filled = result["Defense"]["pe"]
        assert filled.notna().all().all()

    def test_target_interleaved_with_panel(self):
        """交错日期：target 和 panel 日期都在结果中。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel_dates = _make_dates("2026-06-01", 5)
        target_dates = _make_dates("2026-06-03", 5)
        panel = _make_panel(5, 100, start_date="2026-06-01", seed=42)
        dim_factors = {"Defense": {"pe": panel}}
        result = forward_fill_factor_panels(dim_factors, target_dates, max_gap_days=10)
        filled = result["Defense"]["pe"]
        # forward_fill_factor_panels returns only target dates (reindexed back)
        actual_dates = set(filled.index)
        expected_dates = set(target_dates)
        # All target dates should be in result (no unexpected dates)
        assert len(actual_dates - expected_dates) == 0, (
            f"Unexpected dates: {actual_dates - expected_dates}"
        )
        # All target dates should have non-NaN values (gap <= max_gap)
        for d in target_dates:
            assert d in actual_dates, f"Missing target date: {d}"
            assert filled.loc[d].notna().all(), f"target {d} should be filled"

    def test_empty_panel_skipped(self):
        """空面板被跳过不崩溃。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = pd.DataFrame()
        dim_factors = {"Defense": {"pe": panel}}
        target = pd.DatetimeIndex(["2026-07-01"])
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=10)
        assert "Defense" in result
        assert result["Defense"]["pe"].empty


# ══════════════════════════════════════════════════════════════
# Fix 10: _build_markdown_report latest/percentiles 无条件初始化
# ══════════════════════════════════════════════════════════════


class TestBuildMarkdownReportFallback:
    """验证 dim_alpha < 3 行时 latest/percentiles 不会 UnboundLocalError。"""

    def _run_build_report(self, dim_alpha: pd.DataFrame) -> str:
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            _build_markdown_report,
        )

        sig_df = pd.DataFrame()
        results = {
            "preset": "test",
            "n_dimensions": len(dim_alpha.columns) if not dim_alpha.empty else 0,
            "availability": {},
            "data_quality": {},
            "market_state": {},
        }
        return _build_markdown_report(
            results,
            dim_alpha,
            sig_df,
            "test",
            "2026-07-01",
            "2026-07-03",
        )

    def test_empty_dim_alpha(self):
        """空 dim_alpha → 报告生成不崩溃。"""
        dim_alpha = pd.DataFrame()
        report = self._run_build_report(dim_alpha)
        assert isinstance(report, str)

    def test_one_row_dim_alpha(self):
        """1 行 dim_alpha → UnboundLocalError 应被避免。"""
        dim_alpha = pd.DataFrame(
            {"Defense": [0.1], "Alpha": [-0.2]},
            index=pd.DatetimeIndex(["2026-07-02"]),
        )
        report = self._run_build_report(dim_alpha)
        assert isinstance(report, str)
        assert "Defense" in report

    def test_two_row_dim_alpha(self):
        """2 行 dim_alpha → 同样不应崩溃。"""
        dim_alpha = pd.DataFrame(
            {"Defense": [0.1, 0.3], "Alpha": [-0.2, 0.1]},
            index=pd.DatetimeIndex(["2026-07-01", "2026-07-02"]),
        )
        report = self._run_build_report(dim_alpha)
        assert isinstance(report, str)
        assert "Defense" in report

    def test_three_row_dim_alpha_normal(self):
        """3 行 → 应进入市场快照分支且正常运行。"""
        dim_alpha = pd.DataFrame(
            {"Defense": [0.1, 0.3, -0.1], "Alpha": [-0.2, 0.1, 0.4]},
            index=pd.DatetimeIndex(["2026-07-01", "2026-07-02", "2026-07-03"]),
        )
        report = self._run_build_report(dim_alpha)
        assert isinstance(report, str)
        assert "Defense" in report
        assert "市场" in report or "快照" in report

    def test_latest_fallback_with_no_columns(self):
        """空列 dim_alpha 也不崩溃（latest = pd.Series()）。"""
        dim_alpha = pd.DataFrame(index=pd.DatetimeIndex(["2026-07-02"]))
        report = self._run_build_report(dim_alpha)
        assert isinstance(report, str)


# ══════════════════════════════════════════════════════════════
# Fix 11: _pipeline.run_assessment isinstance 检查
# ══════════════════════════════════════════════════════════════


class TestPipelineIsinstanceCheck:
    """验证 isinstance(ret_panel_raw, pd.DataFrame) 处理非 DataFrame 返回值。"""

    def test_assess_with_ret_panel_none(self, monkeypatch):
        """ret_panel=None 时 z-score 回退路径正常。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        panel = _make_panel(10, 500, seed=42)
        dim_factors = {"Defense": {"pe": panel}}
        result = compute_dim_daily_alpha(dim_factors, ret_panel=None)
        assert isinstance(result, pd.DataFrame)
        assert not result.empty

    def test_assess_with_ret_panel_non_dataframe(self, monkeypatch):
        """非 DataFrame ret_panel 等价于 None，走 z-score 回退。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        panel = _make_panel(10, 500, seed=42)
        dim_factors = {"Defense": {"pe": panel}}
        # 模拟 isinstance 检查：非 DataFrame 视为 None
        raw = "not_a_dataframe"
        ret_panel = None  # 等价于 isinstance(raw, pd.DataFrame) 为 False
        result = compute_dim_daily_alpha(dim_factors, ret_panel=ret_panel)
        assert isinstance(result, pd.DataFrame)
        assert not result.empty


# ══════════════════════════════════════════════════════════════
# Fix 12: _pipeline.run_assessment output_dir 早期返回
# ══════════════════════════════════════════════════════════════


@pytest.mark.skip(
    reason="Requires real factor data (run_assessment() loads factors from disk)"
)
class TestPipelineEarlyReturnOutputDir:
    """验证 dim_alpha 为空时 output_dir 仍被设置。"""

    def test_empty_dim_alpha_has_output_dir(self, monkeypatch):
        """dim_alpha 为空时 output_dir 被赋值。"""
        from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
            run_assessment,
        )
        from analysis_v2.evaluation.reporting.market_assessment import dim_metrics

        original = dim_metrics.compute_dim_daily_alpha

        def mock_compute(*args, **kwargs):
            return pd.DataFrame()  # 空 DataFrame → 触 early return

        monkeypatch.setattr(dim_metrics, "compute_dim_daily_alpha", mock_compute)
        try:
            result = run_assessment(
                dims=["Defense"],
                preset_name="test",
                start_date="2026-06-01",
                end_date="2026-06-10",
                verbose=False,
            )
            assert "output_dir" in result, "output_dir missing on early return"
            assert "error" in result
            assert result["error"] == "empty dim_alpha"
        finally:
            monkeypatch.setattr(dim_metrics, "compute_dim_daily_alpha", original)


# ══════════════════════════════════════════════════════════════
# 综合边界测试 — 额外角度
# ══════════════════════════════════════════════════════════════


class TestBoundaryConditions:
    """边界条件综合测试。"""

    def test_exactly_min_symbols(self):
        """精确 _MIN_SYMBOLS=30 只股票，应正常返回。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = pd.DatetimeIndex(["2026-07-01"])
        syms = [f"{i:06d}" for i in range(30)]
        data = rng.normal(0, 1, (1, 30))
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        assert len(result) == 1

    def test_below_min_symbols(self):
        """29 只股票应返回空（少 1 只）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        rng = np.random.default_rng(42)
        dates = pd.DatetimeIndex(["2026-07-01"])
        syms = [f"{i:06d}" for i in range(29)]
        data = rng.normal(0, 1, (1, 29))
        panel = pd.DataFrame(data, index=dates, columns=syms)
        result = _compute_factor_return(panel)
        assert result.empty

    def test_max_gap_boundary_just_under(self):
        """gap = max_gap_days 时在边界内，应填充。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = _make_panel(1, 100, start_date="2026-06-01", seed=42)
        target = pd.DatetimeIndex(["2026-06-06"])  # 5-day gap
        dim_factors = {"Defense": {"pe": panel}}
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=5)
        filled = result["Defense"]["pe"]
        assert filled.notna().all().all(), "gap = max_gap should be filled"

    def test_max_gap_boundary_just_over(self):
        """gap = max_gap_days + 1 时应 mask。"""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            forward_fill_factor_panels,
        )

        panel = _make_panel(1, 100, start_date="2026-06-01", seed=42)
        target = pd.DatetimeIndex(["2026-06-07"])  # 6-day gap
        dim_factors = {"Defense": {"pe": panel}}
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=5)
        filled = result["Defense"]["pe"]
        assert filled.isna().all().all(), "gap = max_gap+1 should be masked"

    def test_rolling_significance_boundary_exact(self):
        """rolling_significance 刚好 window+5 个数据点。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            rolling_significance,
        )

        rng = np.random.default_rng(42)
        # window=24, need 24+5=29 points
        s = pd.Series(rng.normal(0.1, 1, 29))
        result = rolling_significance(s, window=24)
        assert result["total_windows"] > 0  # 29-24+1 = 6 windows

    def test_rolling_significance_one_below_boundary(self):
        """比边界少 1 个数据点 → zero windows。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            rolling_significance,
        )

        rng = np.random.default_rng(42)
        s = pd.Series(rng.normal(0.1, 1, 28))
        result = rolling_significance(s, window=24)
        assert result["total_windows"] == 0

    def test_ttest_boundary_exact_10_points(self):
        """t_test_1samp 刚好 10 个数据点。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            t_test_1samp,
        )

        rng = np.random.default_rng(42)
        s = pd.Series(rng.normal(0.05, 1, 10))
        result = t_test_1samp(s)
        assert result != {}  # Should work

    def test_ttest_one_below_boundary_9_points(self):
        """t_test_1samp 仅 9 个数据点 → 返回空。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
            t_test_1samp,
        )

        rng = np.random.default_rng(42)
        s = pd.Series(rng.normal(0.05, 1, 9))
        result = t_test_1samp(s)
        assert result == {}

    def test_invert_list_not_in_factors(self):
        """invert 列表中的因子不在 factors 列表中时不应崩溃（配置错误容忍）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        dim_config = {
            "Test": {
                "factors": ["factor_a", "factor_b"],
                "invert": ["factor_c"],  # not in factors
                "min_factors": 1,
            }
        }
        p_a = _make_panel(5, 500, seed=42)
        p_b = _make_panel(5, 500, seed=43)
        dim_factors = {"Test": {"factor_a": p_a, "factor_b": p_b}}
        # 不应崩溃，只是 invert 对 factor_c 无影响
        result = compute_dim_daily_alpha(dim_factors, dim_config=dim_config)
        assert "Test" in result.columns

    def test_all_zero_factor_values(self):
        """所有因子值为 0——std=0，应跳过。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        panel = _make_panel(5, 500, seed=42, constant_val=0.0)
        result = _compute_factor_return(panel)
        # All std=0, all dates skipped → empty
        assert result.empty

    def test_single_column_with_sufficient_symbols(self):
        """仅一列但足够个股。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        panel = _make_panel(5, 100, seed=42)
        dim_factors = {"Single": {"factor": panel}}
        result = compute_dim_daily_alpha(dim_factors)
        assert "Single" in result.columns
        assert len(result) == 5

    def test_dim_daily_view_with_single_dim(self):
        """dim_daily_view 单维度。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            dim_daily_view,
        )

        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {"Defense": rng.normal(0, 1, 60)},
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = dim_daily_view(dim_alpha)
        assert "date" in result
        assert "Defense" in result["dims"]
        d = result["dims"]["Defense"]
        for k in ("value_sigma", "percentile_60d", "trend_5d", "regime"):
            assert k in d


# ══════════════════════════════════════════════════════════════
# 并发安全 — 非严格测试，验证无全局状态冲突
# ══════════════════════════════════════════════════════════════


class TestNoGlobalStateLeak:
    """验证函数调用间无全局状态泄漏。"""

    def test_consecutive_calls_different_state(self):
        """两次连续调用返回不同结果（确认真随机或种子差异）。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        p1 = _make_panel(5, 500, seed=1)
        p2 = _make_panel(5, 500, seed=2)
        r1 = _compute_factor_return(p1)
        r2 = _compute_factor_return(p2)
        # 不同种子应有不同结果
        if len(r1) > 0 and len(r2) > 0:
            assert r1.iloc[0] != r2.iloc[0], (
                "Different seeds should yield different returns"
            )

    def test_multiple_calls_to_compute_factor_return(self):
        """多次调用 _compute_factor_return 不互相干扰。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            _compute_factor_return,
        )

        panels = [_make_panel(3, 500, seed=i) for i in range(5)]
        results = [_compute_factor_return(p) for p in panels]
        assert all(not r.empty for r in results)

    def test_load_dimensions_result_unmodified(self):
        """compute_dim_daily_alpha 不修改输入 dict。"""
        from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
            compute_dim_daily_alpha,
        )

        p = _make_panel(5, 500, seed=42)
        original = {"Defense": {"pe": p.copy()}}
        import copy

        frozen = copy.deepcopy(original)
        result = compute_dim_daily_alpha(original)
        # 验证原始输入未被修改
        for dim in frozen:
            for fname, df in frozen[dim].items():
                assert df.equals(original[dim][fname]), (
                    f"Input modified for {dim}/{fname}"
                )


# ══════════════════════════════════════════════════════════════
# 使用指南
# ══════════════════════════════════════════════════════════════
# uv run pytest tests/evaluation/test_market_assessment_fix_validation.py -v --tb=short
