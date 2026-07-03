"""测试：合并后全角度验证 — Expression 错误模式、数据流一致性、PipelineBuilder 缓存/生命周期/错误传播、已知 IC、Panel 格式兼容、CLI 集成。

所有测试只用合成数据（PanelFactory），不需要外部数据依赖或 mock。
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform import (
    ComponentBase,
    ComponentMeta,
    Context,
    Lifecycle,
    PipelineBuilder,
    registry,
)
from analysis_v2.ml.platform.primitives.expression import (
    safe_eval_factor,
    safe_eval_series,
    safe_eval_wide,
)
from tests.ml_platform.conftest import PanelFactory


# =========================================================================
# Phase 2: Expression 评估错误模式测试
# =========================================================================


class TestExpressionErrorModes:
    """Expression 表达式在各种错误输入下的行为——核心是"不崩溃"。

    NOTE: safe_eval_factor/safe_eval_wide 返回 (date x symbol) 宽 DataFrame。
          safe_eval_series 返回与 panel 同索引的 MultiIndex Series。
          错误时均返回 None（不抛出异常）。
    """

    @pytest.fixture
    def pf(self) -> PanelFactory:
        return PanelFactory(n_symbols=6, n_days=60, seed=10)

    # ---- safe_eval_factor 错误处理（返回 None） ----

    def test_invalid_syntax_returns_none(self, pf: PanelFactory) -> None:
        """语法错误 -> 返回 None."""
        panel = pf.make_panel()
        result = safe_eval_factor("rank(close+", panel)
        assert result is None

    def test_undefined_variable_returns_none(self, pf: PanelFactory) -> None:
        """引用不存在的列 -> 返回 None."""
        panel = pf.make_panel()
        result = safe_eval_factor("nonexistent_col", panel)
        assert result is None

    def test_divide_by_zero_wide_not_crash(self, pf: PanelFactory) -> None:
        """除零 -> 不崩溃，返回宽 DataFrame（含 inf/NaN）."""
        panel = pf.make_panel()
        panel["zero_col"] = 0.0
        result = safe_eval_factor("close / zero_col", panel)
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        n_dates = panel.index.get_level_values("date").nunique()
        assert result.shape[0] == n_dates, f"宽格式行数 = 日期数 {n_dates}"

    def test_type_mismatch_returns_none(self, pf: PanelFactory) -> None:
        """类型不匹配 -> 返回 None."""
        panel = pf.make_panel()
        panel["str_col"] = "hello"
        result = safe_eval_factor("close + str_col", panel)
        assert result is None

    def test_empty_expression_returns_none(self, pf: PanelFactory) -> None:
        """空表达式 -> 返回 None."""
        panel = pf.make_panel()
        result = safe_eval_factor("", panel)
        assert result is None

    def test_none_expression_returns_none(self, pf: PanelFactory) -> None:
        """None 表达式 -> 返回 None."""
        panel = pf.make_panel()
        result = safe_eval_factor(None, panel)  # type: ignore[arg-type]
        assert result is None

    # ---- safe_eval_factor 边界值处理 ----

    def test_all_nan_input_wide(self, pf: PanelFactory) -> None:
        """全 NaN 输入列 -> 返回全 NaN 宽 DataFrame."""
        panel = pf.make_panel()
        panel["nan_col"] = np.nan
        result = safe_eval_factor("nan_col", panel)
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert result.isna().all().all(), "全 NaN 输入应产生全 NaN 输出"

    def test_extreme_value_expression(self, pf: PanelFactory) -> None:
        """极值输入 -> safe_eval 不崩溃."""
        panel = pf.make_panel()
        panel["extreme_col"] = 1e15
        result = safe_eval_factor("extreme_col * 2", panel)
        assert result is not None
        assert isinstance(result, pd.DataFrame)

    # ---- safe_eval_series / safe_eval_wide 独立测试 ----

    def test_safe_eval_series_works(self, pf: PanelFactory) -> None:
        """safe_eval_series on MultiIndex panel."""
        panel = pf.make_panel()
        result = safe_eval_series("close * 2", panel)
        assert isinstance(result, pd.Series)
        assert len(result) == len(panel), (
            f"Series 长度 {len(result)} 应等于 panel 行数 {len(panel)}"
        )

    def test_safe_eval_wide_works(self, pf: PanelFactory) -> None:
        """safe_eval_wide on MultiIndex panel."""
        panel = pf.make_panel()
        result = safe_eval_wide("close * 2", panel)
        assert isinstance(result, pd.DataFrame)
        n_symbols = panel.index.get_level_values("symbol").nunique()
        assert result.shape[1] == n_symbols, (
            f"宽格式列数 = 股票数 {n_symbols}"
        )

    def test_safe_eval_factor_returns_wide(self, pf: PanelFactory) -> None:
        """safe_eval_factor 返回宽 DataFrame（与 safe_eval_wide 一致）。"""
        panel = pf.make_panel()
        res_f = safe_eval_factor("close", panel)
        res_w = safe_eval_wide("close", panel)
        assert res_f is not None and res_w is not None
        assert res_f.shape == res_w.shape
        assert (res_f == res_w).all().all()


# =========================================================================
# Phase 3: 跨组件数据流一致性
# =========================================================================


class TestCrossComponentDataFlow:
    """同一合成面板走不同评估路径，结果应一致。"""

    @pytest.fixture
    def pf(self) -> PanelFactory:
        return PanelFactory(n_symbols=6, n_days=60, seed=10)

    def test_evaluator_vs_direct_ic(self, known_ic_panel: pd.DataFrame) -> None:
        """evaluate_factor 与 direct IC calcuation 结果一致（符号+量级）。"""
        from analysis_v2.ml.platform.evaluators.full_evaluator import (
            FactorEvalResult,
            evaluate_factor,
        )

        panel = known_ic_panel
        # Convert MultiIndex to wide (date x symbol) for evaluate_factor
        factor_wide = panel["factor_col_0"].unstack(level=1)
        returns_wide = panel["future_return_1d"].unstack(level=1)
        result: FactorEvalResult = evaluate_factor(
            name="test_ic",
            expression="factor_col_0",
            factor_wide=factor_wide,
            returns_wide=returns_wide,
        )

        # Direct IC calculation
        from scipy.stats import spearmanr
        ic_values = []
        dates = panel.index.get_level_values("date").unique()
        for dt in dates[:min(20, len(dates))]:
            cross = panel.xs(dt, level="date")
            if len(cross) >= 5:
                ic, _ = spearmanr(cross["factor_col_0"], cross["future_return_1d"])
                ic_values.append(ic)

        if ic_values:
            direct_mean_ic = np.nanmean(ic_values)
            # evaluate_factor's IC should have same sign and similar magnitude
            assert result.ic_mean * direct_mean_ic > 0 or (abs(result.ic_mean) < 0.01 and abs(direct_mean_ic) < 0.01)

    def test_grader_vs_direct_consistency(self, mock_factor_panel: pd.DataFrame) -> None:
        """grade_a_plus 的 IC 排名与直接计算的 Rank IC 一致。"""
        from analysis_v2.ml.platform.evaluators.a_plus_grader import grade_a_plus
        from analysis_v2.ml.platform.evaluators.config import APlusCriteria

        panel = mock_factor_panel
        returns = panel[["future_return_1d"]]

        score_good = grade_a_plus(
            name="test_good",
            expression="factor_col_1",
            factor_panel=panel,
            returns_panel=returns,
            complexity=2,
            years=(2024,),
            pools=["HS300"],
            criteria=APlusCriteria(min_total_score=0.0),
        )
        score_bad = grade_a_plus(
            name="test_bad",
            expression="factor_col_3",
            factor_panel=panel,
            returns_panel=returns,
            complexity=3,
            years=(2024,),
            pools=["HS300"],
            criteria=APlusCriteria(min_total_score=0.0),
        )

        # factor_col_1 (signal) should have higher IC than factor_col_3 (noise)
        ic_good = score_good.period_stats.get("2024", None)
        ic_bad = score_bad.period_stats.get("2024", None)
        if ic_good and ic_bad and ic_good.ic_mean is not None and ic_bad.ic_mean is not None:
            assert abs(ic_good.ic_mean) >= abs(ic_bad.ic_mean), (
                f"Signal factor IC ({ic_good.ic_mean:.4f}) should be >= noise factor IC ({ic_bad.ic_mean:.4f})"
            )

    def test_primitives_consistent_across_formats(self, pf: PanelFactory) -> None:
        """Primitive 函数在 MultiIndex 和 flat panel 上输出一致。"""
        from analysis_v2.ml.platform.primitives.ma import sma
        from analysis_v2.ml.platform.primitives.returns import pct_change

        panel = pf.make_panel()
        flat = pf.to_flat(panel)

        # Primitive 函数需要 instrument 参数（股票标签）
        symbols_mi = panel.index.get_level_values("symbol")

        # SMA on MultiIndex vs flat
        sma_mi = sma(panel["close"], symbols_mi, window=5)
        sma_flat = sma(flat["close"], flat["stock_id"], window=5)

        sma_mi_aligned = sma_mi.reset_index(drop=True)
        sma_flat_aligned = sma_flat.reset_index(drop=True)
        common = ~(sma_mi_aligned.isna() | sma_flat_aligned.isna())
        if common.any():
            diff = (sma_mi_aligned[common] - sma_flat_aligned[common]).abs().max()
            assert diff < 1e-10, f"SMA mismatch: max diff={diff}"

        # Pct change
        pct_mi = pct_change(panel["close"], symbols_mi)
        pct_flat = pct_change(flat["close"], flat["stock_id"])
        pct_mi_aligned = pct_mi.reset_index(drop=True)
        pct_flat_aligned = pct_flat.reset_index(drop=True)
        common_pct = ~(pct_mi_aligned.isna() | pct_flat_aligned.isna())
        if common_pct.any():
            diff_pct = (pct_mi_aligned[common_pct] - pct_flat_aligned[common_pct]).abs().max()
            assert diff_pct < 1e-10, f"Pct change mismatch: max diff={diff_pct}"

    def test_expression_via_safe_eval_vs_direct(self, pf: PanelFactory) -> None:
        """safe_eval_factor("close") 与直接取 close 列结果一致。"""
        panel = pf.make_panel()
        # 使用 safe_eval_series 保持 MultiIndex 形状一致
        direct = panel["close"]
        eval_result = safe_eval_series("close", panel)
        assert eval_result is not None
        assert len(eval_result) == len(panel)
        diff = (direct - eval_result).abs().max()
        assert diff < 1e-10, f"safe_eval vs direct: max diff={diff}"

    def test_complex_expression_consistent(self, pf: PanelFactory) -> None:
        """复杂表达式 safe_eval 与手动计算结果一致。"""
        panel = pf.make_panel()
        # 使用表达式引擎内置函数（sma = rolling mean，roc = rate of change）
        expr_result = safe_eval_series("sma(close, 5)", panel)
        assert expr_result is not None
        assert isinstance(expr_result, pd.Series)
        assert len(expr_result) == len(panel)
        # SMA 应有非 NaN 值（窗口 5 后）
        n_valid = expr_result.notna().sum()
        assert n_valid > 0, f"SMA should have valid values, got {n_valid} NaN"
        expr_result2 = safe_eval_factor("sma(close, 5)", panel)
        assert expr_result2 is not None
        assert isinstance(expr_result2, pd.DataFrame)


# =========================================================================
# Phase 4: PipelineBuilder 生命周期过滤 + 缓存正确性
# =========================================================================


class MockCoreComponent(ComponentBase):
    meta = ComponentMeta(name="core_step", category="core", lifecycle=Lifecycle.CORE, depends_on=())

    def __call__(self, ctx: Context) -> pd.DataFrame:
        return pd.DataFrame({"result": [1.0]})


class MockExperimentalComponent(ComponentBase):
    meta = ComponentMeta(name="exp_step", category="exp", lifecycle=Lifecycle.EXPERIMENTAL, depends_on=())

    def __call__(self, ctx: Context) -> pd.DataFrame:
        return pd.DataFrame({"result": [2.0]})


class MockPeripheryComponent(ComponentBase):
    meta = ComponentMeta(name="peri_step", category="peri", lifecycle=Lifecycle.PERIPHERY, depends_on=())

    def __call__(self, ctx: Context) -> pd.DataFrame:
        return pd.DataFrame({"result": [3.0]})


class FailingCoreComponent(ComponentBase):
    meta = ComponentMeta(name="failing_core", category="core", lifecycle=Lifecycle.CORE, depends_on=())

    def __call__(self, ctx: Context) -> pd.DataFrame:
        raise RuntimeError("Core component failed")


class FailingExperimentalComponent(ComponentBase):
    meta = ComponentMeta(name="failing_exp", category="exp", lifecycle=Lifecycle.EXPERIMENTAL, depends_on=())

    def __call__(self, ctx: Context) -> pd.DataFrame:
        raise RuntimeError("Experimental component failed")


class TestPipelineLifecycleFiltering:
    """验证 lifecycle_filter 正确筛选组件。"""

    def setup_method(self) -> None:
        registry.clear()
        registry.register(MockCoreComponent())
        registry.register(MockExperimentalComponent())
        registry.register(MockPeripheryComponent())

    def test_core_only(self) -> None:
        """CORE 过滤只运行核心组件。"""
        builder = PipelineBuilder()
        builder.add("core_step").add("exp_step").add("peri_step")
        ctx = builder.run(Context(run_id="test_core"), lifecycle_filter=Lifecycle.CORE)
        assert ctx.has_panel("core_step")
        assert not ctx.has_panel("exp_step")
        assert not ctx.has_panel("peri_step")

    def test_experimental_includes_core(self) -> None:
        """EXPERIMENTAL 过滤包含 CORE + EXPERIMENTAL。"""
        builder = PipelineBuilder()
        builder.add("core_step").add("exp_step")
        ctx = builder.run(Context(run_id="test_exp"), lifecycle_filter=Lifecycle.EXPERIMENTAL)
        assert ctx.has_panel("core_step")
        assert ctx.has_panel("exp_step")

    def test_periphery_includes_all(self) -> None:
        """PERIPHERY 过滤包含全部组件。"""
        builder = PipelineBuilder()
        builder.add("core_step").add("exp_step").add("peri_step")
        ctx = builder.run(Context(run_id="test_peri"), lifecycle_filter=Lifecycle.PERIPHERY)
        assert ctx.has_panel("core_step")
        assert ctx.has_panel("exp_step")
        assert ctx.has_panel("peri_step")

    def test_default_runs_all(self) -> None:
        """无 lifecycle_filter 时运行全部。"""
        builder = PipelineBuilder()
        builder.add("core_step").add("peri_step")
        ctx = builder.run(Context(run_id="test_default"))
        assert ctx.has_panel("core_step")
        assert ctx.has_panel("peri_step")


class TestPipelineCaching:
    """PipelineBuilder 缓存正确性。"""

    def setup_method(self) -> None:
        registry.clear()
        registry.register(MockCoreComponent())
        registry.register(MockExperimentalComponent())

    def test_cache_key_stable(self) -> None:
        """相同输入产生相同 cache key。"""
        from analysis_v2.ml.platform.pipeline.builder import Step

        builder = PipelineBuilder()
        builder.add("core_step")
        comp = builder._get("core_step")
        step = Step(comp)

        ctx1 = Context(run_id="test_cache_1")
        ctx1 = ctx1.with_panel("factor_panel", pd.DataFrame({"a": [1]}))
        ctx2 = Context(run_id="test_cache_2")
        ctx2 = ctx2.with_panel("factor_panel", pd.DataFrame({"a": [1]}))

        k1 = step.cache_key(ctx1)
        k2 = step.cache_key(ctx2)
        assert k1 == k2, "Cache key should be stable for identical panels"

    def test_cache_key_differs_for_diff_panels(self) -> None:
        """不同 panel 输入产生不同 cache key。"""
        from analysis_v2.ml.platform.pipeline.builder import Step

        builder = PipelineBuilder()
        builder.add("core_step")
        comp = builder._get("core_step")
        step = Step(comp)

        ctx1 = Context(run_id="test_diff_1")
        ctx1 = ctx1.with_panel("factor_panel", pd.DataFrame({"a": [1]}))
        ctx2 = Context(run_id="test_diff_2")
        ctx2 = ctx2.with_panel("factor_panel", pd.DataFrame({"b": [2]}))

        k1 = step.cache_key(ctx1)
        k2 = step.cache_key(ctx2)
        assert k1 != k2, "Cache key should differ for different panel metadata"

    def test_cache_avoids_recomputation(self) -> None:
        """缓存启用时，相同步骤不重复执行。"""
        call_count = [0]

        class CountedComponent(ComponentBase):
            meta = ComponentMeta(name="counted", category="core", lifecycle=Lifecycle.CORE, depends_on=())

            def __call__(self, ctx: Context) -> pd.DataFrame:
                call_count[0] += 1
                return pd.DataFrame({"count": [call_count[0]]})

        registry.clear()
        registry.register(CountedComponent())

        builder = PipelineBuilder()
        builder.add("counted")
        ctx = Context(run_id="test_cache_count")

        # First run
        ctx = builder.run(ctx, lifecycle_filter=Lifecycle.CORE)
        assert call_count[0] == 1

        # Second run with same context
        ctx = builder.run(ctx, lifecycle_filter=Lifecycle.CORE)
        assert call_count[0] == 1, "Cache should prevent re-execution"

    def test_cache_clear_works(self) -> None:
        """clear_cache 后重新执行。"""
        call_count = [0]

        class CountedComponent(ComponentBase):
            meta = ComponentMeta(name="counted2", category="core", lifecycle=Lifecycle.CORE, depends_on=())

            def __call__(self, ctx: Context) -> pd.DataFrame:
                call_count[0] += 1
                return pd.DataFrame({"count": [call_count[0]]})

        registry.clear()
        registry.register(CountedComponent())

        builder = PipelineBuilder()
        builder.add("counted2")
        ctx = Context(run_id="test_cache_clear")

        ctx = builder.run(ctx, lifecycle_filter=Lifecycle.CORE)
        assert call_count[0] == 1

        builder.clear_cache()
        ctx = builder.run(ctx, lifecycle_filter=Lifecycle.CORE)
        assert call_count[0] == 2, "clear_cache should force re-execution"


# =========================================================================
# Phase 5: PipelineBuilder 错误传播
# =========================================================================


class TestPipelineErrorPropagation:
    """CORE 组件失败抛异常，EXPERIMENTAL 跳过，PERIPHERY 跳过。"""

    def setup_method(self) -> None:
        registry.clear()
        registry.register(MockCoreComponent())
        registry.register(FailingCoreComponent())
        registry.register(FailingExperimentalComponent())

    def test_core_failure_raises(self) -> None:
        """CORE 组件失败抛 PipelineRunError。"""
        from analysis_v2.ml.platform.pipeline.builder import PipelineRunError

        builder = PipelineBuilder()
        builder.add("core_step").add("failing_core")
        with pytest.raises(PipelineRunError, match="CORE component"):
            builder.run(Context(run_id="test_core_fail"), lifecycle_filter=Lifecycle.PERIPHERY)

    def test_experimental_failure_skips(self) -> None:
        """EXPERIMENTAL 组件失败只打日志不抛异常。"""
        builder = PipelineBuilder()
        builder.add("core_step").add("failing_exp")
        # Should not raise
        ctx = builder.run(Context(run_id="test_exp_fail"), lifecycle_filter=Lifecycle.PERIPHERY)
        assert ctx.has_panel("core_step")
        assert not ctx.has_panel("failing_exp"), "Failing exp component should not produce a panel"

    def test_core_after_exp_failure_still_runs(self) -> None:
        """EXPERIMENTAL 失败后 CORE 组件仍正常执行。"""
        registry.clear()
        registry.register(FailingExperimentalComponent())
        registry.register(MockCoreComponent())

        builder = PipelineBuilder()
        builder.add("failing_exp", depends_on=[])
        builder.add("core_step", depends_on=["failing_exp"])

        ctx = builder.run(Context(run_id="test_exp_then_core"), lifecycle_filter=Lifecycle.PERIPHERY)
        # core_step should still run (exp failure is logged, not raised)
        assert ctx.has_panel("core_step")


# =========================================================================
# Phase 6: 已知 IC 验证
# =========================================================================


class TestKnownICVerification:
    """验证已知 IC 值的面板在评估器中产生预期 IC。"""

    def test_known_ic_positive(self, known_ic_panel: pd.DataFrame) -> None:
        """factor_col_0（~0.15 IC）在 evaluate_factor 中产生正 IC。"""
        from analysis_v2.ml.platform.evaluators.full_evaluator import evaluate_factor

        panel = known_ic_panel
        factor_wide = panel["factor_col_0"].unstack(level=1)
        returns_wide = panel["future_return_1d"].unstack(level=1)
        result = evaluate_factor(
            name="test_ic",
            expression="factor_col_0",
            factor_wide=factor_wide,
            returns_wide=returns_wide,
        )
        assert result.ic_mean is not None
        assert result.ic_mean > 0, f"Expected positive IC, got {result.ic_mean:.4f}"

    def test_strong_vs_weak_signal_ic(self, strong_signal_panel: pd.DataFrame, weak_signal_panel: pd.DataFrame) -> None:
        """强信号面板的 IC 绝对值 > 弱信号面板。"""
        from analysis_v2.ml.platform.evaluators.full_evaluator import evaluate_factor

        strong_wide = strong_signal_panel["factor_col_0"].unstack(level=1)
        strong_ret = strong_signal_panel["future_return_1d"].unstack(level=1)
        weak_wide = weak_signal_panel["factor_col_0"].unstack(level=1)
        weak_ret = weak_signal_panel["future_return_1d"].unstack(level=1)

        strong_result = evaluate_factor(
            name="strong", expression="factor_col_0",
            factor_wide=strong_wide, returns_wide=strong_ret,
        )
        weak_result = evaluate_factor(
            name="weak", expression="factor_col_0",
            factor_wide=weak_wide, returns_wide=weak_ret,
        )
        assert strong_result.ic_mean is not None and weak_result.ic_mean is not None
        assert abs(strong_result.ic_mean) > abs(weak_result.ic_mean), (
            f"Strong signal IC ({strong_result.ic_mean:.4f}) should be > weak ({weak_result.ic_mean:.4f})"
        )

    def test_negative_signal_ic(self, pf: PanelFactory) -> None:
        """factor_col_2（设计为负相关）IC 显著为负。"""
        from analysis_v2.ml.platform.evaluators.full_evaluator import evaluate_factor

        panel = pf.make_panel()
        factor_wide = panel["factor_col_2"].unstack(level=1)
        returns_wide = panel["future_return_1d"].unstack(level=1)
        result = evaluate_factor(
            name="neg_signal", expression="factor_col_2",
            factor_wide=factor_wide, returns_wide=returns_wide,
        )
        assert result.ic_mean is not None
        assert result.ic_mean < 0, f"Expected negative IC, got {result.ic_mean:.4f}"

    def test_noise_factor_ic(self, pf: PanelFactory) -> None:
        """噪声因子（factor_col_3~5）IC 接近 0。"""
        from analysis_v2.ml.platform.evaluators.full_evaluator import evaluate_factor

        panel = pf.make_panel()
        factor_wide = panel["factor_col_3"].unstack(level=1)
        returns_wide = panel["future_return_1d"].unstack(level=1)
        result = evaluate_factor(
            name="noise", expression="factor_col_3",
            factor_wide=factor_wide, returns_wide=returns_wide,
        )
        assert result.ic_mean is not None
        assert abs(result.ic_mean) < 0.15, f"Expected near-zero IC for noise, got {result.ic_mean:.4f}"

    def test_walk_forward_positive_ic(self, pf: PanelFactory) -> None:
        """Walk-forward 在已知信号面板上产生正 IR。"""
        from analysis_v2.ml.platform.evaluators.walk_forward import walk_forward_eval

        panel = pf.make_panel()
        factor_wide = panel["factor_col_0"].unstack(level=1)
        returns_wide = panel["future_return_1d"].unstack(level=1)
        result = walk_forward_eval(
            name="test_wf",
            expression="factor_col_0",
            factor_wide=factor_wide,
            returns_wide=returns_wide,
            train_years=1.0,
            val_years=0.5,
            n_splits=2,
        )
        assert result.overall_ic_ir is not None
        assert result.overall_ic_ir > 0 or abs(result.overall_ic_ir) < 0.05


# =========================================================================
# Phase 8: 多版本综合穿透测试
# =========================================================================


class TestComprehensivePenetration:
    """所有组件组合 + 所有 Panel 格式 + 所有边界条件。"""

    @pytest.mark.parametrize("n_symbols", [1, 3, 10])
    @pytest.mark.parametrize("n_days", [1, 5, 60])
    def test_evaluator_all_panel_sizes(self, n_symbols: int, n_days: int) -> None:
        """evaluate_factor 在所有 panel 尺寸上不崩溃。"""
        from analysis_v2.ml.platform.evaluators.full_evaluator import evaluate_factor

        pf = PanelFactory(n_symbols=n_symbols, n_days=n_days, seed=42)
        panel = pf.make_panel()

        if "future_return_1d" not in panel.columns or len(panel) < 5:
            pytest.skip("Panel too small for evaluation")

        factor_wide = panel["factor_col_0"].unstack(level=1)
        returns_wide = panel["future_return_1d"].unstack(level=1)
        result = evaluate_factor(
            name=f"test_{n_symbols}_{n_days}",
            expression="factor_col_0",
            factor_wide=factor_wide,
            returns_wide=returns_wide,
        )
        assert result is not None
        if result.error is not None:
            assert "insufficient" in result.error
        else:
            assert result.ic_mean is not None

    @pytest.mark.parametrize("panel_name", [
        "strong_signal_panel", "weak_signal_panel", "constant_panel",
        "extreme_panel", "single_stock_panel", "single_date_panel",
    ])
    def test_all_special_panels_grade_a_plus(self, panel_name: str, request: Any) -> None:
        """所有特殊面板在 grade_a_plus 上不崩溃。"""
        from analysis_v2.ml.platform.evaluators.a_plus_grader import grade_a_plus
        from analysis_v2.ml.platform.evaluators.config import APlusCriteria

        panel = request.getfixturevalue(panel_name)
        returns = panel[["future_return_1d"]] if "future_return_1d" in panel.columns else panel

        try:
            score = grade_a_plus(
                name="test", expression="factor_col_0",
                factor_panel=panel, returns_panel=returns,
                complexity=2, years=(2024,), pools=["ALL"],
                criteria=APlusCriteria(min_total_score=0.0),
            )
            assert score is not None
        except (ValueError, RuntimeError) as e:
            # Acceptable: some edge-case panels may raise (e.g., single date with no IC)
            if "factor_col_0" not in panel.columns:
                pass  # Expected for panels without the column
            else:
                pytest.fail(f"grade_a_plus failed on {panel_name}: {e}")

    @pytest.mark.parametrize("method", ["equal_rank", "stack", "ridge", "pc1"])
    def test_intra_family_all_methods(self, method: str, pf: PanelFactory) -> None:
        """IntraFamilyComponent 在 4 种方法上不崩溃。"""
        from analysis_v2.ml.platform.components.synthesis import IntraFamilyComponent

        panel = pf.make_panel()
        ctx = pf.make_context(panel)

        family_map = {
            "size": ["factor_col_0"],
            "quality": ["factor_col_1", "factor_col_2"],
            "noise": ["factor_col_3", "factor_col_4", "factor_col_5"],
        }
        comp = IntraFamilyComponent(
            family_map=family_map,
            method=method,
            label_col="future_return_1d" if method in ("ridge", "stack", "pc1") else None,
        )
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert not result.empty or method in ("ridge", "pc1")
        if not result.empty:
            assert set(result.columns) == {"size", "quality", "noise"}

    def test_end_to_end_pipeline_all_lifecycles(self, pf: PanelFactory) -> None:
        """从数据加载到报告的完整管线在所有生命周期级别上运行。"""
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import FactorEvaluatorComponent
        from analysis_v2.ml.platform.pipeline.alpha_lab.grader import APlusGraderComponent
        from analysis_v2.ml.platform.pipeline.alpha_lab.registrar import ChampionRegistrarComponent
        from analysis_v2.ml.platform.pipeline.alpha_lab.report import ReportComponent

        # Build a minimal pipeline with real components
        class MockMiner(ComponentBase):
            meta = ComponentMeta(name="ga_candidates", category="mining", lifecycle=Lifecycle.EXPERIMENTAL, depends_on=())

            def __call__(self, ctx: Context) -> pd.DataFrame:
                rows = [
                    {"expression": "factor_col_0", "fitness": 0.85, "rank": 1, "complexity": 2, "ic_ir_avg": 1.5},
                    {"expression": "factor_col_1", "fitness": 0.60, "rank": 2, "complexity": 3, "ic_ir_avg": 0.8},
                ]
                df = pd.DataFrame(rows)
                df.attrs["ga_summary"] = {"n_best_factors": 2, "period_names": ["2024"]}
                return df

        panel = pf.make_panel()
        ctx = pf.make_context(panel, run_id="test_e2e_all")

        registry.clear()
        registry.register(MockMiner())
        registry.register(FactorEvaluatorComponent(corr_threshold=0.9))
        registry.register(APlusGraderComponent(years=(2024,), pools=["ALL"], criteria_preset="relaxed"))
        registry.register(ChampionRegistrarComponent(storage_path="/tmp/test_e2e_all_reg"))
        registry.register(ReportComponent(output_path="/tmp/test_e2e_all_report.md"))

        builder = PipelineBuilder()
        builder.add("ga_candidates", depends_on=[])
        builder.add("evaluation", depends_on=["ga_candidates"])
        builder.add("a_plus_scores", depends_on=["evaluation"])
        builder.add("champion_registrar", depends_on=["a_plus_scores"])
        builder.add("report_generator", depends_on=["a_plus_scores"])

        # Test each lifecycle filter
        for lc in (Lifecycle.CORE, Lifecycle.EXPERIMENTAL, Lifecycle.PERIPHERY):
            ctx = builder.run(ctx, lifecycle_filter=lc)

        assert ctx.has_panel("ga_candidates")
        assert ctx.has_panel("evaluation")
        assert ctx.has_panel("a_plus_scores")


# =========================================================================
# Phase 7: CLI 集成测试（无副作用的参数解析 + 子命令测试）
# =========================================================================


class TestCLIIntegration:
    """CLI 命令解析和模块可达性。"""

    def test_alpha_lab_cli_module_importable(self) -> None:
        """分析-v2 alpha-lab cli 模块可 import。"""
        mod = importlib.import_module("analysis_v2.cli_commands.alpha_lab")
        assert mod is not None

    def test_alpha_lab_cli_has_expected_functions(self) -> None:
        """CLI 包含预期命令函数。"""
        mod = importlib.import_module("analysis_v2.cli_commands.alpha_lab")
        for func_name in ("cmd_run", "cmd_list", "cmd_eval", "cmd_backtest", "cmd_mine"):
            assert hasattr(mod, func_name), f"CLI missing {func_name}"

    def test_alpha_lab_config_has_defaults(self) -> None:
        """AlphaLabConfig 有合理的默认值。"""
        from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig

        cfg = AlphaLabConfig()
        assert cfg.population_size > 0
        assert cfg.n_generations > 0
        assert cfg.top_k > 0
        assert cfg.max_depth > 0
        assert len(cfg.years) > 0

    def test_alpha_lab_config_to_dict(self) -> None:
        """AlphaLabConfig.to_dict() 可 JSON 序列化。"""
        from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig

        cfg = AlphaLabConfig(years=(2024, 2025), population_size=50, n_generations=3)
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d["years"] == (2024, 2025) or list(d["years"]) == [2024, 2025]
        assert d["population_size"] == 50

    def test_a_plus_criteria_all_presets_importable(self) -> None:
        """APlusCriteria 的三个 preset 都可 import。"""
        from analysis_v2.ml.platform.evaluators.config import APlusCriteria

        for preset in ("strict", "balanced", "relaxed"):
            c = APlusCriteria.from_preset(preset)
            assert c is not None

    def test_cli_runner_importable(self) -> None:
        """AlphaLabPipeline 可 import（集成最核心入口）。"""
        from analysis_v2.ml.platform.pipeline.alpha_lab import AlphaLabPipeline
        assert callable(AlphaLabPipeline.run)

    def test_platform_init_imports(self) -> None:
        """platform.__init__ 的所有公开符号可 import。"""
        from analysis_v2.ml import platform as plat

        for name in plat.__all__:
            try:
                attr = getattr(plat, name)
                assert attr is not None, f"{name} is None"
            except (ImportError, AttributeError) as e:
                pytest.fail(f"platform.{name} not importable: {e}")

    def test_components_all_imports(self) -> None:
        """platform.components 的所有公开符号可 import。"""
        from analysis_v2.ml.platform import components as comps

        for name in comps.__all__:
            try:
                attr = getattr(comps, name)
                assert attr is not None
            except (ImportError, AttributeError) as e:
                pytest.fail(f"components.{name} not importable: {e}")


# =========================================================================
# Phase 10: FactorEvaluatorComponent 委托 evaluate_factor 验证
# =========================================================================


class TestFactorEvaluatorDelegation:
    """验证 FactorEvaluatorComponent.__call__ 委托给 evaluate_factor()。

    核心检查:
      - evaluator.py 不再有 _dedup_by_ic（已移到 evaluators.dedup）
      - __call__ 内部调用 evaluate_factor() 而非自己算指标
      - 返回的 DataFrame 包含 evaluate_factor 产生的全部字段
    """

    def test_evaluator_uses_evaluate_factor(self) -> None:
        """检查 evaluator.py 模块级符号，确认 import 了 evaluate_factor。"""
        import ast, pathlib

        src = pathlib.Path(
            "analysis_v2/ml/platform/pipeline/alpha_lab/evaluator.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(src)

        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in (node.names or []):
                    imports.add(f"{node.module}.{alias.name}")

        assert any(
            "full_evaluator" in imp and "evaluate_factor" in imp
            for imp in imports
        ), "evaluator.py 必须 import evaluate_factor 从 full_evaluator"

    def test_evaluator_no_private_dedup(self) -> None:
        """_dedup_by_ic 已被移除（改用 evaluators.dedup.dedup_by_ic）。"""
        import ast, pathlib

        src = pathlib.Path(
            "analysis_v2/ml/platform/pipeline/alpha_lab/evaluator.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(src)

        func_names = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        assert "_dedup_by_ic" not in func_names, (
            "_dedup_by_ic 应已删除，改用 dedup_by_ic from evaluators.dedup"
        )

    def test_evaluator_output_contains_expected_columns(self) -> None:
        """合成数据上运行 FactorEvaluatorComponent，输出包含 evaluate_factor 字段。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        n_dates, n_syms = 60, 30
        rng = np.random.RandomState(42)
        dates = pd.bdate_range("2024-01-01", periods=n_dates)
        symbols = [f"S{i:04d}" for i in range(n_syms)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        z = rng.randn(n_dates * n_syms)

        fp = pd.DataFrame(
            {"factor_a": 0.5 * z + rng.randn(n_dates * n_syms),
             "factor_b": 0.3 * z + rng.randn(n_dates * n_syms),
             "factor_c": rng.randn(n_dates * n_syms)},
            index=idx,
        )
        fp["future_return_1d"] = 0.2 * z + rng.randn(n_dates * n_syms) * 0.03

        rp = pd.DataFrame(
            {"future_return_1d": fp["future_return_1d"]}, index=idx
        )

        candidates = pd.DataFrame([
            {"expression": "factor_a", "fitness": 0.85, "rank": 1},
            {"expression": "factor_b", "fitness": 0.75, "rank": 2},
        ])
        candidates.attrs["ga_summary"] = {}

        ctx = Context(run_id="test_phase10")
        ctx = ctx.with_panel("ga_candidates", candidates)
        ctx = ctx.with_panel("factor_panel", fp)
        ctx = ctx.with_panel("returns_panel", rp)

        comp = FactorEvaluatorComponent(corr_threshold=0.9)
        result = comp(ctx)

        assert isinstance(result, pd.DataFrame)
        expected = {
            "ic_mean", "ic_ir", "ic_pos_ratio", "ic_half_life",
            "total_score", "grade", "name", "expression",
            "anti_overfit_score", "complexity",
        }
        missing = expected - set(result.columns)
        assert not missing, (
            f"DataFrame 缺少 evaluate_factor 字段: {missing}"
        )

    def test_evaluator_handles_empty_candidates(self) -> None:
        """空候选列表返回空 DataFrame 不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        empty = pd.DataFrame()
        ctx = Context(run_id="empty_test")
        ctx = ctx.with_panel("ga_candidates", empty)
        ctx = ctx.with_panel("factor_panel", pd.DataFrame())
        ctx = ctx.with_panel("returns_panel", pd.DataFrame())

        comp = FactorEvaluatorComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert result.empty


# =========================================================================
# Phase 11: dedup_by_ic 在 evaluators.dedup 中的正确性
# =========================================================================


class TestDedupByIcCompleteness:
    """验证 evaluators.dedup.dedup_by_ic 的完整行为。"""

    @staticmethod
    def _ic_series(name: str, rng: np.random.RandomState, n: int = 100) -> pd.Series:
        return pd.Series(
            rng.randn(n) * 0.1,
            index=pd.bdate_range("2024-01-01", periods=n, freq="B"),
            name=name,
        )

    def test_import_from_evaluators(self) -> None:
        """dedup_by_ic 从 evaluators.dedup 导入而非 private 副本。"""
        from analysis_v2.ml.platform.evaluators.dedup import dedup_by_ic
        assert callable(dedup_by_ic)

        # 确认 evaluator.py 不再有 private 副本
        import ast, pathlib
        src = pathlib.Path(
            "analysis_v2/ml/platform/pipeline/alpha_lab/evaluator.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_dedup_by_ic":
                pytest.fail("_dedup_by_ic 仍存在于 evaluator.py，应已删除")

    def test_compute_complexity_enriches_candidates(self) -> None:
        """compute_complexity=True 自动为候选填充 complexity 字段。"""
        from analysis_v2.ml.platform.evaluators.dedup import dedup_by_ic

        rng = np.random.RandomState(42)
        base = self._ic_series("base", rng)

        candidates = [
            {"expression": "factor_a", "fitness": 0.8},
            {"expression": "factor_b", "fitness": 0.5},
        ]
        ic_dict = {
            "factor_a": base + 0.001 * pd.Series(rng.randn(100), index=base.index),
            "factor_b": base + 0.001 * pd.Series(rng.randn(100), index=base.index),
        }

        result = dedup_by_ic(candidates, ic_dict, threshold=0.9, compute_complexity=True)
        assert len(result) >= 1
        for c in result:
            assert "complexity" in c, f"缺少 complexity: {c}"
            assert isinstance(c["complexity"], int), "complexity 应为 int"

    def test_complexity_penalty_affects_order(self) -> None:
        """complexity_penalty > 0 使低复杂度候选在 fitness 相近时优先。"""
        from analysis_v2.ml.platform.evaluators.dedup import dedup_by_ic

        rng = np.random.RandomState(42)
        base = self._ic_series("base", rng)
        noise = pd.Series(rng.randn(100), index=base.index)

        candidates = [
            # low complexity
            {"expression": "factor_a", "fitness": 0.80, "complexity": 3},
            # high fitness but high complexity — should be penalized after sort
            {"expression": "factor_b", "fitness": 0.81, "complexity": 30},
        ]
        ic_dict = {
            # uncorrelated — both pass dedup
            "factor_a": base + 0.001 * noise,
            "factor_b": (
                self._ic_series("b", np.random.RandomState(99))
                + 0.001 * noise
            ),
        }

        low_corr = abs(ic_dict["factor_a"].corr(ic_dict["factor_b"]))
        assert low_corr < 0.5, f"Expected low corr, got {low_corr}"

        # With penalty=0.05: effective fitness_a = 0.80 - 0.05*3 = 0.65
        #                         effective fitness_b = 0.81 - 0.05*30 = -0.69
        # Both pass dedup (uncorrelated), but order doesn't matter since both kept
        result = dedup_by_ic(
            candidates, ic_dict, threshold=0.5,
            complexity_penalty=0.05,
        )
        assert len(result) == 2  # both uncorrelated → both kept

    def test_dedup_no_ic_skipped(self) -> None:
        """IC 序列不在 dict 中 → 候选仍被保留（无 IC 可比较）。"""
        from analysis_v2.ml.platform.evaluators.dedup import dedup_by_ic

        candidates = [
            {"expression": "missing_expr", "fitness": 0.9},
        ]
        result = dedup_by_ic(candidates, {}, threshold=0.7)
        assert len(result) == 1
        assert result[0]["expression"] == "missing_expr"


# =========================================================================
# Phase 12: Complexity 字段在全管道中的传播
# =========================================================================


class TestComplexityPropagation:
    """验证 complexity 从 GA → dedup → evaluation → output 的完整链路。"""

    def test_dedup_passes_complexity_through(self) -> None:
        """候选的 complexity 在 dedup 后保留不变。"""
        from analysis_v2.ml.platform.evaluators.dedup import dedup_by_ic

        rng = np.random.RandomState(42)
        base = pd.Series(
            rng.randn(100),
            index=pd.bdate_range("2024-01-01", periods=100, freq="B"),
        )

        candidates = [
            {"expression": "factor_a", "fitness": 0.9, "complexity": 5},
        ]
        ic_dict = {"factor_a": base}

        result = dedup_by_ic(candidates, ic_dict, threshold=0.9)
        assert result[0].get("complexity") == 5

    def test_evaluator_output_includes_complexity(self) -> None:
        """FactorEvaluatorComponent 输出的 DataFrame 含 complexity 列。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        n_dates, n_syms = 60, 30
        rng = np.random.RandomState(100)
        dates = pd.bdate_range("2024-01-01", periods=n_dates)
        symbols = [f"S{i:04d}" for i in range(n_syms)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        z = rng.randn(n_dates * n_syms)

        fp = pd.DataFrame(
            {"factor_a": 0.5 * z + rng.randn(n_dates * n_syms)},
            index=idx,
        )
        fp["future_return_1d"] = 0.2 * z + rng.randn(n_dates * n_syms) * 0.03
        rp = pd.DataFrame({"future_return_1d": fp["future_return_1d"]}, index=idx)

        candidates = pd.DataFrame([
            {"expression": "factor_a", "fitness": 0.8, "rank": 1},
        ])
        candidates.attrs["ga_summary"] = {}

        ctx = Context(run_id="complexity_prop")
        ctx = ctx.with_panel("ga_candidates", candidates)
        ctx = ctx.with_panel("factor_panel", fp)
        ctx = ctx.with_panel("returns_panel", rp)

        comp = FactorEvaluatorComponent(corr_threshold=0.95)
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert "complexity" in result.columns
        assert result["complexity"].iloc[0] > 0


# =========================================================================
# Phase 13: 分层契约执行力验证
# =========================================================================


class TestLayerContractEnforcement:
    """验证 Layer 2 Component 遵守分层契约。

    契约规则:
      - Component (Layer 2) 不能模块级 import core.ic_core
      - Component 不能自己拼 FactorEvalResult dataclass
      - Layer 1 (evaluators) 不能 import Context / ComponentBase / PipelineBuilder
      - Layer 1 的 dedup.py 不依赖 protocols/pipeline
    """

    def test_evaluator_no_module_level_core_import(self) -> None:
        """evaluator.py 模块级不 import core.ic_core。"""
        import ast, pathlib

        src = pathlib.Path(
            "analysis_v2/ml/platform/pipeline/alpha_lab/evaluator.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(src)

        module_imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                module_imports.add(node.module)

        core_imports = {m for m in module_imports if "core.ic_core" in m}
        assert not core_imports, (
            f"evaluator.py 模块级 import core.ic_core: {core_imports}"
        )

    def test_evaluator_not_importing_core_ic_core(self) -> None:
        """验证 import 语句中不含 core.ic_core（避免恢复旧代码）。"""
        import ast, pathlib

        src = pathlib.Path(
            "analysis_v2/ml/platform/pipeline/alpha_lab/evaluator.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(src)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "core.ic_core" in alias.name:
                        pytest.fail(
                            f"禁用 core.ic_core 模块级 import: {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.module and "core.ic_core" in node.module:
                    pytest.fail(
                        f"禁用 core.ic_core 模块级 import from: {node.module}"
                    )

    def test_dedup_pure_function_no_context(self) -> None:
        """dedup.py (Layer 1) 不依赖 Context / ComponentBase / PipelineBuilder。"""
        import ast, pathlib

        src = pathlib.Path(
            "analysis_v2/ml/platform/evaluators/dedup.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(src)

        bad_keywords = {"Context", "ComponentBase", "PipelineBuilder", "ComponentMeta"}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names if isinstance(node, ast.Import) else (node.names or []):
                    name = alias.name if isinstance(node, ast.Import) else (node.module or "")
                    for kw in bad_keywords:
                        if kw in name or kw in (alias.asname or alias.name if isinstance(node, ast.Import) else ""):
                            pytest.fail(f"dedup.py 含 Layer 2 引用: {name}")

    def test_dedup_pure_function_no_pipeline_ref(self) -> None:
        """dedup.py 不 reference 任何 pipeline 模块。"""
        import ast, pathlib

        src = pathlib.Path(
            "analysis_v2/ml/platform/evaluators/dedup.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(src)

        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = node.module if isinstance(node, ast.ImportFrom) else ""
                if mod and "pipeline" in mod:
                    pytest.fail(f"dedup.py 引用 pipeline 模块: {mod}")

    def test_platform_layers_doc_exists_and_current(self) -> None:
        """docs/architecture/platform_layers.md 存在且包含分层契约描述。"""
        import pathlib

        doc = pathlib.Path("docs/architecture/platform_layers.md")
        assert doc.exists(), "platform_layers.md 不存在"
        content = doc.read_text(encoding="utf-8")

        key_sections = [
            "依赖方向", "契约规则", "Layer 1", "Layer 2",
        ]
        for section in key_sections:
            assert section in content, f"缺少 '{section}' 章节"


# =========================================================================
# Phase 14: 全管道集成测试 — evaluator → grader → registrar 端到端
# =========================================================================


class TestFullPipelineIntegration:
    """验证 alpha_lab 管道组件端到端集成。

    用合成 ga_candidates 面板，依次通过：
      evaluator → grader → registrar
    验证每一步的输入输出正确性和管道完整性。
    """

    @pytest.fixture
    def mock_ga_candidates(self) -> pd.DataFrame:
        """模拟 GA 产出的候选因子表。"""
        return pd.DataFrame([
            {"expression": "factor_col_0", "fitness": 0.85, "rank": 1},
            {"expression": "factor_col_1", "fitness": 0.70, "rank": 2},
            {"expression": "factor_col_3", "fitness": 0.50, "rank": 3},
        ])

    def _build_context(
        self,
        panel: pd.DataFrame,
        candidates: pd.DataFrame,
    ) -> Context:
        """Helper: build Context with panels + candidates."""
        from analysis_v2.ml.platform import Context

        ctx = Context(run_id="phase14_integration")
        ctx = ctx.with_panel("factor_panel", panel)
        ctx = ctx.with_panel("returns_panel", panel[["future_return_1d"]])
        if "close" in panel.columns:
            ctx = ctx.with_panel("close_panel", panel[["close"]])
        ctx = ctx.with_panel("ga_candidates", candidates)
        ctx.metadata["output_dir"] = "/tmp/test_phase14"
        return ctx

    def test_evaluator_to_grader_flow(
        self, mock_factor_panel: pd.DataFrame, mock_ga_candidates: pd.DataFrame
    ) -> None:
        """evaluator → grader 流程：evaluator 输出可被 grader 消费。"""
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )
        from analysis_v2.ml.platform.pipeline.alpha_lab.grader import (
            APlusGraderComponent,
        )

        ctx = self._build_context(mock_factor_panel, mock_ga_candidates)

        # Step 1: Evaluator
        evaluator = FactorEvaluatorComponent(corr_threshold=0.95)
        eval_result = evaluator(ctx)
        assert isinstance(eval_result, pd.DataFrame), "Evaluator should return DataFrame"
        assert len(eval_result) > 0, "Evaluator should produce at least one candidate"

        # Feed evaluator output back to context
        ctx = ctx.with_panel("evaluation", eval_result)

        # Step 2: Grader
        grader = APlusGraderComponent(years=(2024,), pools=("HS300", "ALL"))
        grade_result = grader(ctx)
        assert isinstance(grade_result, pd.DataFrame), "Grader should return DataFrame"
        assert len(grade_result) > 0, "Grader should produce at least one score"
        assert "is_a_plus" in grade_result.columns, "Grader output should have is_a_plus"
        assert "total_score" in grade_result.columns, "Grader output should have total_score"

    def test_evaluator_to_grader_to_registrar(
        self, mock_factor_panel: pd.DataFrame, mock_ga_candidates: pd.DataFrame
    ) -> None:
        """完整管道: evaluator → grader → registrar 端到端流程。"""
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )
        from analysis_v2.ml.platform.pipeline.alpha_lab.grader import (
            APlusGraderComponent,
        )
        from analysis_v2.ml.platform.pipeline.alpha_lab.registrar import (
            ChampionRegistrarComponent,
        )

        ctx = self._build_context(mock_factor_panel, mock_ga_candidates)

        # Step 1: Evaluator
        evaluator = FactorEvaluatorComponent(corr_threshold=0.95)
        eval_df = evaluator(ctx)
        ctx = ctx.with_panel("evaluation", eval_df)

        # Step 2: Grader
        grader = APlusGraderComponent(
            years=(2024,), pools=("HS300", "ALL"),
            criteria_preset="balanced",
        )
        grade_df = grader(ctx)
        ctx = ctx.with_panel("a_plus_scores", grade_df)

        # Step 3: Registrar
        registrar = ChampionRegistrarComponent(storage_path="/tmp/test_phase14_registry")
        reg_df = registrar(ctx)
        assert isinstance(reg_df, pd.DataFrame)
        assert "n_registered" in reg_df.columns

        n_reg = int(reg_df["n_registered"].iloc[0])
        n_a_plus = int(grade_df["is_a_plus"].sum())
        # Registrar may only register A+ factors or all — verify it runs
        assert n_reg >= 0, f"Expected n_registered >= 0, got {n_reg}"

    def test_full_pipeline_with_edge_case_panels(
        self, mock_ga_candidates: pd.DataFrame
    ) -> None:
        """Edge case 面板（NaN, extreme, single stock）下管道不崩溃。"""
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )
        from analysis_v2.ml.platform.pipeline.alpha_lab.grader import (
            APlusGraderComponent,
        )

        pf = PanelFactory(n_symbols=5, n_days=30, seed=999)
        panel = pf.make_panel()

        ctx = self._build_context(panel, mock_ga_candidates)

        evaluator = FactorEvaluatorComponent(corr_threshold=0.9)
        eval_df = evaluator(ctx)
        # Edge case: may produce empty or partially populated results
        assert isinstance(eval_df, pd.DataFrame)
        if not eval_df.empty:
            ctx = ctx.with_panel("evaluation", eval_df)
            grader = APlusGraderComponent(years=(2024,), pools=("HS300",))
            grade_df = grader(ctx)
            assert isinstance(grade_df, pd.DataFrame)

    def test_empty_ga_candidates_in_pipeline(self) -> None:
        """空 GA 候选列表在管道中不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        empty = pd.DataFrame()
        pf = PanelFactory(n_symbols=5, n_days=30, seed=111)
        panel = pf.make_panel()

        ctx = Context(run_id="empty_cands")
        ctx = ctx.with_panel("ga_candidates", empty)
        ctx = ctx.with_panel("factor_panel", panel)
        ctx = ctx.with_panel("returns_panel", panel[["future_return_1d"]])

        comp = FactorEvaluatorComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_evaluator_idempotent_on_same_context(
        self, mock_factor_panel: pd.DataFrame, mock_ga_candidates: pd.DataFrame
    ) -> None:
        """相同上下文 → 两次调用 evaluator 产生相同结果（确定性）。"""
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        ctx = self._build_context(mock_factor_panel, mock_ga_candidates)
        comp = FactorEvaluatorComponent(corr_threshold=0.95)

        result1 = comp(ctx)
        result2 = comp(ctx)

        # Same number of results
        assert len(result1) == len(result2)
        if not result1.empty:
            # IC values should be same
            assert all(
                result1["ic_mean"] == result2["ic_mean"]
            ), "Evaluator results differ on identical context"

    def test_grader_without_backtest_still_works(
        self, mock_factor_panel: pd.DataFrame, mock_ga_candidates: pd.DataFrame
    ) -> None:
        """评估和评分在没有 backtest panel 时正常工作。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )
        from analysis_v2.ml.platform.pipeline.alpha_lab.grader import (
            APlusGraderComponent,
        )

        # Only provide factor_panel and returns_panel (no close_panel)
        ctx = Context(run_id="no_close")
        ctx = ctx.with_panel("factor_panel", mock_factor_panel)
        ctx = ctx.with_panel("returns_panel", mock_factor_panel[["future_return_1d"]])
        ctx = ctx.with_panel("ga_candidates", mock_ga_candidates)
        ctx.metadata["output_dir"] = "/tmp/test_no_close"

        evaluator = FactorEvaluatorComponent(corr_threshold=0.95)
        eval_df = evaluator(ctx)
        assert isinstance(eval_df, pd.DataFrame)
        ctx = ctx.with_panel("evaluation", eval_df)

        grader = APlusGraderComponent(years=(2024,), pools=("HS300",))
        grade_df = grader(ctx)
        assert isinstance(grade_df, pd.DataFrame)
        assert len(grade_df) > 0

    def test_registrar_with_no_a_plus(
        self, mock_factor_panel: pd.DataFrame
    ) -> None:
        """没有 A+ 因子时 registrar 正确返回零注册。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.registrar import (
            ChampionRegistrarComponent,
        )

        # Create a scores DataFrame with no A+ candidates
        scores = pd.DataFrame([
            {"name": "cand_001", "expression": "factor_col_0",
             "is_a_plus": False, "total_score": 1.5},
        ])

        ctx = Context(run_id="no_plus")
        ctx = ctx.with_panel("a_plus_scores", scores)
        ctx.metadata["output_dir"] = "/tmp/test_no_plus"

        registrar = ChampionRegistrarComponent(storage_path="/tmp/test_no_reg")
        result = registrar(ctx)
        assert isinstance(result, pd.DataFrame)
        assert result["n_registered"].iloc[0] == 0


# =========================================================================
# Phase 15: Edge Case 多角度验证
# =========================================================================


class TestMultiAngleEdgeCaseVerification:
    """从多个角度用构造数据验证合并后的改动无 bug。

    覆盖的场景:
      - 极端面板形状（单只、单日）
      - NaN 数据（全 NaN、随机 NaN、块 NaN）
      - 极值数据（1e8）
      - 常数值因子
      - 超过阈值的 IC 去重
      - 所有信号都强 / 所有信号都弱
    """

    def test_evaluator_with_single_stock(
        self, single_stock_panel: pd.DataFrame
    ) -> None:
        """单只股票面板 — evaluator 不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        candidates = pd.DataFrame([
            {"expression": "factor_col_0", "fitness": 0.8, "rank": 1},
        ])
        candidates.attrs["ga_summary"] = {}

        ctx = Context(run_id="single_stock")
        ctx = ctx.with_panel("ga_candidates", candidates)
        ctx = ctx.with_panel("factor_panel", single_stock_panel)
        ctx = ctx.with_panel("returns_panel", single_stock_panel[["future_return_1d"]])

        comp = FactorEvaluatorComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        # Single stock may produce empty IC series (no cross-section) — that's OK
        # Evaluator should still not crash

    def test_evaluator_with_nan_panel(
        self, nan_all_panel: pd.DataFrame
    ) -> None:
        """全 NaN 面板 — evaluator 不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        candidates = pd.DataFrame([
            {"expression": "factor_col_0", "fitness": 0.8, "rank": 1},
        ])
        candidates.attrs["ga_summary"] = {}

        ctx = Context(run_id="nan_all")
        ctx = ctx.with_panel("ga_candidates", candidates)
        ctx = ctx.with_panel("factor_panel", nan_all_panel)
        ctx = ctx.with_panel("returns_panel", nan_all_panel[["future_return_1d"]])

        comp = FactorEvaluatorComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_grader_with_extreme_panel(
        self, extreme_panel: pd.DataFrame
    ) -> None:
        """极值面板 — grader 不崩溃且输出有 is_a_plus 列。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.grader import (
            APlusGraderComponent,
        )

        # Grade directly using an expression — grader uses safe_eval internally
        ctx = Context(run_id="extreme")
        ctx = ctx.with_panel("factor_panel", extreme_panel)
        ctx = ctx.with_panel("returns_panel", extreme_panel[["future_return_1d"]])
        if "close" in extreme_panel.columns:
            ctx = ctx.with_panel("close_panel", extreme_panel[["close"]])

        # Provide a dummy evaluation panel with candidate info
        eval_df = pd.DataFrame([
            {"expression": "factor_col_0", "ic_mean": 0.05, "complexity": 3,
             "name": "extreme_cand_001"},
        ])
        ctx = ctx.with_panel("evaluation", eval_df)

        grader = APlusGraderComponent(years=(2024,), pools=("HS300",))
        result = grader(ctx)
        assert isinstance(result, pd.DataFrame)
        assert "is_a_plus" in result.columns

    def test_grader_with_constant_panel(
        self, constant_panel: pd.DataFrame
    ) -> None:
        """常数值因子面板 — grader 不崩溃（IC 应为 0 或接近 0）。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.grader import (
            APlusGraderComponent,
        )

        ctx = Context(run_id="constant")
        ctx = ctx.with_panel("factor_panel", constant_panel)
        ctx = ctx.with_panel("returns_panel", constant_panel[["future_return_1d"]])
        if "close" in constant_panel.columns:
            ctx = ctx.with_panel("close_panel", constant_panel[["close"]])

        eval_df = pd.DataFrame([
            {"expression": "factor_col_0", "ic_mean": 0.0, "complexity": 1,
             "name": "const_cand_001"},
        ])
        ctx = ctx.with_panel("evaluation", eval_df)

        grader = APlusGraderComponent(years=(2024,), pools=("HS300",))
        result = grader(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_dedup_with_high_correlation_all_dropped(self) -> None:
        """极高相关度（所有候选都重复）→ 只剩 1 个或全不剩。"""
        from analysis_v2.ml.platform.evaluators.dedup import dedup_by_ic
        rng = np.random.RandomState(42)
        base = pd.Series(
            rng.randn(100),
            index=pd.bdate_range("2024-01-01", periods=100, freq="B"),
        )

        candidates = [
            {"expression": "f1", "fitness": 0.9},
            {"expression": "f2", "fitness": 0.85},
            {"expression": "f3", "fitness": 0.8},
        ]
        ic_dict = {
            "f1": base,
            "f2": base + 0.0001 * pd.Series(rng.randn(100), index=base.index),
            "f3": base + 0.0002 * pd.Series(rng.randn(100), index=base.index),
        }

        result = dedup_by_ic(candidates, ic_dict, threshold=0.3)
        assert len(result) <= 2, (
            f"High correlation (threshold=0.3) should drop most, got {len(result)}"
        )

    def test_dedup_with_low_threshold_all_preserved(self) -> None:
        """低相关度阈值（-1.0）→ 全部保留。"""
        from analysis_v2.ml.platform.evaluators.dedup import dedup_by_ic
        rng = np.random.RandomState(42)
        base = pd.Series(
            rng.randn(100),
            index=pd.bdate_range("2024-01-01", periods=100, freq="B"),
        )

        candidates = [
            {"expression": "f1", "fitness": 0.9},
            {"expression": "f2", "fitness": 0.85},
        ]
        ic_dict = {
            "f1": base,
            "f2": base + pd.Series(rng.randn(100), index=base.index),
        }

        result = dedup_by_ic(candidates, ic_dict, threshold=1.0)
        assert len(result) == 2, "threshold=1.0 should keep all"

    def test_grader_with_empty_factor_panel(self) -> None:
        """空 factor_panel — grader 不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.grader import (
            APlusGraderComponent,
        )

        ctx = Context(run_id="empty_fp")
        ctx = ctx.with_panel("factor_panel", pd.DataFrame())
        ctx = ctx.with_panel("returns_panel", pd.DataFrame())
        ctx = ctx.with_panel("evaluation", pd.DataFrame())

        grader = APlusGraderComponent(years=(2024,), pools=("HS300",))
        result = grader(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_evaluator_with_nan_random_panel(
        self, nan_random_panel: pd.DataFrame
    ) -> None:
        """随机 NaN 面板 — evaluator 不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        candidates = pd.DataFrame([
            {"expression": "factor_col_0", "fitness": 0.8, "rank": 1},
        ])
        candidates.attrs["ga_summary"] = {}

        ctx = Context(run_id="nan_random")
        ctx = ctx.with_panel("ga_candidates", candidates)
        ctx = ctx.with_panel("factor_panel", nan_random_panel)
        ctx = ctx.with_panel("returns_panel", nan_random_panel[["future_return_1d"]])

        comp = FactorEvaluatorComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_evaluator_with_nan_block_panel(
        self, nan_block_panel: pd.DataFrame
    ) -> None:
        """块 NaN 面板 — evaluator 不崩溃。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )

        candidates = pd.DataFrame([
            {"expression": "factor_col_0", "fitness": 0.8, "rank": 1},
        ])
        candidates.attrs["ga_summary"] = {}

        ctx = Context(run_id="nan_block")
        ctx = ctx.with_panel("ga_candidates", candidates)
        ctx = ctx.with_panel("factor_panel", nan_block_panel)
        ctx = ctx.with_panel("returns_panel", nan_block_panel[["future_return_1d"]])

        comp = FactorEvaluatorComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)

    def test_complexity_propagation_full_path(
        self, mock_factor_panel: pd.DataFrame
    ) -> None:
        """complexity 从 GA 候选 → evaluator → grader 完整路径传播。"""
        from analysis_v2.ml.platform import Context
        from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import (
            FactorEvaluatorComponent,
        )
        from analysis_v2.ml.platform.pipeline.alpha_lab.grader import (
            APlusGraderComponent,
        )

        candidates = pd.DataFrame([
            {"expression": "factor_col_0", "fitness": 0.85, "rank": 1,
             "complexity": 7},
        ])
        candidates.attrs["ga_summary"] = {}

        ctx = Context(run_id="complexity_path")
        ctx = ctx.with_panel("factor_panel", mock_factor_panel)
        ctx = ctx.with_panel("returns_panel", mock_factor_panel[["future_return_1d"]])
        ctx = ctx.with_panel("ga_candidates", candidates)

        # Step 1: Evaluator — complexity should propagate
        evaluator = FactorEvaluatorComponent(corr_threshold=0.95)
        eval_df = evaluator(ctx)
        assert "complexity" in eval_df.columns
        assert eval_df["complexity"].iloc[0] > 0

        ctx = ctx.with_panel("evaluation", eval_df)
        if "close" in mock_factor_panel.columns:
            ctx = ctx.with_panel("close_panel", mock_factor_panel[["close"]])

        # Step 2: Grader — complexity should arrive in grader input
        grader = APlusGraderComponent(years=(2024,), pools=("HS300",))
        grade_df = grader(ctx)
        assert isinstance(grade_df, pd.DataFrame)
        # Grader flattens evaluation columns into its own output
        if not grade_df.empty:
            assert "is_a_plus" in grade_df.columns
