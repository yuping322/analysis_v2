"""测试：PipelineBuilder 缓存/生命周期/错误传播。

所有测试只用合成数据（PanelFactory），不需要外部数据依赖或 mock。
"""

from __future__ import annotations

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


class MockCoreComponent(ComponentBase):
    meta = ComponentMeta(
        name="core_step", category="core", lifecycle=Lifecycle.CORE, depends_on=()
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        return pd.DataFrame({"result": [1.0]})


class MockExperimentalComponent(ComponentBase):
    meta = ComponentMeta(
        name="exp_step", category="exp", lifecycle=Lifecycle.EXPERIMENTAL, depends_on=()
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        return pd.DataFrame({"result": [2.0]})


class MockPeripheryComponent(ComponentBase):
    meta = ComponentMeta(
        name="peri_step", category="peri", lifecycle=Lifecycle.PERIPHERY, depends_on=()
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        return pd.DataFrame({"result": [3.0]})


class FailingCoreComponent(ComponentBase):
    meta = ComponentMeta(
        name="failing_core", category="core", lifecycle=Lifecycle.CORE, depends_on=()
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        msg = "Core component failed"
        raise RuntimeError(msg)


class FailingExperimentalComponent(ComponentBase):
    meta = ComponentMeta(
        name="failing_exp",
        category="exp",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=(),
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        msg = "Experimental component failed"
        raise RuntimeError(msg)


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
        ctx = builder.run(
            Context(run_id="test_exp"), lifecycle_filter=Lifecycle.EXPERIMENTAL
        )
        assert ctx.has_panel("core_step")
        assert ctx.has_panel("exp_step")

    def test_periphery_includes_all(self) -> None:
        """PERIPHERY 过滤包含全部组件。"""
        builder = PipelineBuilder()
        builder.add("core_step").add("exp_step").add("peri_step")
        ctx = builder.run(
            Context(run_id="test_peri"), lifecycle_filter=Lifecycle.PERIPHERY
        )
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
            meta = ComponentMeta(
                name="counted", category="core", lifecycle=Lifecycle.CORE, depends_on=()
            )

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
            meta = ComponentMeta(
                name="counted2",
                category="core",
                lifecycle=Lifecycle.CORE,
                depends_on=(),
            )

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
            builder.run(
                Context(run_id="test_core_fail"), lifecycle_filter=Lifecycle.PERIPHERY
            )

    def test_experimental_failure_skips(self) -> None:
        """EXPERIMENTAL 组件失败只打日志不抛异常。"""
        builder = PipelineBuilder()
        builder.add("core_step").add("failing_exp")
        # Should not raise
        ctx = builder.run(
            Context(run_id="test_exp_fail"), lifecycle_filter=Lifecycle.PERIPHERY
        )
        assert ctx.has_panel("core_step")
        assert not ctx.has_panel("failing_exp"), (
            "Failing exp component should not produce a panel"
        )

    def test_core_after_exp_failure_still_runs(self) -> None:
        """EXPERIMENTAL 失败后 CORE 组件仍正常执行。"""
        registry.clear()
        registry.register(FailingExperimentalComponent())
        registry.register(MockCoreComponent())

        builder = PipelineBuilder()
        builder.add("failing_exp", depends_on=[])
        builder.add("core_step", depends_on=["failing_exp"])

        ctx = builder.run(
            Context(run_id="test_exp_then_core"), lifecycle_filter=Lifecycle.PERIPHERY
        )
        # core_step should still run (exp failure is logged, not raised)
        assert ctx.has_panel("core_step")


# =========================================================================
# Phase 6: 已知 IC 验证
# =========================================================================
