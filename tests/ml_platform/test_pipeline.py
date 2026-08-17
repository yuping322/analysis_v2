"""Tests for PipelineBuilder."""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.ml.platform import (
    ComponentBase,
    ComponentMeta,
    Context,
    Lifecycle,
    PipelineBuildError,
    PipelineBuilder,
    PipelineRunError,
    registry,
)
from analysis_v2.ml.platform.pipeline.builder import Step


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


class PlusOne(ComponentBase):
    meta = ComponentMeta(name="plus_one", category="primitive", lifecycle="CORE")

    def __call__(self, ctx):
        return pd.DataFrame({"value": [1]})


class PlusTwo(ComponentBase):
    meta = ComponentMeta(name="plus_two", category="primitive", lifecycle="CORE")

    def __call__(self, ctx):
        return pd.DataFrame({"value": [2]})


class RaisesError(ComponentBase):
    meta = ComponentMeta(name="raises", category="test", lifecycle="CORE")

    def __call__(self, ctx):
        msg = "oops"
        raise ValueError(msg)


class ExperimentalComp(ComponentBase):
    meta = ComponentMeta(name="exp_comp", category="test", lifecycle="EXPERIMENTAL")

    def __call__(self, ctx):
        msg = "experimental fail"
        raise ValueError(msg)


class PeripheryComp(ComponentBase):
    meta = ComponentMeta(name="peri_comp", category="test", lifecycle="PERIPHERY")

    def __call__(self, ctx):
        msg = "periphery fail"
        raise ValueError(msg)


@pytest.fixture(autouse=True)
def _setup_registry() -> None:
    registry.clear()
    registry.register(PlusOne())
    registry.register(PlusTwo())
    registry.register(RaisesError())
    registry.register(ExperimentalComp())
    registry.register(PeripheryComp())


@pytest.fixture
def ctx() -> Context:
    return Context(run_id="test_run")


# ------------------------------------------------------------------
# Step
# ------------------------------------------------------------------


class TestStep:
    def test_creation(self) -> None:
        s = Step(PlusOne())
        assert s.name == "plus_one"
        assert s.lifecycle == Lifecycle.CORE

    def test_repr(self) -> None:
        s = Step(PlusOne())
        assert "Step" in repr(s)
        assert "plus_one" in repr(s)

    def test_ordering(self) -> None:
        a = Step(PlusOne())
        b = Step(PlusTwo())
        assert a < b  # alphabetical
        assert not (b < a)


# ------------------------------------------------------------------
# PipelineBuilder — construction
# ------------------------------------------------------------------


class TestPipelineBuilderConstruction:
    def test_add_single(self) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        assert b.steps == ["plus_one"]

    def test_add_unknown_raises(self) -> None:
        b = PipelineBuilder()
        with pytest.raises(PipelineBuildError, match="not registered"):
            b.add("nonexistent")

    def test_add_duplicate(self) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        b.add("plus_one")  # idempotent
        assert b.steps == ["plus_one"]

    def test_add_with_deps(self) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        b.add("plus_two", depends_on=["plus_one"])
        assert b.order == ["plus_one", "plus_two"]

    def test_add_self_dep_raises(self) -> None:
        b = PipelineBuilder()
        with pytest.raises(PipelineBuildError, match="depends on itself"):
            b.add("plus_one", depends_on=["plus_one"])

    def test_add_missing_dep_raises(self) -> None:
        b = PipelineBuilder()
        with pytest.raises(PipelineBuildError, match="not registered"):
            b.add("plus_one", depends_on=["nonexistent"])

    def test_remove(self) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        b.add("plus_two")
        b.remove("plus_one")
        assert b.steps == ["plus_two"]

    def test_order_property(self) -> None:
        b = PipelineBuilder()
        b.add("plus_two")
        b.add("plus_one")
        assert b.order == ["plus_one", "plus_two"]  # alphabetical

    def test_cycle_detection(self) -> None:
        # Can't create cycles through add() alone since deps must exist,
        # but we can test via manual manipulation
        pass

    def test_parallel_group_unknown(self) -> None:
        b = PipelineBuilder()
        with pytest.raises(PipelineBuildError, match="Unknown component"):
            b.parallel_group("nonexistent")


# ------------------------------------------------------------------
# PipelineBuilder — execution
# ------------------------------------------------------------------


class TestPipelineBuilderRun:
    def test_run_empty(self, ctx: Context) -> None:
        b = PipelineBuilder()
        result = b.run(ctx)
        assert result.run_id == "test_run"

    def test_run_single(self, ctx: Context) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        result = b.run(ctx)
        assert result.has_panel("plus_one")
        df = result.panel("plus_one")
        assert list(df["value"]) == [1]

    def test_run_ordered(self, ctx: Context) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        b.add("plus_two", depends_on=["plus_one"])
        result = b.run(ctx)
        assert result.has_panel("plus_one")
        assert result.has_panel("plus_two")

    def test_core_error_raises(self, ctx: Context) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        b.add("raises")
        with pytest.raises(PipelineRunError, match="CORE component"):
            b.run(ctx)

    def test_experimental_error_skipped(self, ctx: Context) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        b.add("exp_comp")
        result = b.run(ctx)
        # EXPERIMENTAL failures log + skip, pipeline continues
        assert result.has_panel("plus_one")
        # exp_comp failed, so its panel won't be added
        assert not result.has_panel("exp_comp")

    def test_periphery_error_skipped(self, ctx: Context) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        b.add("peri_comp")
        result = b.run(ctx)
        assert result.has_panel("plus_one")
        assert not result.has_panel("peri_comp")

    def test_lifecycle_filter_core_only(self, ctx: Context) -> None:
        b = PipelineBuilder()
        b.add("plus_one")
        b.add("exp_comp")
        result = b.run(ctx, lifecycle_filter=Lifecycle.CORE)
        assert result.has_panel("plus_one")
        assert not result.has_panel("exp_comp")

    def test_caching(self, ctx: Context) -> None:
        call_count = [0]

        class CounterComp(ComponentBase):
            meta = ComponentMeta(name="counter", category="test", lifecycle="CORE")

            def __call__(self, inner_ctx):
                call_count[0] += 1
                return pd.DataFrame({"count": [call_count[0]]})

        registry.register(CounterComp())
        b = PipelineBuilder()
        b.add("counter")

        # First run
        r1 = b.run(ctx)
        assert r1.has_panel("counter")
        first_count = call_count[0]

        # Second run — should use cache
        r2 = b.run(ctx)
        assert call_count[0] == first_count  # not incremented
        assert r2.has_panel("counter")

        # Clear cache
        b.clear_cache()
        r3 = b.run(ctx)
        assert call_count[0] == first_count + 1  # re-executed

    def test_periphery_no_cache(self, ctx: Context) -> None:
        call_count = [0]

        class PeriCounter(ComponentBase):
            meta = ComponentMeta(
                name="peri_counter", category="test", lifecycle="PERIPHERY"
            )

            def __call__(self, inner_ctx):
                call_count[0] += 1
                return pd.DataFrame({"count": [call_count[0]]})

        registry.register(PeriCounter())
        b = PipelineBuilder()
        b.add("peri_counter")

        b.run(ctx)
        c1 = call_count[0]
        b.run(ctx)
        assert call_count[0] == c1 + 1  # never cached

    def test_cache_disabled(self, ctx: Context) -> None:
        call_count = [0]

        class SimpleCounter(ComponentBase):
            meta = ComponentMeta(
                name="simple_counter", category="test", lifecycle="CORE"
            )

            def __call__(self, inner_ctx):
                call_count[0] += 1
                return pd.DataFrame({"count": [call_count[0]]})

        registry.register(SimpleCounter())
        b = PipelineBuilder()
        b.add("simple_counter")
        b.cache_enabled = False

        b.run(ctx)
        c1 = call_count[0]
        b.run(ctx)
        assert call_count[0] == c1 + 1  # re-executed despite CORE
