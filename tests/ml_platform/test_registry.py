"""Tests for ComponentRegistry."""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.core.component import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.registry import ComponentRegistry, RegistryError


# Helpers
class SimpleComp(ComponentBase):
    meta = ComponentMeta(name="simple", category="primitive", lifecycle="CORE")

    def __call__(self, ctx):
        return pd.DataFrame()


class ExpComp(ComponentBase):
    meta = ComponentMeta(name="exp_comp", category="factor", lifecycle="EXPERIMENTAL")

    def __call__(self, ctx):
        return pd.DataFrame()


class PeriComp(ComponentBase):
    meta = ComponentMeta(name="peri_comp", category="signal", lifecycle="PERIPHERY")

    def __call__(self, ctx):
        return pd.DataFrame()


@pytest.fixture
def reg() -> ComponentRegistry:
    r = ComponentRegistry()
    r.clear()
    return r


class TestComponentRegistry:
    def test_singleton(self) -> None:
        r1 = ComponentRegistry()
        r2 = ComponentRegistry()
        assert r1 is r2

    def test_register_and_get(self, reg: ComponentRegistry) -> None:
        comp = SimpleComp()
        reg.register(comp)
        assert reg.has("simple")
        assert reg.get("simple") is comp

    def test_get_missing_raises(self, reg: ComponentRegistry) -> None:
        with pytest.raises(RegistryError, match="not registered"):
            reg.get("nonexistent")

    def test_register_idempotent_same_lifecycle(self, reg: ComponentRegistry) -> None:
        c1 = SimpleComp()
        c2 = SimpleComp()
        reg.register(c1)
        reg.register(c2)  # should not raise
        assert reg.count == 1

    def test_register_different_lifecycle_raises(self, reg: ComponentRegistry) -> None:
        class C1(ComponentBase):
            meta = ComponentMeta(name="dup", category="primitive", lifecycle="CORE")

            def __call__(self, ctx):
                return pd.DataFrame()

        class C2(ComponentBase):
            meta = ComponentMeta(
                name="dup", category="primitive", lifecycle="EXPERIMENTAL"
            )

            def __call__(self, ctx):
                return pd.DataFrame()

        reg.register(C1())
        with pytest.raises(RegistryError, match="already registered"):
            reg.register(C2())

    def test_unregister(self, reg: ComponentRegistry) -> None:
        reg.register(SimpleComp())
        reg.unregister("simple")
        assert not reg.has("simple")

    def test_names(self, reg: ComponentRegistry) -> None:
        reg.register(SimpleComp())
        reg.register(ExpComp())
        reg.register(PeriComp())
        assert reg.names == ["exp_comp", "peri_comp", "simple"]

    def test_list_all(self, reg: ComponentRegistry) -> None:
        reg.register(SimpleComp())
        reg.register(ExpComp())
        all_ = reg.list()
        assert len(all_) == 2

    def test_list_by_category(self, reg: ComponentRegistry) -> None:
        reg.register(SimpleComp())
        reg.register(ExpComp())
        factors = reg.list(category="factor")
        assert len(factors) == 1
        assert factors[0].meta.name == "exp_comp"

    def test_list_by_lifecycle(self, reg: ComponentRegistry) -> None:
        reg.register(SimpleComp())
        reg.register(ExpComp())
        core = reg.list(lifecycle=Lifecycle.CORE)
        assert len(core) == 1
        assert core[0].meta.name == "simple"

    def test_list_sort_order(self, reg: ComponentRegistry) -> None:
        reg.register(PeriComp())
        reg.register(SimpleComp())
        reg.register(ExpComp())
        all_ = reg.list()
        assert [c.meta.name for c in all_] == ["simple", "exp_comp", "peri_comp"]

    def test_clear(self, reg: ComponentRegistry) -> None:
        reg.register(SimpleComp())
        reg.clear()
        assert reg.count == 0
