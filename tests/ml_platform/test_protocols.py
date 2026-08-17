"""Tests for platform protocols — Component / Context / Order."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from analysis_v2.core.component import (
    ComponentBase,
    ComponentMeta,
    Lifecycle,
    _validate_meta,
    component,
)
from analysis_v2.ml.platform.protocols.context import (
    CalendarProtocol,
    Context,
    PanelMeta,
    RegimeState,
)
from analysis_v2.ml.platform.protocols.order import (
    Order,
    OrderType,
    Side,
    TargetPosition,
)

TZ = timezone.utc


class TestLifecycle:
    def test_values(self) -> None:
        assert Lifecycle.CORE.value == "CORE"
        assert Lifecycle.EXPERIMENTAL.value == "EXPERIMENTAL"
        assert Lifecycle.PERIPHERY.value == "PERIPHERY"

    def test_from_string(self) -> None:
        assert Lifecycle("CORE") == Lifecycle.CORE
        assert Lifecycle("EXPERIMENTAL") == Lifecycle.EXPERIMENTAL

    def test_invalid_string_raises(self) -> None:
        with pytest.raises(ValueError, match="INVALID"):
            Lifecycle("INVALID")


class TestComponentMeta:
    def test_minimal(self) -> None:
        meta = ComponentMeta(name="test", category="primitive", lifecycle="CORE")
        assert meta.name == "test"
        assert meta.lifecycle == "CORE"

    def test_full(self) -> None:
        meta = ComponentMeta(
            name="full_test",
            category="factor",
            lifecycle=Lifecycle.EXPERIMENTAL,
            description="a test",
            tags=("a", "b"),
            version="1.0.0",
            depends_on=("other",),
        )
        assert meta.tags == ("a", "b")
        assert meta.depends_on == ("other",)


class TestValidateMeta:
    def test_valid(self) -> None:
        class Good(ComponentBase):
            meta = ComponentMeta(name="good", category="primitive", lifecycle="CORE")

            def __call__(self, ctx):
                return pd.DataFrame()

        assert Good.meta.name == "good"

    def test_missing_name_raises(self) -> None:
        with pytest.raises(TypeError, match="name is required"):

            class BadName(ComponentBase):
                meta = ComponentMeta(name="", category="primitive", lifecycle="CORE")

    def test_missing_category_raises(self) -> None:
        with pytest.raises(TypeError, match="category is required"):

            class BadCat(ComponentBase):
                meta = ComponentMeta(name="x", category="", lifecycle="CORE")

    def test_invalid_lifecycle_raises(self) -> None:
        with pytest.raises(TypeError, match="lifecycle must be one of"):

            class BadLC(ComponentBase):
                meta = ComponentMeta(
                    name="x", category="primitive", lifecycle="INVALID"
                )

    def test_abstract_base_no_error(self) -> None:
        class Abstract(ComponentBase):
            pass

        assert Abstract.__dict__.get("meta") is None


class TestComponentDecorator:
    def test_decorator_attaches_meta(self) -> None:
        @component(name="my_fn", category="signal", lifecycle="CORE")
        def my_fn(ctx):
            return pd.DataFrame()

        assert my_fn.meta.name == "my_fn"
        assert my_fn.meta.lifecycle == Lifecycle.CORE

    def test_decorator_inherits_docstring(self) -> None:
        @component(name="doc_test", category="primitive")
        def fn_with_doc(ctx):
            """I have a docstring."""
            return pd.DataFrame()

        assert "docstring" in fn_with_doc.meta.description

    def test_decorator_empty_docstring(self) -> None:
        @component(name="no_doc", category="primitive")
        def fn_no_doc(ctx):
            return pd.DataFrame()

        assert fn_no_doc.meta.description == ""


class TestContext:
    def test_defaults(self) -> None:
        ctx = Context()
        assert ctx.run_id == ""
        assert ctx.panels == {}

    def test_panel_access(self) -> None:
        df = pd.DataFrame({"a": [1, 2]})
        ctx = Context(panels={"data": (df, PanelMeta(name="data"))})
        assert ctx.panel("data") is df
        assert ctx.panel_meta("data").name == "data"

    def test_has_panel(self) -> None:
        df = pd.DataFrame()
        ctx = Context(panels={"x": (df, PanelMeta(name="x"))})
        assert ctx.has_panel("x")
        assert not ctx.has_panel("y")

    def test_missing_panel_raises(self) -> None:
        ctx = Context()
        with pytest.raises(KeyError):
            ctx.panel("nonexistent")

    def test_derive_creates_new(self) -> None:
        ctx1 = Context(run_id="A")
        ctx2 = ctx1.derive(run_id="B")
        assert ctx1.run_id == "A"
        assert ctx2.run_id == "B"
        assert ctx1 is not ctx2

    def test_with_panel(self) -> None:
        ctx1 = Context()
        df = pd.DataFrame()
        ctx2 = ctx1.with_panel("price", df, frequency="1d")
        assert ctx2.has_panel("price")
        assert not ctx1.has_panel("price")
        assert ctx2.panel_meta("price").frequency == "1d"

    def test_immutable(self) -> None:
        ctx = Context()
        with pytest.raises(AttributeError):
            ctx.panels = {}

    def test_regime_mutable(self) -> None:
        ctx = Context()
        ctx.regime.regime_name = "bull"
        assert ctx.regime.regime_name == "bull"


class TestCalendarProtocol:
    def test_stub_works(self) -> None:
        class StubCalendar:
            def is_trading_day(self, dt: datetime) -> bool:
                return True

            def next_trading_day(self, dt: datetime) -> datetime:
                return dt

            def prev_trading_day(self, dt: datetime) -> datetime:
                return dt

            def trading_days(self, start: datetime, end: datetime) -> list[datetime]:
                return [start]

        cal = StubCalendar()
        d = datetime(2024, 1, 1, tzinfo=TZ)
        assert isinstance(cal, CalendarProtocol)
        assert cal.is_trading_day(d)
        assert cal.next_trading_day(d)
        assert len(cal.trading_days(d, datetime(2024, 1, 5, tzinfo=TZ))) == 1


class TestOrder:
    def test_minimal(self) -> None:
        o = Order(instrument="000001.SZ", side=Side.BUY)
        assert o.instrument == "000001.SZ"
        assert o.quantity == 0
        assert o.order_type == OrderType.MARKET

    def test_target_position(self) -> None:
        tp = TargetPosition(instrument="000001.SZ", target_shares=100)
        assert tp.target_shares == 100
        assert tp.target_weight == 0.0
