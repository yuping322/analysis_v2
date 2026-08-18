"""Integration tests — full pipeline from registration to execution."""

from __future__ import annotations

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


@pytest.fixture(autouse=True)
def _clean_registry() -> None:
    registry.clear()


def _make_pm(name: str = "market_data", freq: str = "1d") -> type:
    return type("PM", (), {"name": name, "frequency": freq})()


@pytest.fixture
def panel_ctx() -> Context:
    """Create a Context with a market_data panel: 2 stocks × 10 days."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    idx = pd.MultiIndex.from_product(
        [["A", "B"], dates], names=["instrument", "datetime"]
    )
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(20).reshape(10, 2), axis=0).ravel()
    df = pd.DataFrame({"close": prices}, index=idx)
    pm = _make_pm("market_data", "1d")
    return Context(panels={"market_data": (df, pm)})


# ------------------------------------------------------------------
# Realistic components
# ------------------------------------------------------------------


class SMAComponent(ComponentBase):
    meta = ComponentMeta(name="sma_20", category="primitive", lifecycle="CORE")

    def __call__(self, ctx: Context) -> pd.DataFrame:
        df = ctx.panel("market_data")
        grp = df["close"].groupby(level="instrument")
        sma = grp.transform(lambda x: x.rolling(3, min_periods=1).mean())
        return pd.DataFrame({"sma": sma}, index=df.index)


class SignalComponent(ComponentBase):
    meta = ComponentMeta(
        name="above_sma_signal",
        category="signal",
        lifecycle="CORE",
        depends_on=("sma_20",),
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        sma = ctx.panel("sma_20")
        signal = (md["close"] > sma["sma"]).astype(int)
        return pd.DataFrame({"signal": signal}, index=md.index)


class VolFilterComponent(ComponentBase):
    meta = ComponentMeta(
        name="volatility_filter",
        category="risk",
        lifecycle="EXPERIMENTAL",
        depends_on=("sma_20",),
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        ret = md["close"].groupby(level="instrument").pct_change()
        vol = ret.groupby(level="instrument").rolling(3, min_periods=1).std()
        vol = vol.reset_index(level=0, drop=True)
        high_vol = (vol > vol.median()).fillna(value=False).astype(int)
        return pd.DataFrame({"high_vol": high_vol}, index=md.index)


class ReportComponent(ComponentBase):
    meta = ComponentMeta(
        name="daily_report",
        category="report",
        lifecycle="PERIPHERY",
        depends_on=("above_sma_signal", "volatility_filter"),
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        sig = ctx.panel("above_sma_signal")
        md = ctx.panel("market_data")
        flt = (
            ctx.panel("volatility_filter")
            if ctx.has_panel("volatility_filter")
            else None
        )
        out = md[["close"]].copy()
        out["signal"] = sig["signal"]
        if flt is not None:
            out["high_vol"] = flt["high_vol"]
            out["trade"] = out["signal"] & (~out["high_vol"].astype(bool))
        else:
            out["trade"] = out["signal"]
        return out


class FailingReport(ComponentBase):
    meta = ComponentMeta(
        name="failing_report",
        category="report",
        lifecycle="PERIPHERY",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        msg = "report generation failed"
        raise ValueError(msg)


def _register_all() -> None:
    for comp in [
        SMAComponent(),
        SignalComponent(),
        VolFilterComponent(),
        ReportComponent(),
        FailingReport(),
    ]:
        registry.register(comp)


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------


class TestFullPipeline:
    def test_sma_runs(self, panel_ctx: Context) -> None:
        registry.register(SMAComponent())
        b = PipelineBuilder()
        b.add("sma_20")
        result = b.run(panel_ctx)
        assert result.has_panel("sma_20")
        sma = result.panel("sma_20")
        assert "sma" in sma.columns
        assert sma["sma"].iloc[0] == pytest.approx(
            panel_ctx.panel("market_data")["close"].iloc[0]
        )

    def test_signal_after_sma(self, panel_ctx: Context) -> None:
        _register_all()
        b = PipelineBuilder()
        b.add("sma_20")
        b.add("above_sma_signal", depends_on=["sma_20"])
        result = b.run(panel_ctx)
        assert result.has_panel("sma_20")
        assert result.has_panel("above_sma_signal")

    def test_full_with_experimental(self, panel_ctx: Context) -> None:
        _register_all()
        b = PipelineBuilder()
        b.add("sma_20")
        b.add("above_sma_signal", depends_on=["sma_20"])
        b.add("volatility_filter", depends_on=["sma_20"])
        b.add("daily_report", depends_on=["above_sma_signal", "volatility_filter"])
        result = b.run(panel_ctx)
        assert result.has_panel("daily_report")
        report = result.panel("daily_report")
        assert "trade" in report.columns
        assert "close" in report.columns

    def test_full_with_periphery_failure(self, panel_ctx: Context) -> None:
        _register_all()
        registry.register(FailingReport())
        b = PipelineBuilder()
        b.add("sma_20")
        b.add("above_sma_signal", depends_on=["sma_20"])
        b.add("failing_report", depends_on=["above_sma_signal"])
        result = b.run(panel_ctx)
        assert result.has_panel("sma_20")
        assert result.has_panel("above_sma_signal")
        assert not result.has_panel("failing_report")

    def test_lifecycle_filter_excludes_periphery(self, panel_ctx: Context) -> None:
        _register_all()
        b = PipelineBuilder()
        b.add("sma_20")
        b.add("above_sma_signal", depends_on=["sma_20"])
        b.add("daily_report", depends_on=["above_sma_signal"])
        result = b.run(panel_ctx, lifecycle_filter=Lifecycle.CORE)
        assert result.has_panel("sma_20")
        assert result.has_panel("above_sma_signal")
        assert not result.has_panel("daily_report")

    def test_caching_works_end_to_end(self, panel_ctx: Context) -> None:
        call_count = [0]

        class TrackedSMA(ComponentBase):
            meta = ComponentMeta(
                name="tracked_sma", category="primitive", lifecycle="CORE"
            )

            def __call__(self, inner_ctx: Context) -> pd.DataFrame:
                call_count[0] += 1
                df = inner_ctx.panel("market_data")
                grp = df["close"].groupby(level="instrument")
                sma = grp.transform(lambda x: x.rolling(3, min_periods=1).mean())
                return pd.DataFrame({"sma": sma}, index=df.index)

        registry.register(TrackedSMA())
        b = PipelineBuilder()
        b.add("tracked_sma")
        b.run(panel_ctx)
        assert call_count[0] == 1
        b.run(panel_ctx)
        assert call_count[0] == 1

    def test_cache_busts_on_new_panel(self) -> None:
        call_count = [0]

        class TrackedSMA(ComponentBase):
            meta = ComponentMeta(
                name="tracked_sma2", category="primitive", lifecycle="CORE"
            )

            def __call__(self, inner_ctx: Context) -> pd.DataFrame:
                call_count[0] += 1
                return pd.DataFrame({"sma": [1.0]})

        registry.register(TrackedSMA())
        pm_5m = _make_pm("data", "5m")
        pm_1d = _make_pm("data", "1d")
        ctx1 = Context(panels={"data": (pd.DataFrame({"x": [1]}), pm_5m)})
        ctx2 = Context(panels={"data": (pd.DataFrame({"x": [2]}), pm_1d)})

        b = PipelineBuilder()
        b.add("tracked_sma2")
        b.run(ctx1)
        assert call_count[0] == 1
        b.run(ctx2)
        assert call_count[0] == 2

    def test_topological_order(self, panel_ctx: Context) -> None:
        _register_all()
        b = PipelineBuilder()
        b.add("daily_report", depends_on=["above_sma_signal", "volatility_filter"])
        b.add("above_sma_signal", depends_on=["sma_20"])
        b.add("volatility_filter", depends_on=["sma_20"])
        b.add("sma_20")

        ordered = b.order
        assert ordered.index("sma_20") < ordered.index("above_sma_signal")
        assert ordered.index("sma_20") < ordered.index("volatility_filter")
        assert ordered.index("above_sma_signal") < ordered.index("daily_report")
        assert ordered.index("volatility_filter") < ordered.index("daily_report")


class TestEdgeCases:
    def test_empty_pipeline_returns_ctx_unchanged(self) -> None:
        ctx = Context(run_id="empty_test")
        b = PipelineBuilder()
        result = b.run(ctx)
        assert result.run_id == "empty_test"
        assert result.panels == {}

    def test_depends_on_from_meta(self, panel_ctx: Context) -> None:
        _register_all()
        b = PipelineBuilder()
        b.add("sma_20")
        b.add("above_sma_signal")
        result = b.run(panel_ctx)
        assert result.has_panel("sma_20")
        assert result.has_panel("above_sma_signal")

    def test_multiple_runs_same_builder(self, panel_ctx: Context) -> None:
        registry.register(SMAComponent())
        b = PipelineBuilder()
        b.add("sma_20")
        r1 = b.run(panel_ctx)
        assert r1.has_panel("sma_20")
        r2 = b.run(panel_ctx)
        assert r2.has_panel("sma_20")

    def test_clear_cache_between_runs(self, panel_ctx: Context) -> None:
        call_count = [0]

        class Counted(ComponentBase):
            meta = ComponentMeta(name="counted", category="primitive", lifecycle="CORE")

            def __call__(self, inner_ctx: Context) -> pd.DataFrame:
                call_count[0] += 1
                return pd.DataFrame({"v": [call_count[0]]})

        registry.register(Counted())
        b = PipelineBuilder()
        b.add("counted")
        b.run(panel_ctx)
        assert call_count[0] == 1
        b.clear_cache()
        b.run(panel_ctx)
        assert call_count[0] == 2
