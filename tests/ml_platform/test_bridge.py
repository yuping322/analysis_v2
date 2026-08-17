"""Tests for PipelineBacktest bridge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform import (
    ComponentBase,
    ComponentMeta,
    Context,
    PipelineBuilder,
    registry,
)
from analysis_v2.ml.platform.bridge import PipelineBacktest

VECTORBT_AVAILABLE: bool
try:
    import vectorbt

    VECTORBT_AVAILABLE = True
except ImportError:
    VECTORBT_AVAILABLE = False


@pytest.fixture(autouse=True)
def _clean() -> None:
    registry.clear()


class SignalComp(ComponentBase):
    meta = ComponentMeta(name="signal_gen", category="signal", lifecycle="CORE")

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        close = md["close"]
        is_above = close > close.groupby(level="instrument").transform("mean")
        return pd.DataFrame({"signal": is_above.astype(int)}, index=close.index)


@pytest.fixture
def panel_ctx() -> Context:
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    idx = pd.MultiIndex.from_product(
        [["A", "B"], dates], names=["instrument", "datetime"]
    )
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(60).reshape(30, 2), axis=0).ravel()
    df = pd.DataFrame(
        {
            "open": prices,
            "high": prices * 1.02,
            "low": prices * 0.98,
            "close": prices,
            "volume": 1_000_000,
        },
        index=idx,
    )
    pm = type("PM", (), {"name": "market_data", "frequency": "1d"})()
    return Context(panels={"market_data": (df, pm)})


class TestPipelineBacktest:
    def test_backtest_object_created(self) -> None:
        bt = PipelineBacktest()
        assert bt is not None

    def test_backtest_importable(self) -> None:
        from analysis_v2.ml.platform import backtest as bt

        assert isinstance(bt, PipelineBacktest)

    @pytest.mark.skipif(not VECTORBT_AVAILABLE, reason="vectorbt not installed")
    def test_backtest_integration(self, panel_ctx: Context) -> None:
        registry.register(SignalComp())
        builder = PipelineBuilder()
        builder.add("signal_gen")

        bt = PipelineBacktest()
        result = bt.run(
            builder=builder,
            ctx=panel_ctx,
            signal_panel="signal_gen",
            signal_column="signal",
        )
        assert result is not None
        assert hasattr(result, "sharpe") or hasattr(result, "stats")

    def test_backtest_without_vectorbt_raises(self, panel_ctx: Context) -> None:
        if VECTORBT_AVAILABLE:
            pytest.skip("vectorbt is installed; cannot test ImportError")

        registry.register(SignalComp())
        builder = PipelineBuilder()
        builder.add("signal_gen")

        bt = PipelineBacktest()
        with pytest.raises(ImportError, match="vectorbt"):
            bt.run(
                builder=builder,
                ctx=panel_ctx,
                signal_panel="signal_gen",
            )
