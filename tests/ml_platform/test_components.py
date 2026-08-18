"""Tests for Component Library."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform import Context, registry
from analysis_v2.ml.platform.components import (
    Alpha158MA10,
    Alpha158MA5,
    Alpha158MACD,
    Alpha158RSI,
    BarraBeta,
    MomentumFactor,
    RSRSSignal,
    VolatilityFactor,
)


@pytest.fixture(autouse=True)
def _clean() -> None:
    registry.clear()


@pytest.fixture
def panel_ctx() -> Context:
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    idx = pd.MultiIndex.from_product(
        [["A", "B"], dates], names=["instrument", "datetime"]
    )
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(120).reshape(60, 2), axis=0).ravel()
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


class TestAlpha158MA5:
    def test_computes(self, panel_ctx: Context) -> None:
        comp = Alpha158MA5()
        result = comp(panel_ctx)
        assert isinstance(result, pd.DataFrame)
        assert "alpha158_ma5" in result.columns
        assert len(result) == 120  # 2 stocks × 60 days

    def test_lifecycle(self) -> None:
        assert Alpha158MA5.meta.lifecycle == "CORE"
        assert Alpha158MA5.meta.name == "alpha158_ma5"


class TestAlpha158MA10:
    def test_computes(self, panel_ctx: Context) -> None:
        comp = Alpha158MA10()
        result = comp(panel_ctx)
        assert isinstance(result, pd.DataFrame)
        assert "alpha158_ma10" in result.columns

    def test_registry_roundtrip(self, panel_ctx: Context) -> None:
        registry.register(Alpha158MA10())
        assert registry.has("alpha158_ma10")


class TestAlpha158RSI:
    def test_computes(self, panel_ctx: Context) -> None:
        comp = Alpha158RSI()
        result = comp(panel_ctx)
        assert isinstance(result, pd.DataFrame)
        assert "alpha158_rsi" in result.columns
        # RSI should be in [0, 100]
        vals = result["alpha158_rsi"].dropna()
        assert (vals >= 0).all()
        assert (vals <= 100).all()


class TestAlpha158MACD:
    def test_computes(self, panel_ctx: Context) -> None:
        comp = Alpha158MACD()
        result = comp(panel_ctx)
        assert isinstance(result, pd.DataFrame)
        assert "alpha158_macd" in result.columns


class TestMomentumFactor:
    def test_computes(self, panel_ctx: Context) -> None:
        comp = MomentumFactor()
        result = comp(panel_ctx)
        assert isinstance(result, pd.DataFrame)
        assert "momentum_12m" in result.columns

    def test_lifecycle_experimental(self) -> None:
        assert MomentumFactor.meta.lifecycle == "EXPERIMENTAL"


class TestVolatilityFactor:
    def test_computes(self, panel_ctx: Context) -> None:
        comp = VolatilityFactor()
        result = comp(panel_ctx)
        assert isinstance(result, pd.DataFrame)
        assert "volatility_20d" in result.columns


class TestBarraBeta:
    def test_computes(self, panel_ctx: Context) -> None:
        comp = BarraBeta()
        result = comp(panel_ctx)
        assert isinstance(result, pd.DataFrame)
        assert "barra_beta" in result.columns


class TestRSRSSignal:
    def test_computes(self, panel_ctx: Context) -> None:
        comp = RSRSSignal()
        result = comp(panel_ctx)
        assert isinstance(result, pd.DataFrame)
        assert "rsrs_signal" in result.columns

    def test_no_multindex_raises(self) -> None:
        df = pd.DataFrame({"high": [1, 2, 3], "low": [0.5, 1, 2]})
        pm = type("PM", (), {"name": "market_data", "frequency": "1d"})()
        ctx = Context(panels={"market_data": (df, pm)})
        comp = RSRSSignal()
        with pytest.raises((KeyError, TypeError)):
            comp(ctx)
