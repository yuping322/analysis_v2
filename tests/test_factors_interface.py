"""PanelFactor + FactorEngine 统一因子接口测试"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.panel import PanelData
from analysis_v2.factors.interface import (
    ExpressionPanelFactor,
    FactorEngine,
    PanelFactor,
)


@pytest.fixture
def sample_panel() -> PanelData:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    rows = []
    for sym in ["A", "B", "C"]:
        for i, d in enumerate(dates):
            rows.append({
                "date": d,
                "symbol": sym,
                "open": 100.0 + i * 5.0 + (0 if sym == "A" else 10 if sym == "B" else 20),
                "high": 101.0 + i * 5.0 + (0 if sym == "A" else 10 if sym == "B" else 20),
                "low": 99.0 + i * 5.0 + (0 if sym == "A" else 10 if sym == "B" else 20),
                "close": 100.0 + i * 5.0 + (0 if sym == "A" else 10 if sym == "B" else 20),
                "volume": 1000 + i * 10,
            })
    return PanelData(pd.DataFrame(rows))


class TestPanelFactor:
    def test_concrete_factor(self, sample_panel: PanelData):
        class Momentum(PanelFactor):
            name = "mom_3"
            category = "momentum"
            min_history = 3

            def compute(self, panel: PanelData) -> PanelData:
                close = panel.get("close")
                result = panel.groupby_symbol()["close"].transform(
                    lambda x: x.pct_change(2)
                )
                return panel.assign(self.name, result.to_numpy())

        factor = Momentum()
        assert factor.name == "mom_3"
        assert factor.category == "momentum"

        result = factor.compute(sample_panel)
        assert isinstance(result, PanelData)
        assert "mom_3" in result.fields
        assert result.shape[0] == sample_panel.shape[0]

    def test_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            PanelFactor()  # type: ignore

    def test_repr(self):
        class TestFactor(PanelFactor):
            name = "test"
            category = "test_cat"
            def compute(self, panel: PanelData) -> PanelData:
                return panel
        f = TestFactor()
        r = repr(f)
        assert "TestFactor" in r
        assert "test" in r


class TestExpressionPanelFactor:
    def test_simple_expression(self, sample_panel: PanelData):
        f = ExpressionPanelFactor(
            name="mom_1d",
            expression="close / close.shift(1) - 1",
        )
        result = f.compute(sample_panel)
        assert isinstance(result, PanelData)
        assert "mom_1d" in result.fields
        assert result.shape[0] == sample_panel.shape[0]
        assert result.fields == ["mom_1d"]

    def test_name_category(self):
        f = ExpressionPanelFactor(
            name="test_factor",
            expression="close * 2",
            category="custom",
        )
        assert f.name == "test_factor"
        assert f.category == "custom"


class TestFactorEngine:
    def test_compute_single(self, sample_panel: PanelData):
        engine = FactorEngine()

        class DummyFactor(PanelFactor):
            name = "dummy"
            category = "test"
            def compute(self, panel: PanelData) -> PanelData:
                return panel.assign("dummy", panel.get("close") * 2)

        result = engine.compute_single(DummyFactor(), sample_panel)
        assert isinstance(result, PanelData)
        assert "dummy" in result.fields

    def test_compute_batch(self, sample_panel: PanelData):
        engine = FactorEngine()

        class F1(PanelFactor):
            name = "f1"
            category = "test"
            def compute(self, panel: PanelData) -> PanelData:
                return panel.assign("f1", panel.get("close"))

        class F2(PanelFactor):
            name = "f2"
            category = "test"
            def compute(self, panel: PanelData) -> PanelData:
                return panel.assign("f2", panel.get("volume"))

        results = engine.compute_batch([F1(), F2()], sample_panel)
        assert isinstance(results, dict)
        assert "f1" in results
        assert "f2" in results
        assert "f1" in results["f1"].fields
        assert "f2" in results["f2"].fields

    def test_compute_batch_collect_errors(self, sample_panel: PanelData):
        engine = FactorEngine()

        class GoodFactor(PanelFactor):
            name = "good"
            category = "test"
            def compute(self, panel: PanelData) -> PanelData:
                return panel.assign("good", panel.get("close"))

        class BadFactor(PanelFactor):
            name = "bad"
            category = "test"
            def compute(self, panel: PanelData) -> PanelData:
                raise ValueError("intentional failure")

        out = engine.compute_batch(
            [GoodFactor(), BadFactor()], sample_panel, collect_errors=True
        )
        assert isinstance(out, dict)
        assert "results" in out
        assert "errors" in out
        assert "good" in out["results"]
        assert len(out["errors"]) == 1
        assert out["errors"][0]["factor"] == "bad"

    def test_compute_batch_no_collect_errors(self, sample_panel: PanelData):
        engine = FactorEngine()

        class BadFactor(PanelFactor):
            name = "bad"
            category = "test"
            def compute(self, panel: PanelData) -> PanelData:
                raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            engine.compute_batch([BadFactor()], sample_panel)
