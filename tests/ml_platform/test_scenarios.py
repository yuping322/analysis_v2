"""Tests for ScenarioLoader — YAML → PipelineBuilder."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform import registry
from analysis_v2.ml.platform.scenarios import ScenarioError, ScenarioLoader


@pytest.fixture(autouse=True)
def _clean_registry() -> None:
    registry.clear()


@pytest.fixture
def strategy_yaml() -> str:
    return """
meta:
  name: test_strategy
  version: "0.1.0"

panels:
  market_data:
    instrument_col: "instrument"
    time_col: "datetime"
    frequency: "1d"

components:
  - name: sma_20
    class_path: "analysis_v2.ml.platform.scenarios.demo_components.SMA20"
  - name: sma_50
    class_path: "analysis_v2.ml.platform.scenarios.demo_components.SMA50"
  - name: cross_signal
    class_path: "analysis_v2.ml.platform.scenarios.demo_components.CrossSignal"

pipeline:
  - name: sma_20
  - name: sma_50
  - name: cross_signal
    depends_on: [sma_20, sma_50]
"""


@pytest.fixture
def sample_df() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    idx = pd.MultiIndex.from_product(
        [["A", "B"], dates], names=["instrument", "datetime"]
    )
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(20).reshape(10, 2), axis=0).ravel()
    return pd.DataFrame({"close": prices}, index=idx)


class TestScenarioLoader:
    def test_load_from_file(self, strategy_yaml: str, sample_df: pd.DataFrame) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(strategy_yaml)
            tmp_path = f.name

        try:
            loader = ScenarioLoader()
            builder = loader.load(tmp_path)
            assert builder.steps == ["sma_20", "sma_50", "cross_signal"]
            assert builder.order == ["sma_20", "sma_50", "cross_signal"]
        finally:
            Path(tmp_path).unlink()

    def test_build_context(self, strategy_yaml: str, sample_df: pd.DataFrame) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(strategy_yaml)
            tmp_path = f.name

        try:
            loader = ScenarioLoader()
            ctx = loader.build_context(tmp_path, market_data=sample_df)
            assert ctx.has_panel("market_data")
            assert ctx.panel("market_data") is sample_df
            assert ctx.run_id == "test_strategy"
        finally:
            Path(tmp_path).unlink()

    def test_missing_panel_raises(self, strategy_yaml: str) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(strategy_yaml)
            tmp_path = f.name

        try:
            loader = ScenarioLoader()
            with pytest.raises(ScenarioError, match="Required panel"):
                loader.build_context(tmp_path)
        finally:
            Path(tmp_path).unlink()

    def test_file_not_found(self) -> None:
        loader = ScenarioLoader()
        with pytest.raises(ScenarioError, match="not found"):
            loader.load("nonexistent.yaml")

    def test_full_run(self, strategy_yaml: str, sample_df: pd.DataFrame) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(strategy_yaml)
            tmp_path = f.name

        try:
            loader = ScenarioLoader()
            builder = loader.load(tmp_path)
            ctx = loader.build_context(tmp_path, market_data=sample_df)
            result = builder.run(ctx)
            assert result.has_panel("sma_20")
            assert result.has_panel("sma_50")
            assert result.has_panel("cross_signal")
            cross = result.panel("cross_signal")
            assert "signal" in cross.columns
        finally:
            Path(tmp_path).unlink()

    def test_default_loader(self) -> None:
        from analysis_v2.ml.platform.scenarios import loader as default_loader

        assert isinstance(default_loader, ScenarioLoader)
