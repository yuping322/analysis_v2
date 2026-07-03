"""Tests for vendored Optimization Components (v2/optimization/ → platform/components/optimization/).

Covers: OptimizationConfig, GridSearchOptimizer, OverfittingDetector,
PortfolioTuner, SensitivityAnalyzer, and utility functions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.optimization import (
    GridSearchOptimizer,
    OptimizationConfig,
    OverfittingDetector,
    ParameterRange,
    PortfolioTuner,
    SensitivityAnalyzer,
    calculate_ic_metrics,
    calculate_ic_series,
    calculate_portfolio_metrics,
    load_phase_data,
    load_predictions,
    save_results,
)


# =========================================================================
# OptimizationConfig
# =========================================================================


class TestOptimizationConfig:
    def test_defaults(self) -> None:
        config = OptimizationConfig()
        assert config is not None
        assert hasattr(config, "param_grid")

    def test_custom(self) -> None:
        config = OptimizationConfig(
            param_grid={"lr": [0.01, 0.1]},
            cv_folds=5,
        )
        assert config.param_grid["lr"] == [0.01, 0.1]
        assert config.cv_folds == 5


# =========================================================================
# GridSearchOptimizer
# =========================================================================


class TestGridSearchOptimizer:
    def test_init(self) -> None:
        opt = GridSearchOptimizer()
        assert opt is not None

    def test_with_dummy_data(self) -> None:
        """Grid search on dummy predictions data."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = [f"S{i}" for i in range(50)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        preds = pd.DataFrame({"pred": np.random.randn(len(idx))}, index=idx)
        returns = pd.DataFrame({"ret": np.random.randn(len(idx)) * 0.02}, index=idx)

        opt = GridSearchOptimizer()
        grid = {
            "top_k": [10, 20],
            "max_weight": [0.05, 0.1],
        }
        result = opt.search(grid, preds, returns)
        assert isinstance(result, dict) or isinstance(result, pd.DataFrame)


# =========================================================================
# OverfittingDetector
# =========================================================================


class TestOverfittingDetector:
    def test_init(self) -> None:
        det = OverfittingDetector()
        assert det is not None

    def test_with_dummy_data(self) -> None:
        np.random.seed(42)
        is_ics = pd.Series(np.random.randn(100))
        oos_ics = pd.Series(np.random.randn(50))
        det = OverfittingDetector()
        result = det.detect(is_ics, oos_ics)
        assert isinstance(result, dict)


# =========================================================================
# PortfolioTuner
# =========================================================================


class TestPortfolioTuner:
    def test_init(self) -> None:
        tuner = PortfolioTuner()
        assert tuner is not None

    def test_with_dummy_data(self) -> None:
        np.random.seed(42)
        returns = pd.Series(np.random.randn(252) * 0.02)
        tuner = PortfolioTuner()
        result = tuner.tune(returns)
        assert isinstance(result, dict) or isinstance(result, pd.Series)


# =========================================================================
# SensitivityAnalyzer
# =========================================================================


class TestSensitivityAnalyzer:
    def test_init(self) -> None:
        ana = SensitivityAnalyzer()
        assert ana is not None

    def test_with_dummy_data(self) -> None:
        np.random.seed(42)
        n = 100
        params = pd.DataFrame({"lr": np.random.randn(n), "reg": np.random.randn(n)})
        metric = pd.Series(np.random.randn(n))
        ana = SensitivityAnalyzer()
        result = ana.analyze(params, metric)
        assert isinstance(result, dict) or result is not None


# =========================================================================
# ParameterRange
# =========================================================================


class TestParameterRange:
    def test_default(self) -> None:
        pr = ParameterRange(name="lr", low=0.0, high=1.0)
        assert pr.name == "lr"
        assert pr.low == 0.0
        assert pr.high == 1.0

    def test_grid(self) -> None:
        pr = ParameterRange(name="lr", low=0.0, high=1.0, n_steps=11)
        grid = pr.to_grid()
        assert len(grid) == 11
        assert grid[0] == 0.0
        assert grid[-1] == 1.0


# =========================================================================
# Utility functions
# =========================================================================


class TestCalculateICMetrics:
    def test_basic(self) -> None:
        np.random.seed(42)
        preds = pd.Series(np.random.randn(100))
        returns = pd.Series(np.random.randn(100))
        result = calculate_ic_metrics(preds, returns)
        assert isinstance(result, dict)
        assert "ic_mean" in result or "spearman" in result or "pearson" in result


class TestCalculateICSeries:
    def test_basic(self) -> None:
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = [f"S{i}" for i in range(50)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        preds = pd.Series(np.random.randn(len(idx)), index=idx)
        returns = pd.Series(np.random.randn(len(idx)), index=idx)
        result = calculate_ic_series(preds, returns)
        assert isinstance(result, pd.Series)


class TestCalculatePortfolioMetrics:
    def test_basic(self) -> None:
        np.random.seed(42)
        returns = pd.Series(np.random.randn(252))
        result = calculate_portfolio_metrics(returns)
        assert isinstance(result, dict)
        assert "sharpe" in result or "annualized_return" in result or "total_return" in result


class TestSaveResults:
    def test_roundtrip(self, tmp_path) -> None:
        data = {"test_key": 42, "nested": {"a": [1, 2, 3]}}
        path = tmp_path / "test_results.json"
        save_results(data, str(path))
        assert path.exists()
        import json
        loaded = json.loads(path.read_text())
        assert loaded["test_key"] == 42
        assert loaded["nested"]["a"] == [1, 2, 3]


class TestLoadPhaseData:
    def test_not_found(self) -> None:
        """Should handle missing files gracefully."""
        result = load_phase_data("/nonexistent/path/file.parquet")
        assert result is None
