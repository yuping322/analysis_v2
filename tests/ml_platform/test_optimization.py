"""Tests for vendored Optimization Components (v2/optimization/ → platform/components/optimization/).

Covers: OptimizationConfig, GridSearchOptimizer, OverfittingDetector,
PortfolioTuner, SensitivityAnalyzer, and utility functions.
"""

from __future__ import annotations

import json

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
        assert config.n_stocks == 50
        assert config.max_single_weight == 0.03
        assert config.validation_year == 2024

    def test_custom(self) -> None:
        config = OptimizationConfig(n_stocks=100, validation_year=2025)
        assert config.n_stocks == 100
        assert config.validation_year == 2025


# =========================================================================
# GridSearchOptimizer
# =========================================================================


class TestGridSearchOptimizer:
    def test_init(self) -> None:
        opt = GridSearchOptimizer(config=OptimizationConfig())
        assert opt is not None

    def test_param_grid_default(self) -> None:
        """GridSearchOptimizer.define_param_grid returns default grid."""
        opt = GridSearchOptimizer(config=OptimizationConfig())
        grid = opt.define_param_grid()
        assert isinstance(grid, dict)
        assert "n_stocks" in grid
        assert "max_turnover" in grid


# =========================================================================
# OverfittingDetector
# =========================================================================


class TestOverfittingDetector:
    def test_init(self) -> None:
        det = OverfittingDetector(config=OptimizationConfig())
        assert det is not None

    def test_oos_decay_empty_df(self) -> None:
        """test_oos_decay on empty DataFrame returns dict with expected keys."""
        df = pd.DataFrame(columns=["date", "oof_prediction", "pchg"])
        det = OverfittingDetector(config=OptimizationConfig())
        result = det.test_oos_decay(df, df)
        assert isinstance(result, dict)
        assert "ic_verdict" in result
        assert "sharpe_verdict" in result


# =========================================================================
# PortfolioTuner
# =========================================================================


class TestPortfolioTuner:
    def test_init(self) -> None:
        tuner = PortfolioTuner(config=OptimizationConfig())
        assert tuner is not None

    def test_holding_sizes_empty(self) -> None:
        """test_holding_sizes on empty DataFrame returns DataFrame with expected rows."""
        df = pd.DataFrame(columns=["date", "oof_prediction", "pchg"])
        tuner = PortfolioTuner(config=OptimizationConfig())
        result = tuner.test_holding_sizes(df, sizes=[30, 50])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2


# =========================================================================
# SensitivityAnalyzer
# =========================================================================


class TestSensitivityAnalyzer:
    def test_init(self) -> None:
        ana = SensitivityAnalyzer(config=OptimizationConfig())
        assert ana is not None

    def test_parameter_ranges_default(self) -> None:
        """SensitivityAnalyzer.define_parameter_ranges returns expected ranges."""
        ana = SensitivityAnalyzer(config=OptimizationConfig())
        ranges = ana.define_parameter_ranges()
        assert isinstance(ranges, list)
        assert all(isinstance(r, ParameterRange) for r in ranges)
        assert len(ranges) > 0


# =========================================================================
# ParameterRange
# =========================================================================


class TestParameterRange:
    def test_default(self) -> None:
        pr = ParameterRange(name="n_stocks", values=[30, 40, 50])
        assert pr.name == "n_stocks"
        assert pr.values == [30, 40, 50]

    def test_with_description(self) -> None:
        pr = ParameterRange(
            name="max_turnover",
            values=[0.2, 0.3, 0.4],
            description="Maximum turnover",
        )
        assert pr.name == "max_turnover"
        assert len(pr.values) == 3
        assert pr.description == "Maximum turnover"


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
        assert "ic_mean" in result


class TestCalculateICSeries:
    def test_basic(self) -> None:
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = [f"S{i}" for i in range(50)]
        rows = []
        for d in dates:
            for s in symbols:
                rows.append(
                    {
                        "date": d,
                        "stock_id": s,
                        "oof_prediction": np.random.randn(),
                        "pchg": np.random.randn() * 0.02,
                    }
                )
        df = pd.DataFrame(rows)
        result = calculate_ic_series(df)
        assert isinstance(result, pd.Series)
        assert len(result) > 0


class TestCalculatePortfolioMetrics:
    def test_basic(self) -> None:
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        symbols = [f"S{i}" for i in range(100)]
        rows = []
        for d in dates:
            for s in symbols:
                rows.append(
                    {
                        "date": d,
                        "stock_id": s,
                        "oof_prediction": np.random.randn(),
                        "pchg": np.random.randn() * 0.02,
                    }
                )
        df = pd.DataFrame(rows)
        result = calculate_portfolio_metrics(df)
        assert isinstance(result, dict)
        assert "sharpe" in result


class TestSaveResults:
    def test_roundtrip(self, tmp_path) -> None:
        data = {"test_key": 42, "nested": {"a": [1, 2, 3]}}
        path = tmp_path / "test_results.json"
        save_results(data, str(path))
        assert path.exists()
        loaded = json.loads(path.read_text())
        assert loaded["test_key"] == 42
        assert loaded["nested"]["a"] == [1, 2, 3]


class TestLoadPhaseData:
    def test_not_found(self) -> None:
        """Should raise FileNotFoundError for missing CSV files."""
        with pytest.raises(FileNotFoundError):
            load_phase_data("/nonexistent/path/file.csv")
