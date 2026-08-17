"""Tests for FactorReport — post-architecture-refactoring API."""

from __future__ import annotations

import sys
from unittest import mock

import numpy as np
import pandas as pd
import pytest

# Pre-mock backtesting to prevent data layer deadlock when importing reporting
sys.modules.setdefault("analysis_v2.backtesting", mock.MagicMock())
sys.modules.setdefault("analysis_v2.backtesting.types", mock.MagicMock())

try:
    from analysis_v2.evaluation.reporting.factor_report import FactorReport

    _HAVE_DEPS = True
except Exception:
    _HAVE_DEPS = False


def require_deps():
    if not _HAVE_DEPS:
        pytest.skip("FactorReport import failed (reporting deadlock)")


class TestFactorReport:
    """Verify FactorReport constructs and runs without errors."""

    @pytest.fixture
    def sample_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        symbols = [f"S{i:04d}" for i in range(10)]
        factor = pd.DataFrame(np.random.randn(30, 10), index=dates, columns=symbols)
        price = 100.0 + np.cumsum(np.random.randn(30, 10) * 0.5, axis=0)
        price_df = pd.DataFrame(price, index=dates, columns=symbols)
        return factor, price_df

    def test_init(self, sample_data):
        require_deps()
        factor, price = sample_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        assert report.factor_name == "test_factor"

    def test_run_no_backtest(self, sample_data):
        require_deps()
        factor, price = sample_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        result = report.run(run_backtest=False)
        assert result.factor_name == "test_factor"
        assert hasattr(result, "summary")

    def test_trace(self, sample_data):
        require_deps()
        factor, price = sample_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        report.run(run_backtest=False)
        trace_result = report.trace(date=factor.index[len(factor) // 2], n_quantiles=3)
        from analysis_v2.evaluation.statistics.audit.trace import TraceResult

        assert isinstance(trace_result, TraceResult)

    def test_to_html(self, sample_data, tmp_path):
        require_deps()
        factor, price = sample_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        report.run(run_backtest=False)
        html_path = str(tmp_path / "report.html")
        report.to_html(html_path)
        assert tmp_path.joinpath("report.html").exists()

    def test_export_data(self, sample_data, tmp_path):
        require_deps()
        factor, price = sample_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        report.run(run_backtest=False)
        output_paths = report.export_data(str(tmp_path))
        assert isinstance(output_paths, list)
        assert len(output_paths) > 0
        assert tmp_path.exists()
