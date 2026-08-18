"""End-to-end integration test for the full evaluation pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

# Pre-mock backtesting to prevent data layer deadlock when importing reporting
sys.modules.setdefault("analysis_v2.backtesting", mock.MagicMock())
sys.modules.setdefault("analysis_v2.backtesting.types", mock.MagicMock())

try:
    from analysis_v2.evaluation.reporting.factor_report import (
        FactorReport,
        FactorReportResult,
    )
    from analysis_v2.evaluation.unified_types import UnifiedConfig
    from analysis_v2.core.eval_config import QualityGateConfig
    from analysis_v2.evaluation.statistics.audit.trace import TraceResult
    from analysis_v2.evaluation.statistics.data_validation import validate_factor_data

    _HAVE_DEPS = True
except Exception:
    _HAVE_DEPS = False


def require_deps():
    if not _HAVE_DEPS:
        pytest.skip("Full pipeline deps unavailable (reporting deadlock)")


@pytest.fixture(scope="module")
def synthetic_factor_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic synthetic factor and price data."""
    np.random.seed(42)
    n_dates = 252
    n_stocks = 100
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    log_rets = np.random.randn(n_dates, n_stocks) * 0.02
    log_prices = np.cumsum(log_rets, axis=0)
    prices = 100.0 * np.exp(log_prices)
    price_df = pd.DataFrame(prices, index=dates, columns=symbols)
    fwd_ret = price_df.pct_change().shift(-1)
    noise = np.random.randn(n_dates, n_stocks) * 0.01
    factor = 0.15 * fwd_ret.values + noise
    factor_df = pd.DataFrame(factor, index=dates, columns=symbols)
    return factor_df, price_df


class TestFullPipeline:
    """End-to-end pipeline tests."""

    def test_run_basic(self, synthetic_factor_data):
        require_deps()
        factor, price = synthetic_factor_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_momentum"
        )
        result = report.run(run_backtest=False, run_trace=False)
        assert result.factor_name == "test_momentum"
        assert result.score is not None

    def test_summary(self, synthetic_factor_data):
        require_deps()
        factor, price = synthetic_factor_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        result = report.run(run_backtest=False, run_trace=False)
        df = result.summary()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "grade" in df.columns

    def test_to_dict(self, synthetic_factor_data):
        require_deps()
        factor, price = synthetic_factor_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        result = report.run(run_backtest=False, run_trace=False)
        d = result.to_dict()
        assert d["factor_name"] == "test_factor"
        json.dumps(d, default=str)

    def test_html_report(self, synthetic_factor_data):
        require_deps()
        factor, price = synthetic_factor_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        report.run(run_backtest=False, run_trace=False)
        html = report.create_full_sheet()
        assert isinstance(html, str)
        assert len(html) > 500

    def test_export_data(self, synthetic_factor_data, tmp_path):
        require_deps()
        factor, price = synthetic_factor_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        report.run(run_backtest=False, run_trace=False)
        paths = report.export_data(str(tmp_path))
        assert len(paths) > 0

    def test_to_html_file(self, synthetic_factor_data, tmp_path):
        require_deps()
        factor, price = synthetic_factor_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        report.run(run_backtest=False, run_trace=False)
        html_path = str(tmp_path / "report.html")
        report.to_html(html_path)
        assert Path(html_path).exists()

    def test_to_json_file(self, synthetic_factor_data, tmp_path):
        require_deps()
        factor, price = synthetic_factor_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="test_factor"
        )
        report.run(run_backtest=False, run_trace=False)
        json_path = str(tmp_path / "result.json")
        report.to_json(json_path)
        assert Path(json_path).exists()
        data = json.loads(Path(json_path).read_text())
        assert data["factor_name"] == "test_factor"

    def test_data_validation(self, synthetic_factor_data):
        require_deps()
        factor, _price = synthetic_factor_data
        result = validate_factor_data(factor, factor_name="test")
        assert result.passed

    def test_trace(self, synthetic_factor_data):
        require_deps()
        factor, price = synthetic_factor_data
        report = FactorReport(
            factor_data=factor, price_data=price, factor_name="trace_test"
        )
        report.run(run_backtest=False)
        t = report.trace(date=str(factor.index[len(factor) // 2])[:10], n_quantiles=3)
        assert isinstance(t, TraceResult)
