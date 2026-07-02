"""End-to-end integration test for the full evaluation pipeline.

Tests that FactorReport.run() → FactorReportResult → HTML report
works end-to-end with realistic synthetic data.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.reporting.factor_report import FactorReport


@pytest.fixture(scope="module")
def synthetic_factor_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic synthetic factor and price data.

    Creates a factor with moderate predictive power (IC ~0.1-0.15)
    so the full pipeline produces meaningful results.
    """
    np.random.seed(42)
    n_dates = 252
    n_stocks = 100
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]

    # Random walk prices
    log_rets = np.random.randn(n_dates, n_stocks) * 0.02
    log_prices = np.cumsum(log_rets, axis=0)
    prices = 100.0 * np.exp(log_prices)
    price_df = pd.DataFrame(prices, index=dates, columns=symbols)

    # Forward returns
    fwd_ret = price_df.pct_change().shift(-1)

    # Factor = 0.15 * fwd_return + noise → IC ~0.15
    noise = np.random.randn(n_dates, n_stocks) * 0.01
    factor = 0.15 * fwd_ret.values + noise
    factor_df = pd.DataFrame(factor, index=dates, columns=symbols)

    return factor_df, price_df


class TestFullPipeline:
    """End-to-end pipeline tests."""

    def test_run_basic(self, synthetic_factor_data):
        """Basic run: evaluation without backtest or trace."""
        factor, price = synthetic_factor_data
        report = FactorReport(factor, price, "test_momentum")
        result = report.run(run_backtest=False, run_trace=False)

        assert result.factor_name == "test_momentum"
        assert result.factor_id == "test_momentum"
        assert result.evaluation is not None
        assert result.quality_gate is not None
        assert result.evaluation.quality_gate is not None

        # IC analysis should be populated
        ic = result.evaluation.quality_gate.ic_analysis
        assert ic.ic_mean != 0.0
        assert ic.ic_std != 0.0
        assert ic.rolling_ic is not None
        assert len(ic.rolling_ic) > 0

        # Group analysis should be populated
        grp = result.evaluation.quality_gate.group_analysis
        assert grp.spread_return != 0.0
        assert grp.q_returns is not None
        assert len(grp.q_returns) > 0

        # Stability analysis should be populated
        stb = result.evaluation.quality_gate.stability_analysis
        assert stb.rolling_ic_mean != 0.0
        assert stb.turnover_ratio >= 0.0

        # Capacity analysis should be populated
        cap = result.evaluation.quality_gate.capacity_analysis
        assert cap.coverage_ratio > 0.0

        # Score should be computed
        assert result.score is not None
        assert result.score.total_score > 0
        assert result.score.grade in ("A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D")

        # FDR should be computed
        assert result.evaluation.fdr is not None

        # Overfitting should be computed
        assert result.evaluation.overfitting is not None

    def test_summary(self, synthetic_factor_data):
        """Summary DataFrame should be well-formed."""
        factor, price = synthetic_factor_data
        report = FactorReport(factor, price, "test_factor")
        result = report.run(run_backtest=False, run_trace=False)
        df = result.summary()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "ic_mean" in df.columns
        assert "ic_ir" in df.columns
        assert "spread_return" in df.columns
        assert "total_score" in df.columns
        assert "grade" in df.columns

    def test_to_dict(self, synthetic_factor_data):
        """to_dict should produce a JSON-serializable dict."""
        factor, price = synthetic_factor_data
        report = FactorReport(factor, price, "test_factor")
        result = report.run(run_backtest=False, run_trace=False)
        d = result.to_dict()
        assert d["factor_name"] == "test_factor"
        assert "factor_id" in d
        # Should be JSON-serializable
        json.dumps(d, default=str)

    def test_html_report(self, synthetic_factor_data):
        """HTML report should generate without error."""
        factor, price = synthetic_factor_data
        report = FactorReport(factor, price, "test_factor")
        result = report.run(run_backtest=False, run_trace=False)
        html = report.create_full_sheet()
        assert isinstance(html, str)
        assert len(html) > 500
        assert "<!DOCTYPE html>" in html
        assert "Factor Report" in html
        assert "IC Analysis" in html
        assert "Group Returns" in html
        assert "Factor Quality" in html

    def test_export_data(self, synthetic_factor_data, tmp_path):
        """Data export should produce CSV files."""
        factor, price = synthetic_factor_data
        report = FactorReport(factor, price, "test_factor")
        report.run(run_backtest=False, run_trace=False)
        paths = report.export_data(str(tmp_path))
        assert len(paths) > 0
        for p in paths:
            assert Path(p).exists()
            assert Path(p).suffix == ".csv"

    def test_to_html_file(self, synthetic_factor_data, tmp_path):
        """to_html should write a valid HTML file."""
        factor, price = synthetic_factor_data
        report = FactorReport(factor, price, "test_factor")
        report.run(run_backtest=False, run_trace=False)
        html_path = str(tmp_path / "report.html")
        report.to_html(html_path)
        assert Path(html_path).exists()
        content = Path(html_path).read_text(encoding="utf-8")
        assert "Factor Report" in content

    def test_to_json_file(self, synthetic_factor_data, tmp_path):
        """to_json should write a valid JSON file."""
        factor, price = synthetic_factor_data
        report = FactorReport(factor, price, "test_factor")
        report.run(run_backtest=False, run_trace=False)
        json_path = str(tmp_path / "result.json")
        report.to_json(json_path)
        assert Path(json_path).exists()
        data = json.loads(Path(json_path).read_text())
        assert data["factor_name"] == "test_factor"

    def test_cache(self, synthetic_factor_data, tmp_path):
        """Caching should return the same result."""
        factor, price = synthetic_factor_data
        report = FactorReport(factor, price, "cached_factor")
        report.enable_cache(tmp_path / "eval_cache")
        result1 = report.run(run_backtest=False, run_trace=False)

        # Second run should load from cache
        report2 = FactorReport(factor, price, "cached_factor")
        report2.enable_cache(tmp_path / "eval_cache")
        result2 = report2.run(run_backtest=False, run_trace=False)

        assert result1.factor_name == result2.factor_name
        assert result1.score.total_score == result2.score.total_score
        assert result1.evaluation.quality_gate.ic_analysis.ic_mean == \
               result2.evaluation.quality_gate.ic_analysis.ic_mean

    def test_data_validation(self, synthetic_factor_data):
        """Data validation should pass for good data."""
        factor, price = synthetic_factor_data
        from analysis_v2.evaluation.statistics.data_validation import validate_factor_data
        result = validate_factor_data(factor, factor_name="test")
        assert result.passed
        assert result.n_dates == 252
        assert result.n_stocks == 100
        assert result.nan_rate < 0.5

    def test_data_validation_fails_on_empty(self):
        """Data validation should fail on empty data."""
        from analysis_v2.evaluation.statistics.data_validation import validate_factor_data
        empty = pd.DataFrame()
        result = validate_factor_data(empty, factor_name="empty")
        assert not result.passed
        assert len(result.errors) > 0

    def test_data_validation_fails_on_constant(self):
        """Data validation should warn on constant columns."""
        from analysis_v2.evaluation.statistics.data_validation import validate_factor_data
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(20)]
        data = np.random.randn(100, 20)
        # Make 10 columns constant
        data[:, :10] = 1.0
        panel = pd.DataFrame(data, index=dates, columns=symbols)
        result = validate_factor_data(panel, factor_name="const_test")
        assert result.constant_columns >= 10
        assert len(result.warnings) > 0

    def test_config_propagation(self, synthetic_factor_data):
        """Config should be properly propagated to QualityGate."""
        from analysis_v2.core.eval_config import QualityGateConfig
        from analysis_v2.evaluation.reporting.factor_report import FactorReport
        from analysis_v2.evaluation.unified_types import UnifiedConfig

        factor, price = synthetic_factor_data
        config = UnifiedConfig(
            quality_gate=QualityGateConfig(
                ic={"min_periods": 50, "return_horizons": (1, 5, 20)}
            )
        )

        report = FactorReport(factor, price, "config_test", config=config)
        result = report.run(run_backtest=False, run_trace=False)

        assert result.evaluation is not None
        ic = result.evaluation.quality_gate.ic_analysis
        assert ic.ic_mean != 0.0

    def test_negative_factor(self):
        """A factor with negative IC should still produce valid results."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(30)]
        prices = pd.DataFrame(
            100.0 + np.cumsum(np.random.randn(100, 30) * 0.5, axis=0),
            index=dates, columns=symbols,
        )
        fwd_ret = prices.pct_change().shift(-1)
        noise = np.random.randn(100, 30) * 0.01
        factor = -0.2 * fwd_ret.values + noise
        factor_df = pd.DataFrame(factor, index=dates, columns=symbols)

        report = FactorReport(factor_df, prices, "negative_test")
        result = report.run(run_backtest=False, run_trace=False)
        assert result.evaluation is not None
        ic = result.evaluation.quality_gate.ic_analysis
        assert ic.ic_mean < 0  # Negative IC
        assert result.score is not None
        assert result.score.total_score > 0  # Still gets a score

    def test_trace(self, synthetic_factor_data):
        """Trace snapshot should work."""
        factor, price = synthetic_factor_data
        report = FactorReport(factor, price, "trace_test")
        report.run(run_backtest=False)
        trace_result = report.trace(
            date=str(factor.index[len(factor) // 2])[:10],
            n_quantiles=3,
        )
        from analysis_v2.evaluation.statistics.trace import TraceResult
        assert isinstance(trace_result, TraceResult)
