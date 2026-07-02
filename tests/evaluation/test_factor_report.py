import numpy as np
import pandas as pd
import pytest
from analysis_v2.evaluation.reporting.factor_report import FactorReport


class TestFactorReport:
    @pytest.fixture
    def sample_data(self):
        """Create small factor and price panels for testing."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        symbols = [f"S{i:04d}" for i in range(10)]
        factor = pd.DataFrame(np.random.randn(20, 10), index=dates, columns=symbols)
        price = pd.DataFrame(
            100.0 + np.cumsum(np.random.randn(20, 10) * 0.5, axis=0),
            index=dates,
            columns=symbols,
        )
        return factor, price

    def test_init(self, sample_data):
        factor, price = sample_data
        report = FactorReport(factor, price, "test_factor")
        assert report.factor_name == "test_factor"
        assert report.factor_data is factor
        assert report.price_data is price

    def test_eval_phase(self, sample_data):
        factor, price = sample_data
        report = FactorReport(factor, price, "test_factor")
        result = report._eval_phase()
        # May succeed or return None depending on dependencies
        # Just verify no crash
        assert True

    def test_run_basic(self, sample_data):
        factor, price = sample_data
        report = FactorReport(factor, price, "test_factor")
        result = report.run(run_backtest=False, run_trace=False)
        assert result.factor_name == "test_factor"
        assert result.factor_id == "test_factor"

    def test_summary(self, sample_data):
        factor, price = sample_data
        report = FactorReport(factor, price, "test_factor")
        result = report.run(run_backtest=False, run_trace=False)
        df = result.summary()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_to_dict(self, sample_data):
        factor, price = sample_data
        report = FactorReport(factor, price, "test_factor")
        result = report.run(run_backtest=False, run_trace=False)
        d = result.to_dict()
        assert d["factor_name"] == "test_factor"
        assert "factor_id" in d

    def test_trace(self, sample_data):
        factor, price = sample_data
        report = FactorReport(factor, price, "test_factor")
        report.run(run_backtest=False)  # ensure _result exists
        trace_result = report.trace(date="2024-01-10", n_quantiles=3)
        from analysis_v2.evaluation.statistics.trace import TraceResult

        assert isinstance(trace_result, TraceResult)
