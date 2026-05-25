import pandas as pd
import pytest
from analysis_v2.backtesting import BacktestRunner
from analysis_v2.backtesting.types import (
    BacktestConfig,
    UnifiedBacktestResult,
)


class TestBacktestRunner:
    def test_init_defaults(self):
        runner = BacktestRunner()
        assert runner.config.initial_capital == 1_000_000

    def test_init_with_config(self):
        config = BacktestConfig(initial_capital=500_000, commission=0.0005)
        runner = BacktestRunner(config)
        assert runner.config.initial_capital == 500_000
        assert runner.config.commission == 0.0005

    def test_no_input_raises(self):
        runner = BacktestRunner()
        with pytest.raises(ValueError, match="Must provide"):
            runner.run(pd.DataFrame())

    def test_to_unified_result_from_dict(self):
        runner = BacktestRunner()
        config = BacktestConfig()

        raw = {
            "equity_curve": pd.Series([1.0, 1.05, 1.02, 1.08]),
            "daily_returns": pd.Series([0.0, 0.05, -0.0286, 0.0588]),
        }
        result = runner._to_unified_result(raw, config)
        assert isinstance(result, UnifiedBacktestResult)
        assert result.total_return >= -0.01

    def test_to_unified_result_empty(self):
        runner = BacktestRunner()
        config = BacktestConfig()
        raw = {}
        result = runner._to_unified_result(raw, config)
        assert isinstance(result, UnifiedBacktestResult)
        assert result.total_return == 0.0
        assert result.daily_returns.empty
