import pandas as pd
import pytest
from analysis_v2.backtesting.types import (
    UnifiedBacktestResult,
    BacktestConfig,
    TradeAnalysis,
    BenchmarkComparison,
    PeriodBreakdown,
)


class TestBacktestConfig:
    def test_defaults(self):
        config = BacktestConfig()
        assert config.initial_capital == 1_000_000
        assert config.commission == 0.0003
        assert config.rebalance_freq == "M"


class TestUnifiedBacktestResult:
    def test_summary_shape(self):
        r = UnifiedBacktestResult(
            equity_curve=pd.Series([1.0, 1.1]),
            daily_returns=pd.Series([0.0, 0.1]),
            total_return=0.1,
            annual_return=0.1,
            volatility=0.2,
            sharpe_ratio=0.5,
            sortino_ratio=0.6,
            calmar_ratio=0.7,
            max_drawdown=-0.1,
            var_95=-0.02,
            cvar_95=-0.03,
            win_rate=0.6,
            profit_factor=1.5,
            turnover=0.3,
        )
        df = r.summary()
        assert len(df) == 1
        assert df["sharpe_ratio"].iloc[0] == 0.5

    def test_to_dict(self):
        r = UnifiedBacktestResult(
            equity_curve=pd.Series([1.0]),
            daily_returns=pd.Series([0.0]),
            total_return=0.0,
            annual_return=0.0,
            volatility=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            calmar_ratio=0.0,
            max_drawdown=0.0,
            var_95=0.0,
            cvar_95=0.0,
            win_rate=0.0,
            profit_factor=0.0,
            turnover=0.0,
        )
        d = r.to_dict()
        assert isinstance(d, dict)
        assert d["total_return"] == 0.0
