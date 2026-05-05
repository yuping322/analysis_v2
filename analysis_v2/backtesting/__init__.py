"""Backtesting module — single and multi-factor backtesting."""
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.metrics import calculate_metrics, BacktestMetrics
from analysis_v2.backtesting.multi_factor import multi_factor_backtest, equal_weight_scheme, ic_ir_weight_scheme
from analysis_v2.backtesting.comparison import compare_strategies, strategies_to_dataframe
from analysis_v2.types_integration import BacktestResult

__all__ = [
    "single_factor_backtest",
    "multi_factor_backtest",
    "calculate_metrics",
    "BacktestMetrics",
    "BacktestResult",
    "compare_strategies",
    "strategies_to_dataframe",
    "equal_weight_scheme",
    "ic_ir_weight_scheme",
]
