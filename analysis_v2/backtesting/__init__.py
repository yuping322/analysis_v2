"""Backtesting module — single and multi-factor backtesting."""
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.metrics import calculate_metrics, BacktestMetrics, PeriodBreakdown, RollingMetrics, calculate_period_breakdown, calculate_rolling_metrics
from analysis_v2.backtesting.multi_factor import multi_factor_backtest
from analysis_v2.backtesting.comparison import compare_strategies, strategies_to_dataframe, run_batch_backtest, BatchResult
from analysis_v2.backtesting.trade_analyzer import RoundTrip, TradeAnalysisResult, rebuild_round_trips, analyze_trades
from analysis_v2.backtesting.statistical_tests import SignificanceResult, bootstrap_sharpe_ci, bootstrap_annual_return_ci, calculate_significance, sensitivity_analysis
from analysis_v2.backtesting.validation import BacktestValidator, ValidationError
from analysis_v2.backtesting.position import PositionAnalysisResult, analyze_positions_from_trades, compute_holdings_snapshot
from analysis_v2.types_integration import BacktestResult

__all__ = [
    "single_factor_backtest",
    "multi_factor_backtest",
    "calculate_metrics",
    "BacktestMetrics",
    "PeriodBreakdown",
    "RollingMetrics",
    "calculate_period_breakdown",
    "calculate_rolling_metrics",
    "BacktestResult",
    "compare_strategies",
    "strategies_to_dataframe",
    "run_batch_backtest",
    "BatchResult",
    "RoundTrip",
    "TradeAnalysisResult",
    "rebuild_round_trips",
    "analyze_trades",
    "SignificanceResult",
    "bootstrap_sharpe_ci",
    "bootstrap_annual_return_ci",
    "calculate_significance",
    "sensitivity_analysis",
    "BacktestValidator",
    "ValidationError",
    "PositionAnalysisResult",
    "analyze_positions_from_trades",
    "compute_holdings_snapshot",
]
