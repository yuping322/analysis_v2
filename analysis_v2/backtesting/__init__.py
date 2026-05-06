"""Backtesting module — backtesting, portfolio analysis, and risk management.

Unified execution layer: backtesting engine + portfolio analysis + risk metrics.
(merged from backtesting/ + portfolio/ + risk/)
"""
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.metrics import calculate_metrics, BacktestMetrics, PeriodBreakdown, RollingMetrics, calculate_period_breakdown, calculate_rolling_metrics
from analysis_v2.backtesting.multi_factor import multi_factor_backtest
from analysis_v2.backtesting.comparison import compare_strategies, strategies_to_dataframe, run_batch_backtest, BatchResult
from analysis_v2.backtesting.trade_analyzer import RoundTrip, TradeAnalysisResult, rebuild_round_trips, analyze_trades
from analysis_v2.backtesting.statistical_tests import SignificanceResult, bootstrap_sharpe_ci, bootstrap_annual_return_ci, calculate_significance, sensitivity_analysis
from analysis_v2.backtesting.validation import BacktestValidator, ValidationError
from analysis_v2.backtesting.position import PositionAnalysisResult, analyze_positions_from_trades, compute_holdings_snapshot
from analysis_v2.core.types import BacktestResult

# Portfolio analysis (merged from portfolio/)
from analysis_v2.backtesting.analyzer import (
    calculate_industry_exposure, calculate_factor_exposure, optimize_weights,
    calculate_concentration, calculate_shannon_entropy, calculate_gini_coefficient,
    calculate_industry_rotation, calculate_diversification_metrics,
)
from analysis_v2.backtesting.structure_evolution import (
    StructureEvolution, calculate_hhi_time_series, calculate_structure_evolution,
)
from analysis_v2.backtesting.optimization import (
    OptimizationConstraints, OptimizationResult,
    mean_variance_optimization, risk_parity_optimization,
    black_litterman_optimization, compute_efficient_frontier,
)
from analysis_v2.backtesting.rebalancing import (
    RebalancingConfig, RebalancingTrade, RebalancingResult,
    calculate_rebalancing_trades, apply_rebalancing_schedule, threshold_rebalance,
)
from analysis_v2.backtesting.risk_decomp import (
    RiskDecomposition, StressTestResult,
    decompose_risk, factor_risk_decomposition, run_stress_test, monte_carlo_var,
)
from analysis_v2.backtesting.weights import (
    equal_weights, normalize_weight_scores, inverse_volatility_weights, inverse_covariance_weights,
)

# Risk management (merged from risk/)
from analysis_v2.backtesting.risk_volatility import (
    compute_volatility_summary, compute_volatility_adjusted_position,
    calculate_tail_ratio, calculate_downside_deviation,
)
from analysis_v2.backtesting.risk_drawdown import (
    compute_drawdown, compute_max_drawdown, compute_recovery_time,
    compute_absolute_drawdown, compute_max_absolute_drawdown,
    calculate_ulcer_index, calculate_ulcer_index_series,
)
from analysis_v2.backtesting.risk_position import kelly_criterion, risk_parity_position
from analysis_v2.backtesting.risk_benchmark import (
    BenchmarkComparison, calculate_benchmark_comparison,
    calculate_alpha_beta, calculate_information_ratio,
    calculate_capture_ratios, calculate_rolling_beta,
)

__all__ = [
    # Backtesting engine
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
    # Portfolio analysis
    "calculate_industry_exposure",
    "calculate_factor_exposure",
    "optimize_weights",
    "calculate_concentration",
    "calculate_shannon_entropy",
    "calculate_gini_coefficient",
    "calculate_industry_rotation",
    "calculate_diversification_metrics",
    "StructureEvolution",
    "calculate_hhi_time_series",
    "calculate_structure_evolution",
    "OptimizationConstraints",
    "OptimizationResult",
    "mean_variance_optimization",
    "risk_parity_optimization",
    "black_litterman_optimization",
    "compute_efficient_frontier",
    "RebalancingConfig",
    "RebalancingTrade",
    "RebalancingResult",
    "calculate_rebalancing_trades",
    "apply_rebalancing_schedule",
    "threshold_rebalance",
    "RiskDecomposition",
    "StressTestResult",
    "decompose_risk",
    "factor_risk_decomposition",
    "run_stress_test",
    "monte_carlo_var",
    "equal_weights",
    "normalize_weight_scores",
    "inverse_volatility_weights",
    "inverse_covariance_weights",
    # Risk management
    "compute_volatility_summary",
    "compute_volatility_adjusted_position",
    "calculate_tail_ratio",
    "calculate_downside_deviation",
    "compute_drawdown",
    "compute_max_drawdown",
    "compute_recovery_time",
    "compute_absolute_drawdown",
    "compute_max_absolute_drawdown",
    "calculate_ulcer_index",
    "calculate_ulcer_index_series",
    "kelly_criterion",
    "risk_parity_position",
    "BenchmarkComparison",
    "calculate_benchmark_comparison",
    "calculate_alpha_beta",
    "calculate_information_ratio",
    "calculate_capture_ratios",
    "calculate_rolling_beta",
]
