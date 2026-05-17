"""Backtesting module — backtesting, portfolio analysis, and risk management."""

from __future__ import annotations

# Portfolio analysis
from analysis_v2.backtesting.analyzer import (
    calculate_concentration,
    calculate_diversification_metrics,
    calculate_factor_exposure,
    calculate_gini_coefficient,
    calculate_industry_exposure,
    calculate_industry_rotation,
    calculate_shannon_entropy,
    optimize_weights,
)
from analysis_v2.backtesting.attribution import (
    BrinsonAttribution,
    FactorAttribution,
    brinson_attribution,
    compute_sector_weights_from_holdings,
    factor_attribution,
)
from analysis_v2.backtesting.comparison import (
    BatchResult,
    compare_strategies,
    run_batch_backtest,
    strategies_to_dataframe,
)
from analysis_v2.backtesting.data_prep import (
    align_data,
    extract_close_from_ohlcv,
    prepare_close,
    prepare_factor_wide,
)
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.execution import (
    ExecutionConfig,
    check_price_limit,
    check_volume_feasibility,
    identify_stock_type,
)
from analysis_v2.backtesting.framework import BacktestFramework
from analysis_v2.backtesting.market_impact import (
    estimate_market_impact,
    estimate_market_impact_series,
)
from analysis_v2.backtesting.metrics import (
    BacktestMetrics,
    PeriodBreakdown,
    RollingMetrics,
    calculate_metrics,
    calculate_period_breakdown,
    calculate_rolling_metrics,
)
from analysis_v2.backtesting.multi_factor import multi_factor_backtest
from analysis_v2.backtesting.optimization import (
    OptimizationConstraints,
    OptimizationResult,
    black_litterman_optimization,
    compute_efficient_frontier,
    ledoit_wolf_shrinkage,
    mean_variance_optimization,
    risk_parity_optimization,
)
from analysis_v2.backtesting.position import (
    PositionAnalysisResult,
    analyze_positions_from_trades,
    compute_holdings_snapshot,
)
from analysis_v2.backtesting.rebalancing import (
    RebalancingConfig,
    RebalancingResult,
    RebalancingTrade,
    apply_rebalancing_schedule,
    calculate_rebalancing_trades,
    threshold_rebalance,
)
from analysis_v2.backtesting.risk_benchmark import (
    BenchmarkComparison,
    calculate_alpha_beta,
    calculate_benchmark_comparison,
    calculate_capture_ratios,
    calculate_information_ratio,
    calculate_rolling_beta,
)
from analysis_v2.backtesting.risk_decomp import (
    RiskDecomposition,
    StressTestResult,
    decompose_risk,
    factor_risk_decomposition,
    monte_carlo_var,
    run_stress_test,
)
from analysis_v2.backtesting.risk_drawdown import (
    calculate_ulcer_index,
    calculate_ulcer_index_series,
    compute_absolute_drawdown,
    compute_drawdown,
    compute_max_absolute_drawdown,
    compute_max_drawdown,
    compute_recovery_time,
)
from analysis_v2.backtesting.risk_position import kelly_criterion, risk_parity_position

# Risk management
from analysis_v2.backtesting.risk_volatility import (
    calculate_downside_deviation,
    calculate_tail_ratio,
    compute_volatility_adjusted_position,
    compute_volatility_from_prices,
    compute_volatility_summary,
)
from analysis_v2.backtesting.signal_loader import (
    SignalLoader,
    SignalLoaderWithFilter,
)
from analysis_v2.backtesting.sparse_analysis import (
    SparseBacktestAnalysis,
    analyze_signal_frequency,
    analyze_sparse_backtest,
    compare_signal_days_ic,
    decompose_signal_timing,
)
from analysis_v2.backtesting.sparse_signal import (
    DirectSignalGenerator,
    EqualWeightAllocator,
    HoldingRecord,
    PortfolioState,
    SparseSignalGenerator,
    convert_stock_code,
    csv_signal_backtest,
    daily_hold_backtest,
    read_strategy_csvs,
    run_sparse_backtest,
)
from analysis_v2.backtesting.statistical_tests import (
    SignificanceResult,
    bootstrap_annual_return_ci,
    bootstrap_sharpe_ci,
    calculate_significance,
    sensitivity_analysis,
)
from analysis_v2.backtesting.structure_evolution import (
    StructureEvolution,
    calculate_hhi_time_series,
    calculate_structure_evolution,
)
from analysis_v2.backtesting.trade_analyzer import (
    RoundTrip,
    TradeAnalysisResult,
    analyze_trades,
    rebuild_round_trips,
)

# Strategy parameter search
from analysis_v2.backtesting.search_strategy import (
    SearchConfig,
    SearchResult,
    enumerate_templates,
    forward_selection,
    random_search,
)
# Strategy templates and registry
from analysis_v2.backtesting.strategies import (
    BaseStrategy,
    EqualWeightStrategy,
    FactorProfile,
    MarketCapWeightStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    MultiFactorLayeredStrategy,
    ProfileManager,
    RegimeAwareStrategy,
    SignalTimingStrategy,
    StrategyMetadata,
    StrategyRegistry,
    TopKRankStrategy,
    profile_to_strategy,
    strategy_registry,
)
# New exports from refactored modules
from analysis_v2.backtesting.types import (
    HoldingEntry,
    HoldingSnapshot,
    QuantileSignalGenerator,
    TradeRecord,
)
from analysis_v2.backtesting.validation import BacktestValidator, ValidationError
from analysis_v2.backtesting.walk_forward import (
    PurgedWalkForwardConfig,
    PurgedWalkForwardResult,
    WalkForwardConfig,
    WalkForwardResult,
    purged_walk_forward_backtest,
    purged_walk_forward_validation_report,
    walk_forward_backtest,
    walk_forward_validation_report,
)
from analysis_v2.backtesting.weights import (
    equal_weights,
    inverse_covariance_weights,
    inverse_volatility_weights,
    normalize_weight_scores,
)
from analysis_v2.core.types import (
    BacktestResult,
    FactorQualitySummary,
    SharedAnalysisConfig,
)

__all__ = [
    # Backtesting engine
    "single_factor_backtest",
    "multi_factor_backtest",
    "BacktestResult",
    # Metrics
    "calculate_metrics",
    "BacktestMetrics",
    "PeriodBreakdown",
    "RollingMetrics",
    "calculate_period_breakdown",
    "calculate_rolling_metrics",
    # Comparison
    "compare_strategies",
    "strategies_to_dataframe",
    "run_batch_backtest",
    "BatchResult",
    # Trade analysis
    "RoundTrip",
    "TradeAnalysisResult",
    "rebuild_round_trips",
    "analyze_trades",
    # Statistical tests
    "SignificanceResult",
    "bootstrap_sharpe_ci",
    "bootstrap_annual_return_ci",
    "calculate_significance",
    "sensitivity_analysis",
    # Validation
    "BacktestValidator",
    "ValidationError",
    # Position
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
    "ledoit_wolf_shrinkage",
    # Attribution
    "BrinsonAttribution",
    "FactorAttribution",
    "brinson_attribution",
    "factor_attribution",
    "compute_sector_weights_from_holdings",
    # Execution
    "ExecutionConfig",
    "check_price_limit",
    "check_volume_feasibility",
    "identify_stock_type",
    # Market impact
    "estimate_market_impact",
    "estimate_market_impact_series",
    # Walk-forward
    "WalkForwardConfig",
    "WalkForwardResult",
    "walk_forward_backtest",
    "walk_forward_validation_report",
    "PurgedWalkForwardConfig",
    "PurgedWalkForwardResult",
    "purged_walk_forward_backtest",
    "purged_walk_forward_validation_report",
    # Shared types
    "FactorQualitySummary",
    "SharedAnalysisConfig",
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
    # New types
    "TradeRecord",
    "HoldingEntry",
    "HoldingSnapshot",
    "QuantileSignalGenerator",
    "prepare_close",
    "prepare_factor_wide",
    "extract_close_from_ohlcv",
    "align_data",
    # Sparse signal backtesting
    "SparseSignalGenerator",
    "run_sparse_backtest",
    "csv_signal_backtest",
    "DirectSignalGenerator",
    "read_strategy_csvs",
    "convert_stock_code",
    "daily_hold_backtest",
    "EqualWeightAllocator",
    "HoldingRecord",
    "PortfolioState",
    "analyze_signal_frequency",
    "compare_signal_days_ic",
    "decompose_signal_timing",
    "analyze_sparse_backtest",
    "SparseBacktestAnalysis",
    # Signal loading
    "SignalLoader",
    "SignalLoaderWithFilter",
    # High-level framework
    "BacktestFramework",
    # Strategy parameter search
    "SearchConfig",
    "SearchResult",
    "enumerate_templates",
    "forward_selection",
    "random_search",
    # Strategy templates and registry
    "BaseStrategy",
    "EqualWeightStrategy",
    "FactorProfile",
    "MarketCapWeightStrategy",
    "MeanReversionStrategy",
    "MomentumStrategy",
    "MultiFactorLayeredStrategy",
    "ProfileManager",
    "RegimeAwareStrategy",
    "SignalTimingStrategy",
    "StrategyMetadata",
    "StrategyRegistry",
    "TopKRankStrategy",
    "profile_to_strategy",
    "strategy_registry",
]
