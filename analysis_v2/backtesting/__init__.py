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
from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyBacktest,
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)
from analysis_v2.backtesting.execution import (
    ExecutionConfig,
    check_price_limit,
    check_volume_feasibility,
    identify_stock_type,
)
from analysis_v2.backtesting.runner import BacktestRunner
from analysis_v2.backtesting.framework import BacktestFramework
from analysis_v2.backtesting.market_impact import (
    almgren_chriss_impact_bps,
    compute_turnover_cost,
    estimate_capacity,
    estimate_market_impact,
    estimate_market_impact_series,
)
from analysis_v2.backtesting.metrics import (
    BacktestMetrics,
    calculate_metrics,
    calculate_period_breakdown,
    calculate_rolling_metrics,
)
from analysis_v2.backtesting.multi_factor import multi_factor_backtest
try:
    from analysis_v2.backtesting.optimization import (
        OptimizationConstraints,
        OptimizationResult,
        black_litterman_optimization,
        compute_efficient_frontier,
        ledoit_wolf_shrinkage,
        mean_variance_optimization,
        risk_parity_optimization,
    )
except ImportError:
    OptimizationConstraints = None  # type: ignore[assignment]
    OptimizationResult = None  # type: ignore[assignment]
    black_litterman_optimization = None  # type: ignore[assignment]
    compute_efficient_frontier = None  # type: ignore[assignment]
    ledoit_wolf_shrinkage = None  # type: ignore[assignment]
    mean_variance_optimization = None  # type: ignore[assignment]
    risk_parity_optimization = None  # type: ignore[assignment]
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
    RiskParams,
    apply_drawdown_stop,
    apply_sector_cap,
    apply_volatility_target,
    calculate_ulcer_index,
    calculate_ulcer_index_series,
    compute_absolute_drawdown,
    compute_drawdown,
    compute_max_absolute_drawdown,
    compute_max_drawdown,
    compute_recovery_time,
    portfolio_stop_loss_overlay,
    risk_overlay,
)
from analysis_v2.backtesting.risk_position import (
    kelly_criterion,
    risk_parity_position,
    inverse_vol_weights,
    rolling_risk_parity_weights,
)

# Risk: stop-loss management
from analysis_v2.backtesting.risk_stop_loss import (
    StopLossConfig,
    StopLossManager,
)

# Risk management
from analysis_v2.backtesting.risk_volatility import (
    calculate_downside_deviation,
    calculate_tail_ratio,
    compute_volatility_adjusted_position,
    compute_volatility_from_prices,
    compute_volatility_summary,
)

# Runner types (unified backtest result types for BacktestRunner)
from analysis_v2.backtesting.types import (
    BacktestConfig,
    BenchmarkComparison,
    PeriodBreakdown,
    RollingMetrics,
    TradeAnalysis,
    UnifiedBacktestResult,
)

# Strategy parameter search
from analysis_v2.backtesting.search_strategy import (
    SearchConfig,
    SearchResult,
    enumerate_templates,
    forward_selection,
    random_search,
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


# Runner types (unified backtest result types for BacktestRunner)
# New exports from refactored modules
from analysis_v2.backtesting.types import (
    BacktestConfig,
    BenchmarkComparison,
    HoldingEntry,
    HoldingSnapshot,
    PeriodBreakdown,
    QuantileSignalGenerator,
    RollingMetrics,
    TradeAnalysis,
    TradeRecord,
    UnifiedBacktestResult,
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

# Factor timing (dynamic weighting)
from analysis_v2.backtesting.factor_timing import (
    combine_with_timing,
    evaluate_timing_improvement,
    momentum_aware_weights,
    rolling_ic_weights,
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
    # Runner types
    "combine_with_timing",
    "evaluate_timing_improvement",
    "momentum_aware_weights",
    "rolling_ic_weights",
    "BacktestConfig",
    "BacktestRunner",
    # High-level framework
    "BacktestFramework",
    "BacktestMetrics",
    "BacktestResult",
    # Validation
    "BacktestValidator",
    # Strategy templates and registry
    "BaseStrategy",
    "BatchResult",
    "BenchmarkComparison",
    # Attribution
    "BrinsonAttribution",
    "DirectSignalGenerator",
    "EqualWeightAllocator",
    "EqualWeightStrategy",
    # Execution
    "ExecutionConfig",
    "FactorAttribution",
    "FactorProfile",
    "FactorStrategyBacktest",
    "FactorStrategyConfig",
    # Shared types
    "FactorQualitySummary",
    "HoldingEntry",
    "HoldingRecord",
    "HoldingSnapshot",
    "MarketCapWeightStrategy",
    "MeanReversionStrategy",
    "MomentumStrategy",
    "MultiFactorLayeredStrategy",
    "OptimizationConstraints",
    "OptimizationResult",
    "PeriodBreakdown",
    "PortfolioState",
    # Position
    "PositionAnalysisResult",
    "ProfileManager",
    "PurgedWalkForwardConfig",
    "PurgedWalkForwardResult",
    "QuantileSignalGenerator",
    "RebalancingConfig",
    "RebalancingResult",
    "RebalancingTrade",
    "RegimeAwareStrategy",
    "RiskDecomposition",
    "RollingMetrics",
    # Trade analysis
    "RoundTrip",
    # Strategy parameter search
    "SearchConfig",
    "SearchResult",
    "SharedAnalysisConfig",
    # Signal loading
    "SignalLoader",
    "SignalLoaderWithFilter",
    "SignalTimingStrategy",
    # Statistical tests
    "SignificanceResult",
    "SparseBacktestAnalysis",
    # Sparse signal backtesting
    "SparseSignalGenerator",
    "StrategyMetadata",
    "StrategyRegistry",
    "StressTestResult",
    "StructureEvolution",
    "TopKRankStrategy",
    "TradeAnalysis",
    "TradeAnalysisResult",
    # New types
    "TradeRecord",
    "UnifiedBacktestResult",
    "ValidationError",
    # Walk-forward
    "WalkForwardConfig",
    "WalkForwardResult",
    "align_data",
    "analyze_positions_from_trades",
    "analyze_signal_frequency",
    "analyze_sparse_backtest",
    "analyze_trades",
    "apply_rebalancing_schedule",
    "black_litterman_optimization",
    "bootstrap_annual_return_ci",
    "bootstrap_sharpe_ci",
    "brinson_attribution",
    "calculate_alpha_beta",
    "calculate_benchmark_comparison",
    "calculate_capture_ratios",
    "calculate_concentration",
    "calculate_diversification_metrics",
    "calculate_downside_deviation",
    "calculate_factor_exposure",
    "calculate_gini_coefficient",
    "calculate_hhi_time_series",
    # Portfolio analysis
    "calculate_industry_exposure",
    "calculate_industry_rotation",
    "calculate_information_ratio",
    # Metrics
    "calculate_metrics",
    "calculate_period_breakdown",
    "calculate_rebalancing_trades",
    "calculate_rolling_beta",
    "calculate_rolling_metrics",
    "calculate_shannon_entropy",
    "calculate_significance",
    "calculate_structure_evolution",
    "calculate_tail_ratio",
    "RiskParams",
    "apply_drawdown_stop",
    "apply_sector_cap",
    "apply_volatility_target",
    "calculate_ulcer_index",
    "calculate_ulcer_index_series",
    "check_price_limit",
    "check_volume_feasibility",
    "compare_signal_days_ic",
    # Comparison
    "compare_strategies",
    "compute_absolute_drawdown",
    "compute_drawdown",
    "compute_efficient_frontier",
    "compute_holdings_snapshot",
    "compute_max_absolute_drawdown",
    "compute_max_drawdown",
    "compute_recovery_time",
    "compute_sector_weights_from_holdings",
    "compute_volatility_adjusted_position",
    # Risk management
    "compute_volatility_summary",
    "convert_stock_code",
    "csv_signal_backtest",
    "daily_hold_backtest",
    "decompose_risk",
    "decompose_signal_timing",
    "enumerate_templates",
    "equal_weights",
    # Market impact
    "almgren_chriss_impact_bps",
    "compute_turnover_cost",
    "estimate_capacity",
    "estimate_market_impact",
    "estimate_market_impact_series",
    "extract_close_from_ohlcv",
    "factor_attribution",
    "factor_risk_decomposition",
    "forward_selection",
    "identify_stock_type",
    "inverse_covariance_weights",
    "inverse_volatility_weights",
    "kelly_criterion",
    "ledoit_wolf_shrinkage",
    "mean_variance_optimization",
    "monte_carlo_var",
    "multi_factor_backtest",
    "normalize_weight_scores",
    "optimize_weights",
    "prepare_close",
    "prepare_factor_wide",
    "profile_to_strategy",
    "purged_walk_forward_backtest",
    "purged_walk_forward_validation_report",
    "random_search",
    "read_strategy_csvs",
    "rebuild_round_trips",
    "risk_parity_optimization",
    "risk_parity_position",
    "run_batch_backtest",
    "run_factor_strategy_backtest",
    "run_sparse_backtest",
    "run_stress_test",
    "sensitivity_analysis",
    # Stop-loss management
    "StopLossConfig",
    "StopLossManager",
    # Backtesting engine
    "single_factor_backtest",
    "strategies_to_dataframe",
    "strategy_registry",
    "threshold_rebalance",
    "walk_forward_backtest",
    "walk_forward_validation_report",
]
