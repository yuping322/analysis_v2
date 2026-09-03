"""Backtesting module — backtesting, portfolio analysis, and risk management.

Primary execution path (ADR-0004/0005) — start here for any new strategy
backtest::

    from analysis_v2.backtesting import run_strategy_backtest, DEFAULT_COSTS

    weights = strategy.generate(factor_panels, close_panel)
    bt = run_strategy_backtest(weights, close_panel, costs=DEFAULT_COSTS)
    print(bt.result.sharpe_ratio)

``run_strategy_backtest`` (and the lower-level ``execute_weights`` it wraps)
is the single execution core every engine in this package now delegates to:
``run_factor_strategy_backtest`` (single-factor weight construction),
``unified_bt.run_backtest`` (topk/quantile/signal, long/short, stop-loss
overlays), and ``analysis_v2.ml.platform.components.backtest.{long_only,
daily_engine}`` all build weights their own way but execute through this
shared core, so the same trades cost the same and report the same metrics
regardless of which engine ran them. ``engine.single_factor_backtest`` is the
one exception — a distinct vectorbt-backed event-driven quantile engine, not
a duplicate of the above (see docs/adr/0005-backtest-execution-core-consolidation.md).

Everything else exported below (portfolio analysis, risk/drawdown/stop-loss,
attribution, walk-forward, optimization, ...) is a library of independent
analysis utilities, not part of the execution core.
"""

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
    AttributionPeriod,
    BrinsonAttribution,
    FactorAttribution,
    MultiPeriodAttribution,
    brinson_attribution,
    compute_multi_period_attribution,
    compute_sector_weights_from_holdings,
    decompose_excess_period,
    factor_attribution,
    link_multi_period_attribution,
)
from analysis_v2.backtesting.attribution_report import (
    generate_multi_period_attribution_report,
)
from analysis_v2.backtesting.comparison import (
    BatchResult,
    compare_strategies,
    run_batch_backtest,
    strategies_to_dataframe,
)
from analysis_v2.backtesting.cost_model import (
    DEFAULT_COSTS,
    CostBreakdown,
    LiquidityAwareCosts,
    TradingCosts,
    apply_costs,
    apply_costs_detailed,
    compute_adv20,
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
    apply_tradability_mask,
    check_volume_feasibility,
)
from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyBacktest,
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)

# Factor timing (dynamic weighting)
from analysis_v2.backtesting.factor_timing import (
    combine_with_timing,
    evaluate_timing_improvement,
    momentum_aware_weights,
    rolling_ic_weights,
)
from analysis_v2.backtesting.holdings_diagnostics import (
    HoldingsDiagnostics,
    compute_holdings_diagnostics,
)
from analysis_v2.backtesting.market_impact import (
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
    portfolio_stop_loss_overlay,
)
from analysis_v2.backtesting.risk_position import (
    inverse_vol_weights,
    kelly_criterion,
    risk_parity_position,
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
from analysis_v2.backtesting.runner import BacktestRunner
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
from analysis_v2.backtesting.strategy_runner import (
    ExecutionResult,
    StrategyBacktest,
    execute_weights,
    run_strategy_backtest,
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
from analysis_v2.backtesting.unified_bt import run_backtest as run_unified_backtest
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
from analysis_v2.indicators.price_limit import (
    check_price_limit,
    identify_stock_type,
)

__all__ = [
    # Cost model (shared defaults across all engines)
    "DEFAULT_COSTS",
    "CostBreakdown",
    "LiquidityAwareCosts",
    "TradingCosts",
    "apply_costs",
    "apply_costs_detailed",
    "compute_adv20",
    "run_unified_backtest",
    "run_strategy_backtest",
    "StrategyBacktest",
    "execute_weights",
    "ExecutionResult",
    # Runner types
    "combine_with_timing",
    "evaluate_timing_improvement",
    "momentum_aware_weights",
    "rolling_ic_weights",
    "BacktestConfig",
    "BacktestRunner",
    "BacktestMetrics",
    "BacktestResult",
    # Validation
    "BacktestValidator",
    # Strategy templates and registry
    "BatchResult",
    "BenchmarkComparison",
    # Attribution
    "AttributionPeriod",
    "BrinsonAttribution",
    "DirectSignalGenerator",
    "EqualWeightAllocator",
    # Execution
    "ExecutionConfig",
    "FactorAttribution",
    "FactorStrategyBacktest",
    "FactorStrategyConfig",
    "HoldingsDiagnostics",
    "MultiPeriodAttribution",
    # Shared types
    "FactorQualitySummary",
    "HoldingEntry",
    "HoldingRecord",
    "HoldingSnapshot",
    "OptimizationConstraints",
    "OptimizationResult",
    "PeriodBreakdown",
    "PortfolioState",
    # Position
    "PositionAnalysisResult",
    "PurgedWalkForwardConfig",
    "PurgedWalkForwardResult",
    "QuantileSignalGenerator",
    "RebalancingConfig",
    "RebalancingResult",
    "RebalancingTrade",
    "RiskDecomposition",
    "RollingMetrics",
    # Trade analysis
    "RoundTrip",
    # Strategy parameter search
    "SharedAnalysisConfig",
    # Signal loading
    "SignalLoader",
    "SignalLoaderWithFilter",
    # Statistical tests
    "SignificanceResult",
    "SparseBacktestAnalysis",
    # Sparse signal backtesting
    "SparseSignalGenerator",
    "StressTestResult",
    "StructureEvolution",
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
    "apply_tradability_mask",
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
    "compute_holdings_diagnostics",
    "compute_holdings_snapshot",
    "compute_max_absolute_drawdown",
    "compute_max_drawdown",
    "compute_multi_period_attribution",
    "compute_recovery_time",
    "compute_sector_weights_from_holdings",
    "compute_volatility_adjusted_position",
    # Risk management
    "compute_volatility_summary",
    "convert_stock_code",
    "csv_signal_backtest",
    "daily_hold_backtest",
    "decompose_excess_period",
    "decompose_risk",
    "decompose_signal_timing",
    "equal_weights",
    # Market impact
    "estimate_market_impact",
    "estimate_market_impact_series",
    "extract_close_from_ohlcv",
    "factor_attribution",
    "factor_risk_decomposition",
    "generate_multi_period_attribution_report",
    "identify_stock_type",
    "inverse_covariance_weights",
    "inverse_volatility_weights",
    "kelly_criterion",
    "ledoit_wolf_shrinkage",
    "link_multi_period_attribution",
    "mean_variance_optimization",
    "monte_carlo_var",
    "multi_factor_backtest",
    "normalize_weight_scores",
    "optimize_weights",
    "prepare_close",
    "prepare_factor_wide",
    "purged_walk_forward_backtest",
    "purged_walk_forward_validation_report",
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
    "threshold_rebalance",
    "walk_forward_backtest",
    "walk_forward_validation_report",
]


# ── 跨层注入点：把回测能力注册给 Layer 1 的评估报告 ──────────────────
#
# `evaluation/reporting/` 的 factor_report / unified / oos_certificate 要跑回测
# 拿曲线，但 evaluation 在 L1、backtesting 在 L2，那边不能 import 这边
# （原先是靠函数体内延迟 import 遮掩的，静态依赖照样成立）。
#
# 注册的是类/函数本身而不是实例——Runner 要按调用方的 config 现场构造。
# 执行核心留在本包，符合 CLAUDE.md 硬规则第 4 条与 ADR-0005：回测数学只有一处实现。
from analysis_v2.core.backtest_hooks import (
    CONFIG as _HOOK_CONFIG,
)
from analysis_v2.core.backtest_hooks import (
    PURGED_WALK_FORWARD as _HOOK_PWF,
)
from analysis_v2.core.backtest_hooks import (
    RUNNER as _HOOK_RUNNER,
)
from analysis_v2.core.backtest_hooks import (
    STRATEGY_CONFIG as _HOOK_STRATEGY_CONFIG,
)
from analysis_v2.core.backtest_hooks import (
    STRATEGY_RUNNER as _HOOK_STRATEGY_RUNNER,
)
from analysis_v2.core.backtest_hooks import (
    BacktestHookRegistry as _HookRegistry,
)

_HookRegistry.register(_HOOK_RUNNER, BacktestRunner)
_HookRegistry.register(_HOOK_CONFIG, BacktestConfig)
_HookRegistry.register(_HOOK_PWF, purged_walk_forward_backtest)
_HookRegistry.register(_HOOK_STRATEGY_RUNNER, run_factor_strategy_backtest)
_HookRegistry.register(_HOOK_STRATEGY_CONFIG, FactorStrategyConfig)
