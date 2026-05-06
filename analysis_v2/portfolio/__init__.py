"""Portfolio module — exposure analysis, weight optimization, diversification, risk decomposition, rebalancing."""
from analysis_v2.portfolio.analyzer import (
    calculate_industry_exposure,
    calculate_factor_exposure,
    optimize_weights,
    calculate_concentration,
    calculate_shannon_entropy,
    calculate_gini_coefficient,
    calculate_industry_rotation,
    calculate_diversification_metrics,
)
from analysis_v2.portfolio.structure_evolution import (
    StructureEvolution,
    calculate_hhi_time_series,
    calculate_structure_evolution,
)
from analysis_v2.portfolio.optimization import (
    OptimizationConstraints, OptimizationResult,
    mean_variance_optimization, risk_parity_optimization,
    black_litterman_optimization, compute_efficient_frontier,
)
from analysis_v2.portfolio.rebalancing import (
    RebalancingConfig, RebalancingTrade, RebalancingResult,
    calculate_rebalancing_trades, apply_rebalancing_schedule, threshold_rebalance,
)
from analysis_v2.portfolio.risk_decomp import (
    RiskDecomposition, StressTestResult,
    decompose_risk, factor_risk_decomposition, run_stress_test, monte_carlo_var,
)
from analysis_v2.portfolio.weights import (
    equal_weights, normalize_weight_scores, inverse_volatility_weights, inverse_covariance_weights,
)

__all__ = [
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
]
