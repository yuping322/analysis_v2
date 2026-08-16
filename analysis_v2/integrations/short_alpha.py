"""Versioned public API for the short-alpha admission project.

Downstream code should import from this module instead of reaching into
analysis_v2 internals. The API is intentionally narrow and covered by contract
tests so analysis_v2 can evolve without silently changing admission results.
"""

from __future__ import annotations

from dataclasses import dataclass

from analysis_v2 import __version__ as package_version
from analysis_v2.backtesting.execution import (
    ExecutionConfig,
    check_volume_feasibility,
)
from analysis_v2.indicators.price_limit import (
    check_price_limit,
    identify_stock_type,
)
from analysis_v2.backtesting.market_impact import (
    estimate_market_impact,
    estimate_market_impact_series,
)
from analysis_v2.backtesting.metrics import BacktestMetrics, calculate_metrics
from analysis_v2.backtesting.walk_forward import (
    PurgedWalkForwardConfig,
    PurgedWalkForwardResult,
    WalkForwardConfig,
    WalkForwardResult,
    purged_walk_forward_backtest,
    walk_forward_backtest,
)
from analysis_v2.evaluation.statistics.capacity_analysis import (
    CapacityAnalysis,
    estimate_strategy_capacity,
    estimate_trade_capacity_from_factor,
    strategy_concentration_risk,
)
from analysis_v2.evaluation.statistics.significance.fdr import FDRController
from analysis_v2.evaluation.neutralization import (
    NeutralizationMethod,
    NeutralizationPipeline,
    NeutralizationResult,
    NeutralizationStep,
)
from analysis_v2.evaluation.statistics.overfitting import OverfittingDetector

SHORT_ALPHA_API_VERSION = "1.0"


@dataclass(frozen=True)
class ShortAlphaContractInfo:
    api_version: str
    package_version: str


def get_contract_info() -> ShortAlphaContractInfo:
    """Return the versions that must be recorded in downstream manifests."""
    return ShortAlphaContractInfo(
        api_version=SHORT_ALPHA_API_VERSION,
        package_version=package_version,
    )


__all__ = [
    "SHORT_ALPHA_API_VERSION",
    "BacktestMetrics",
    "CapacityAnalysis",
    "ExecutionConfig",
    "FDRController",
    "NeutralizationMethod",
    "NeutralizationPipeline",
    "NeutralizationResult",
    "NeutralizationStep",
    "OverfittingDetector",
    "PurgedWalkForwardConfig",
    "PurgedWalkForwardResult",
    "ShortAlphaContractInfo",
    "WalkForwardConfig",
    "WalkForwardResult",
    "calculate_metrics",
    "check_price_limit",
    "check_volume_feasibility",
    "estimate_market_impact",
    "estimate_market_impact_series",
    "estimate_strategy_capacity",
    "estimate_trade_capacity_from_factor",
    "get_contract_info",
    "identify_stock_type",
    "purged_walk_forward_backtest",
    "strategy_concentration_risk",
    "walk_forward_backtest",
]
