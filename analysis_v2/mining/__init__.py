"""Mining module — factor discovery (GA mining + champion pipeline + batch discovery)."""

from __future__ import annotations

from analysis_v2.mining.champion_registry import (
    ChampionFactor,
    ChampionRegistry,
    ChampionRegistrySnapshot,
)
from analysis_v2.mining.discovery import (
    dedup_by_correlation,
    detect_regime,
    discover_recent_factors,
    evaluate_ic,
)
from analysis_v2.mining.factor_panel import (
    build_factor_panel,
    list_available_factors_in_range,
)
from analysis_v2.mining.generator import FactorGenerator
from analysis_v2.mining.genetic import GeneticMiner
from analysis_v2.mining.orchestrator import run_mining_pipeline, search_and_promote
from analysis_v2.mining.pipeline import mine_and_evaluate, mine_with_fdr
from analysis_v2.mining.robust_miner import RobustGeneticMiner
from analysis_v2.mining.search_strategy import (
    SearchConfig,
    SearchResult,
    enumerate_templates,
    forward_selection,
    random_search,
)
from analysis_v2.mining.strategies import (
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
from analysis_v2.mining.walk_forward_eval import (
    WalkForwardEvalResult,
    WalkForwardFactorResult,
    evaluate_mined_factors,
)

__all__ = [
    "BaseStrategy",
    "ChampionFactor",
    "ChampionRegistry",
    "ChampionRegistrySnapshot",
    "EqualWeightStrategy",
    "FactorGenerator",
    "FactorProfile",
    "GeneticMiner",
    "MarketCapWeightStrategy",
    "MeanReversionStrategy",
    "MomentumStrategy",
    "MultiFactorLayeredStrategy",
    "ProfileManager",
    "RegimeAwareStrategy",
    "RobustGeneticMiner",
    "SearchConfig",
    "SearchResult",
    "SignalTimingStrategy",
    "StrategyMetadata",
    "StrategyRegistry",
    "TopKRankStrategy",
    "WalkForwardEvalResult",
    "WalkForwardFactorResult",
    "build_factor_panel",
    "dedup_by_correlation",
    "detect_regime",
    "discover_recent_factors",
    "enumerate_templates",
    "evaluate_ic",
    "evaluate_mined_factors",
    "forward_selection",
    "list_available_factors_in_range",
    "mine_and_evaluate",
    "mine_with_fdr",
    "profile_to_strategy",
    "random_search",
    "run_mining_pipeline",
    "search_and_promote",
    "strategy_registry",
]
