"""Mining module — factor discovery (GA mining + champion pipeline + batch discovery)."""
from __future__ import annotations

from analysis_v2.mining.genetic import GeneticMiner
from analysis_v2.mining.robust_miner import RobustGeneticMiner
from analysis_v2.mining.generator import FactorGenerator
from analysis_v2.mining.pipeline import mine_and_evaluate, mine_with_fdr
from analysis_v2.mining.orchestrator import run_mining_pipeline, search_and_promote
from analysis_v2.mining.champion_registry import ChampionRegistry, ChampionFactor, ChampionRegistrySnapshot
from analysis_v2.mining.discovery import (
    detect_regime, evaluate_ic, discover_recent_factors, dedup_by_correlation,
)
from analysis_v2.mining.walk_forward_eval import (
    evaluate_mined_factors, WalkForwardEvalResult, WalkForwardFactorResult,
)
from analysis_v2.mining.factor_panel import build_factor_panel, list_available_factors_in_range
from analysis_v2.mining.search_strategy import (
    SearchConfig, SearchResult,
    random_search, forward_selection, enumerate_templates,
)

from analysis_v2.mining.strategies import (
    BaseStrategy, EqualWeightStrategy, MarketCapWeightStrategy,
    MomentumStrategy, MeanReversionStrategy,
    MultiFactorLayeredStrategy, RegimeAwareStrategy, SignalTimingStrategy, TopKRankStrategy,
    StrategyRegistry, StrategyMetadata, strategy_registry,
    FactorProfile, ProfileManager, profile_to_strategy,
)

__all__ = [
    "FactorGenerator",
    "GeneticMiner",
    "RobustGeneticMiner",
    "mine_and_evaluate",
    "mine_with_fdr",
    "run_mining_pipeline",
    "search_and_promote",
    "ChampionRegistry",
    "ChampionFactor",
    "ChampionRegistrySnapshot",
    "detect_regime",
    "evaluate_ic",
    "discover_recent_factors",
    "dedup_by_correlation",
    "evaluate_mined_factors",
    "WalkForwardEvalResult",
    "WalkForwardFactorResult",
    "build_factor_panel",
    "list_available_factors_in_range",
    "SearchConfig",
    "SearchResult",
    "random_search",
    "forward_selection",
    "enumerate_templates",
    "BaseStrategy",
    "EqualWeightStrategy",
    "MarketCapWeightStrategy",
    "MomentumStrategy",
    "MeanReversionStrategy",
    "MultiFactorLayeredStrategy",
    "RegimeAwareStrategy",
    "SignalTimingStrategy",
    "TopKRankStrategy",
    "StrategyRegistry",
    "StrategyMetadata",
    "strategy_registry",
    "FactorProfile",
    "ProfileManager",
    "profile_to_strategy",
]
