"""Mining module — genetic algorithm factor discovery and evaluation."""

from __future__ import annotations

from analysis_v2.mining.champion_registry import (
    ChampionFactor,
    ChampionRegistry,
    ChampionRegistrySnapshot,
)
from analysis_v2.mining.discovery import (
    compute_rank_ic,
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
from analysis_v2.mining.walk_forward_eval import (
    WalkForwardEvalResult,
    WalkForwardFactorResult,
    evaluate_mined_factors,
)

__all__ = [
    "ChampionFactor",
    "ChampionRegistry",
    "ChampionRegistrySnapshot",
    "FactorGenerator",
    "GeneticMiner",
    "RobustGeneticMiner",
    "WalkForwardEvalResult",
    "WalkForwardFactorResult",
    "build_factor_panel",
    "compute_rank_ic",
    "dedup_by_correlation",
    "detect_regime",
    "discover_recent_factors",
    "evaluate_ic",
    "evaluate_mined_factors",
    "list_available_factors_in_range",
    "mine_and_evaluate",
    "mine_with_fdr",
    "run_mining_pipeline",
    "search_and_promote",
]
