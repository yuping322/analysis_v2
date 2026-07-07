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
from analysis_v2.mining.composite_optimizer import (
    build_composite,
    evaluate_composite,
    gated_composite,
    ols_ensemble,
    optimize_composite,
    perturb_weights,
    perturb_weights_random,
    select_low_correlation,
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
    "build_composite",
    "build_factor_panel",
    "compute_rank_ic",
    "dedup_by_correlation",
    "detect_regime",
    "discover_recent_factors",
    "evaluate_composite",
    "evaluate_ic",
    "evaluate_mined_factors",
    "gated_composite",
    "list_available_factors_in_range",
    "mine_and_evaluate",
    "mine_with_fdr",
    "ols_ensemble",
    "optimize_composite",
    "perturb_weights",
    "perturb_weights_random",
    "run_mining_pipeline",
    "search_and_promote",
    "select_low_correlation",
]

# Plugin pipeline（controllib 门面 + plugin 注册器）
from analysis_v2.mining.controllib import (  # noqa: E402, F401
    panel as panel,
    PanelContext as PanelContext,
    PanelContextView as PanelContextView,
    get_batch_ctx as get_batch_ctx,
    ic as ic,
    metrics as metrics,
    gate as gate,
    register as register,
    list_champions as list_champions,
    get_champion as get_champion,
    long_to_wide as long_to_wide,
    build_forward_returns as build_forward_returns,
    walk_forward as walk_forward,
    log as log,
    ema as ema,
    sma as sma,
    rsi as rsi,
    macd as macd,
    rank as rank,
    zscore as zscore,
    momentum as momentum,
    neutralize as neutralize,
    winsorize as winsorize,
    standardize as standardize,
)
from analysis_v2.mining.plugin import (  # noqa: E402, F401
    register_plugin as register_plugin,
    get_plugin as get_plugin,
    list_plugins as list_plugins,
    list_plugin_directions as list_plugin_directions,
    run_plugin as run_plugin,
    auto_discover as auto_discover,
)
