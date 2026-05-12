"""Single GA exploration runner — builds panel, runs GA, saves JSON + champions.

All output goes to data_cache/temp/ — never pollutes the production cache.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analysis_v2.core.types import MiningResult
from analysis_v2.mining.champion_registry import ChampionRegistry
from analysis_v2.mining.explore.config import (
    TEMP_CHAMPIONS_DIR,
    ExploreConfig,
)
from analysis_v2.mining.explore.panel import (
    build_explore_panel,
    build_ml_explore_panel,
)
from analysis_v2.mining.genetic import GeneticMiner

logger = logging.getLogger(__name__)


@dataclass
class ExplorationResult:
    """Result of a single GA exploration experiment."""

    config: ExploreConfig
    elapsed_seconds: float
    panel_shape: tuple[int, int]
    n_base_factors: int
    n_symbols: int
    n_dates: int
    n_generations_run: int
    early_stopped: bool
    fitness_history: list[list[float]]
    diversity_history: list[float]
    best_factors: list[dict[str, Any]]
    champions_registered: int
    output_path: Path
    champions_dir: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.config.name,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "panel_shape": self.panel_shape,
            "n_base_factors": self.n_base_factors,
            "n_symbols": self.n_symbols,
            "n_dates": self.n_dates,
            "early_stopped": self.early_stopped,
            "n_generations_run": self.n_generations_run,
            "fitness_history": [[round(v, 4) for v in h] for h in self.fitness_history],
            "diversity_history": [round(d, 3) for d in self.diversity_history],
            "best_factors": [
                {
                    "rank": f.get("rank", i + 1),
                    "expression": f["expression"],
                    "fitness": round(float(f.get("fitness", 0)), 4),
                    "ic_ir": round(float(f.get("ic_ir", 0)), 4),
                    "ic_mean": round(float(f.get("ic_mean", 0)), 4),
                    "ic_pos_ratio": round(
                        float(f.get("ic_positive_ratio", f.get("ic_pos_ratio", 0))), 4
                    ),
                    "complexity": int(f.get("complexity", 0)),
                    "depth": int(f.get("depth", 0)),
                }
                for i, f in enumerate(self.best_factors[:15])
            ],
            "champions_registered": self.champions_registered,
            "champions_dir": self.champions_dir,
            "output_path": str(self.output_path),
            "error": self.error,
        }

    def save_json(self) -> None:
        """Write result to JSON file."""
        path = self.output_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, default=str)
        logger.info("Saved exploration result → %s", path)

    def summary(self) -> str:
        if self.error:
            return f"[{self.config.name}] ERROR: {self.error}"
        top = self.best_factors[0] if self.best_factors else {}
        expr = top.get("expression", "N/A")
        fitness = top.get("fitness", 0)
        ic_ir = top.get("ic_ir", 0)
        return (
            f"[{self.config.name}] Done ({self.elapsed_seconds:.0f}s) — "
            f"top fitness={fitness:.4f}  IC_IR={ic_ir:.4f}  "
            f"{expr[:60]}"
        )


def run_one_exploration(
    config: ExploreConfig,
) -> ExplorationResult:
    """Run a single GA exploration experiment.

    Pipeline:
      1. Build factor panel (from production cache or ML weekly CSV + OHLCV)
      2. Run GeneticMiner
      3. Register champions to temp champions dir
      4. Save JSON result

    Args:
        config: ExploreConfig describing the experiment.

    Returns:
        ExplorationResult with all metrics and the output path.
    """
    t0 = time.time()
    output_path = config.output_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # ── 1. Build panel ─────────────────────────────────────────────
        logger.info(
            "[%s] Building panel %s → %s (ml_factors=%s)",
            config.name,
            config.start_date,
            config.end_date,
            config.ml_factors,
        )

        if config.ml_factors:
            # Use ML weekly factor data source
            panel = build_ml_explore_panel(
                start_date=config.start_date,
                end_date=config.end_date,
                factors=config.factors,
                factor_coverage=config.factor_coverage,
                max_symbols=config.max_symbols,
                return_horizon=config.horizon,
                winsorize=config.winsorize,
                standardize=config.standardize,
            )
        else:
            # Use production Parquet factor cache
            panel = build_explore_panel(
                start_date=config.start_date,
                end_date=config.end_date,
                factors=config.factors,
                max_symbols=config.max_symbols,
                return_horizon=config.horizon,
                winsorize=config.winsorize,
                standardize=config.standardize,
            )

        n_sym = panel.index.get_level_values("symbol").nunique()
        n_dates = panel.index.get_level_values("date").nunique()

        # Base factors = all columns except date, symbol, returns
        base_factors = [
            c for c in panel.columns if c not in {"date", "symbol", "returns"}
        ]

        if not base_factors:
            raise ValueError("No base factors available in panel")

        logger.info(
            "[%s] Panel: %s, %d symbols, %d dates, %d base factors",
            config.name,
            panel.shape,
            n_sym,
            n_dates,
            len(base_factors),
        )

        # ── 2. Run GA ──────────────────────────────────────────────────
        logger.info(
            "[%s] Starting GA: pop=%d, gens=%d, depth=%d",
            config.name,
            config.population_size,
            config.n_generations,
            config.max_depth,
        )

        miner = GeneticMiner(
            base_factors=base_factors,
            data=panel,
            return_column="returns",
            population_size=config.population_size,
            n_generations=config.n_generations,
            cx_prob=config.cx_prob,
            mut_prob=config.mut_prob,
            max_depth=config.max_depth,
            early_stop_patience=config.early_stop_patience,
            eval_sample_ratio=config.eval_sample_ratio,
        )
        mining_result = miner.run()
        n_gens_run = len(mining_result.fitness_history)

        logger.info(
            "[%s] GA done: %d gens, best fitness=%.4f",
            config.name,
            n_gens_run,
            mining_result.best_factors[0]["fitness"]
            if mining_result.best_factors
            else 0,
        )

        # ── 3. Register champions to unique temp subdir ────────────────
        # Dev env: each run gets a unique subdir to prevent concurrent overwrites.
        # User can rename the desired dir and cp to production champions/.
        n_registered = 0
        champions_dir = ""
        try:
            run_tag = config.current_run_tag()
            unique_dir = TEMP_CHAMPIONS_DIR / f"{run_tag}_{config.name}"
            unique_dir.mkdir(parents=True, exist_ok=True)
            champions_dir = str(unique_dir)
            registry = ChampionRegistry(storage_path=champions_dir)
            # Build a MiningResult-like object from the GA output
            mining_result_obj = MiningResult(
                best_factors=mining_result.best_factors,
                fitness_history=mining_result.fitness_history,
                generation_stats=mining_result.generation_stats or {},
                pareto_front=[],
                diversity_history=mining_result.diversity_history or [],
                early_stopped=mining_result.early_stopped,
            )
            champions = registry.register_from_mining(
                mining_result_obj,
                top_k=config.top_k,
            )
            n_registered = len(champions)
            logger.info(
                "[%s] Registered %d champions to %s",
                config.name,
                n_registered,
                unique_dir,
            )
        except Exception as e:
            logger.warning("[%s] Failed to register champions: %s", config.name, e)

        elapsed = time.time() - t0

        result = ExplorationResult(
            config=config,
            elapsed_seconds=elapsed,
            panel_shape=panel.shape,
            n_base_factors=len(base_factors),
            n_symbols=n_sym,
            n_dates=n_dates,
            n_generations_run=n_gens_run,
            early_stopped=mining_result.early_stopped,
            fitness_history=mining_result.fitness_history,
            diversity_history=mining_result.diversity_history or [],
            best_factors=mining_result.best_factors,
            champions_registered=n_registered,
            champions_dir=champions_dir,
            output_path=output_path,
        )

        result.save_json()
        return result

    except Exception as e:
        elapsed = time.time() - t0
        logger.error("[%s] Exploration failed: %s", config.name, e)
        return ExplorationResult(
            config=config,
            elapsed_seconds=elapsed,
            panel_shape=(0, 0),
            n_base_factors=0,
            n_symbols=0,
            n_dates=0,
            n_generations_run=0,
            early_stopped=False,
            fitness_history=[],
            diversity_history=[],
            best_factors=[],
            champions_registered=0,
            output_path=output_path,
            error=str(e),
        )
