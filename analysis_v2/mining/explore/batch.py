"""Batch experiment runner — runs multiple GA explorations in sequence.

Results are saved individually to data_cache/temp/ga_batch/{name}.json.
Champions are all registered to data_cache/temp/champions/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from analysis_v2.mining.explore.config import (
    DEFAULT_EXPERIMENTS_2026,
    TEMP_GA_OUTPUT_DIR,
    ExploreConfig,
)
from analysis_v2.mining.explore.runner import run_one_exploration

logger = logging.getLogger(__name__)


def run_batch(
    experiments: list[ExploreConfig],
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run a batch of exploration experiments sequentially.

    Args:
        experiments: List of ExploreConfig objects.
        dry_run: If True, print config and return without running.

    Returns:
        Summary dict with per-experiment status.
    """
    results: dict[str, Any] = {
        "n_total": len(experiments),
        "n_success": 0,
        "n_failed": 0,
        "experiments": [],
    }

    for cfg in experiments:
        logger.info("=" * 60)
        logger.info("Experiment: %s", cfg.name)
        logger.info("  Period: %s → %s", cfg.start_date, cfg.end_date)
        logger.info("  Factors: %s", cfg.factors if cfg.factors else "auto")
        logger.info(
            "  GA: pop=%d, gens=%d, depth=%d",
            cfg.population_size,
            cfg.n_generations,
            cfg.max_depth,
        )
        logger.info("=" * 60)

        if dry_run:
            print(
                f"[dry-run] Would run: {cfg.name} ({cfg.start_date} → {cfg.end_date})"
            )
            continue

        result = run_one_exploration(cfg)
        results["experiments"].append(
            {
                "name": cfg.name,
                "status": "success" if not result.error else "failed",
                "elapsed": round(result.elapsed_seconds, 1),
                "top_fitness": result.best_factors[0]["fitness"]
                if result.best_factors
                else 0,
                "top_ic_ir": result.best_factors[0]["ic_ir"]
                if result.best_factors
                else 0,
                "output": str(result.output_path),
                "champions": result.champions_registered,
                "error": result.error,
            }
        )

        if result.error:
            results["n_failed"] += 1
            logger.error("[%s] FAILED: %s", cfg.name, result.error)
        else:
            results["n_success"] += 1
            print(f"\n{'=' * 60}")
            print(f"  [{cfg.name}] {result.summary()}")
            print(f"{'=' * 60}\n")

    results["n_success"] = len(
        [e for e in results["experiments"] if e["status"] == "success"]
    )
    results["n_failed"] = len(
        [e for e in results["experiments"] if e["status"] == "failed"]
    )

    return results


def list_results(dir_path: str | Path | None = None) -> list[dict[str, Any]]:
    """List all exploration results in the ga_batch directory."""
    path = Path(dir_path) or TEMP_GA_OUTPUT_DIR
    results = []
    for f in sorted(path.glob("*.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            results.append(
                {
                    "file": f.name,
                    "experiment": data.get("experiment", f.stem),
                    "elapsed": data.get("elapsed_seconds", 0),
                    "top_fitness": data["best_factors"][0]["fitness"]
                    if data.get("best_factors")
                    else 0,
                    "top_ic_ir": data["best_factors"][0]["ic_ir"]
                    if data.get("best_factors")
                    else 0,
                    "n_generations": data.get("n_generations_run", 0),
                    "early_stopped": data.get("early_stopped", False),
                    "champions": data.get("champions_registered", 0),
                    "error": data.get("error"),
                }
            )
        except Exception as e:
            results.append({"file": f.name, "error": str(e)})
    return results


def clear_temp(dir_path: str | Path | None = None) -> dict[str, Any]:
    """Clear all JSON results from the ga_batch directory."""
    path = Path(dir_path) or TEMP_GA_OUTPUT_DIR
    n_removed = 0
    for f in path.glob("*.json"):
        f.unlink()
        n_removed += 1
    return {"n_removed": n_removed, "path": str(path)}


# ── Quick-start batch configs for 2026 data ─────────────────────────────


def get_2026_q1_batch() -> list[ExploreConfig]:
    """Return a curated set of 2026 Q1 exploration experiments."""
    return list(DEFAULT_EXPERIMENTS_2026)


def run_2026_q1_batch(dry_run: bool = False) -> dict[str, Any]:
    """Run the default 2026 Q1 exploration batch."""
    return run_batch(get_2026_q1_batch(), dry_run=dry_run)


# ── Seed-based batch runs ────────────────────────────────────────────────


def run_seeds(
    seed_names: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run a batch of seed experiments.

    Args:
        seed_names: List of seed names (case-insensitive) to run.
                    None = run ALL seeds.
        dry_run: If True, print config and return without running.

    Returns:
        Summary dict with per-experiment status.
    """
    from analysis_v2.mining.explore.seeds import ALL_SEEDS, get_seed

    if seed_names:
        experiments: list[ExploreConfig] = []
        for name in seed_names:
            seed = get_seed(name)
            if seed is None:
                logger.warning("Unknown seed: %s — skipping", name)
            else:
                experiments.append(seed)
        if not experiments:
            logger.error("No valid seeds specified!")
            return {
                "n_total": 0,
                "n_success": 0,
                "n_failed": 0,
                "experiments": [],
                "error": "No valid seeds",
            }
    else:
        experiments = ALL_SEEDS

    return run_batch(experiments, dry_run=dry_run)
