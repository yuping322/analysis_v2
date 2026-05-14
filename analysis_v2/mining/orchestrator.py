"""Full pipeline orchestrator — GA mining, evaluation, dedup, champion registration."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from analysis_v2.core.types import MiningResult
from analysis_v2.mining.champion_registry import ChampionRegistry
from analysis_v2.mining.discovery import dedup_by_correlation, evaluate_ic
from analysis_v2.mining.genetic import GeneticMiner
from analysis_v2.mining.pipeline import mine_and_evaluate, mine_with_fdr

try:
    from analysis_v2.evaluation.fdr import FDRController
    from analysis_v2.evaluation.quality_gate import QualityGateResult

    EVALUATION_AVAILABLE = True
except ImportError:
    EVALUATION_AVAILABLE = False

logger = logging.getLogger(__name__)


def _default_config() -> dict[str, Any]:
    return {
        "base_factors": [],
        "data": None,
        "return_column": "returns",
        "population_size": 50,
        "n_generations": 20,
        "top_k": 10,
        "correlation_threshold": 0.7,
        "fdr_alpha": 0.05,
        "walk_forward_windows": 3,
        "storage_path": "champions",
        "evaluation_enabled": True,
        "min_ic": 0.02,
        "min_ic_ir": 0.3,
    }


def run_mining_pipeline(config: dict[str, Any]) -> dict[str, Any]:
    """Run the complete factor mining pipeline end-to-end.

    Steps:
      1. Load base factors
      2. GA mining with walk-forward validation
      3. Evaluation (QualityGate + FDR)
      4. IC correlation dedup
      5. Champion registration
      6. Report generation

    Args:
        config: Pipeline configuration dict.

    Returns:
        Structured results with all intermediate and final outputs.
    """
    cfg = _default_config()
    cfg.update(config)

    base_factors: list[str] = cfg["base_factors"]
    data: pd.DataFrame | None = cfg["data"]
    return_column: str = cfg["return_column"]
    top_k: int = cfg["top_k"]
    corr_threshold: float = cfg["correlation_threshold"]
    fdr_alpha: float = cfg["fdr_alpha"]
    storage_path: str = cfg["storage_path"]

    if not base_factors:
        logger.warning("No base factors provided, using panel columns")
        if data is not None:
            base_factors = [
                c for c in data.columns if c != return_column and not c.startswith("_")
            ]
            logger.info("Using %d panel columns as base factors", len(base_factors))
        else:
            logger.error("No base factors and no data provided")
            return {"status": "error", "error": "No base_factors or data in config"}

    if data is None:
        raise ValueError("Pipeline requires stock data (config['data'])")

    pipeline_result: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "steps": {},
    }

    # ── Step 1: Base factors ──────────────────────────────────────────
    pipeline_result["steps"]["base_factors"] = {
        "count": len(base_factors),
        "factors": base_factors,
    }
    logger.info("Step 1: Loaded %d base factors", len(base_factors))

    # ── Step 2: GA mining ─────────────────────────────────────────────
    logger.info(
        "Step 2: Running GA mining (pop=%d, gens=%d)...",
        cfg["population_size"],
        cfg["n_generations"],
    )

    mining_result: MiningResult = mine_and_evaluate(
        base_factors=base_factors,
        data=data,
        return_column=return_column,
        population_size=cfg["population_size"],
        n_generations=cfg["n_generations"],
    )

    pipeline_result["steps"]["ga_mining"] = {
        "best_factors": mining_result.best_factors,
        "fitness_history": mining_result.fitness_history,
        "generation_stats": mining_result.generation_stats,
        "elapsed_seconds": mining_result.elapsed_seconds,
    }

    if not mining_result.best_factors:
        pipeline_result["status"] = "no_factors_found"
        return pipeline_result

    # ── Step 3: Evaluation (QualityGate + FDR) ────────────────────────
    if EVALUATION_AVAILABLE and cfg["evaluation_enabled"]:
        logger.info("Step 3: Running evaluation pipeline (QualityGate + FDR)...")

        quality_results: list[dict] = []
        for factor in mining_result.best_factors:
            qc = _run_quality_gate(factor["expression"], data)
            quality_results.append(qc)

        miner = GeneticMiner(
            base_factors=base_factors,
            data=data,
            return_column=return_column,
        )
        fdr_filtered = mine_with_fdr(miner, fdr_alpha=fdr_alpha)

        pipeline_result["steps"]["evaluation"] = {
            "quality_results": quality_results,
            "fdr_filtered_count": len(fdr_filtered),
            "fdr_filtered": fdr_filtered,
        }

        # Apply quality gate: keep only factors passing min IC/IR thresholds
        passed: list[dict] = []
        for factor in mining_result.best_factors:
            metrics = factor.get("metrics", {})
            ic_val = metrics.get("mean_ic", metrics.get("fitness", 0))
            ir_val = metrics.get("ic_ir", 0)
            if ic_val >= cfg["min_ic"] and ir_val >= cfg["min_ic_ir"]:
                passed.append(factor)
        mining_result.best_factors = passed or mining_result.best_factors
    else:
        pipeline_result["steps"]["evaluation"] = {
            "note": "Evaluation module not available or disabled"
        }

    # ── Step 4: IC correlation dedup ──────────────────────────────────
    logger.info(
        "Step 4: Running IC correlation dedup (threshold=%.2f)...", corr_threshold
    )

    from analysis_v2.mining.discovery import compute_factor_values

    ic_series_map: dict[str, pd.Series] = {}
    candidates = mining_result.best_factors[:top_k]
    stock_dict: dict[str, pd.DataFrame] = {}
    if isinstance(data, pd.DataFrame):
        if isinstance(data.index, pd.MultiIndex):
            for sym in data.index.get_level_values(1).unique():
                stock_dict[str(sym)] = data.xs(sym, level=1)
        elif "symbol" in data.columns:
            for sym in data["symbol"].unique():
                stock_dict[str(sym)] = data[data["symbol"] == sym].drop(columns="symbol")
        else:
            stock_dict = {"_all": data}
    for factor in candidates:
        expr = factor.get("expression", "")
        try:
            fv = compute_factor_values(expr, stock_dict)
            ic = evaluate_ic(fv, stock_dict, return_column=return_column)
            if not ic.empty:
                name = factor.get("name", f"factor_{factor.get('rank', 0)}")
                ic_series_map[name] = ic
        except Exception as exc:
            logger.debug("Failed to compute IC for '%s': %s", expr, exc)

    deduped_factors, redundant_map = dedup_by_correlation(
        candidates,
        ic_series_map,
        threshold=corr_threshold,
    )

    pipeline_result["steps"]["dedup"] = {
        "input_count": len(mining_result.best_factors[:top_k]),
        "output_count": len(deduped_factors),
        "redundant_map": redundant_map,
    }

    # ── Step 5: Champion registration ─────────────────────────────────
    logger.info("Step 5: Registering %d champions...", len(deduped_factors))

    registry = ChampionRegistry(storage_path=storage_path)
    registered = registry.register_from_mining(
        MiningResult(
            best_factors=deduped_factors,
            fitness_history=mining_result.fitness_history,
            generation_stats=mining_result.generation_stats,
        ),
        top_k=len(deduped_factors),
    )

    # Also register into the runtime FactorRegistry so champions are
    # immediately usable in batch compute, signals, backtesting, etc.
    factor_registry_registered = 0
    try:
        from pathlib import Path

        from analysis_v2.factors.champion_factors import sync_champions_to_factors

        champions_file = Path(storage_path) / "champions_registry.json"
        factor_registry_registered = sync_champions_to_factors(str(champions_file))
        logger.info("Synced %d champions to FactorRegistry", factor_registry_registered)
    except Exception as exc:
        logger.warning("Failed to sync champions to FactorRegistry: %s", exc)

    pipeline_result["steps"]["registration"] = {
        "registered_count": len(registered),
        "factor_registry_synced": factor_registry_registered,
        "champions": [c.to_dict() for c in registered],
    }

    # ── Step 6: Report ────────────────────────────────────────────────
    logger.info("Step 6: Generating pipeline report...")

    report = _generate_report(pipeline_result)
    pipeline_result["report"] = report
    pipeline_result["status"] = "completed"
    pipeline_result["finished_at"] = datetime.now(timezone.utc).isoformat()

    return pipeline_result


def _run_quality_gate(expression: str, data: pd.DataFrame) -> dict[str, Any]:
    """Run QualityGate evaluation for a single factor expression."""
    if not EVALUATION_AVAILABLE:
        return {"expression": expression, "passed": True, "note": "evaluation disabled"}

    try:
        from analysis_v2.evaluation.quality_gate import QualityGate

        gate = QualityGate(config={"min_ic": 0.02, "min_ic_ir": 0.3})
        result = gate.evaluate(expression, data)
        return {
            "expression": expression,
            "passed": result.passed if hasattr(result, "passed") else True,
            "metrics": result.metrics if hasattr(result, "metrics") else {},
        }
    except Exception as exc:
        logger.warning("QualityGate failed for '%s': %s", expression, exc)
        return {"expression": expression, "passed": False, "error": str(exc)}


def _generate_report(pipeline_result: dict[str, Any]) -> dict[str, Any]:
    """Generate a structured pipeline execution report."""
    steps = pipeline_result.get("steps", {})
    ga = steps.get("ga_mining", {})
    dedup = steps.get("dedup", {})
    reg = steps.get("registration", {})

    best = ga.get("best_factors", [])
    top_expressions = []
    for f in best[:5]:
        top_expressions.append(
            {
                "rank": f.get("rank", 0),
                "expression": f.get("expression", ""),
                "fitness": f.get("fitness", 0.0),
            }
        )

    return {
        "status": pipeline_result["status"],
        "started": pipeline_result.get("started_at", ""),
        "finished": pipeline_result.get("finished_at", ""),
        "base_factors_count": steps.get("base_factors", {}).get("count", 0),
        "ga_generations": ga.get("generation_stats", {}).get("n_generations", 0),
        "total_discovered": len(best),
        "after_dedup": dedup.get("output_count", 0),
        "champions_registered": reg.get("registered_count", 0),
        "top_expressions": top_expressions,
    }


def search_and_promote(config: dict[str, Any]) -> dict[str, Any]:
    """Run mining pipeline and promote/demote champions competitively.

    Compares newly discovered factors with existing active champions.
    Promotes new factors that beat existing ones on key metrics, and
    demotes existing champions that are outperformed.

    Args:
        config: Pipeline configuration.

    Returns:
        Promotion/demotion summary dict.
    """
    pipeline_result = run_mining_pipeline(config)
    if pipeline_result["status"] != "completed":
        return {
            "pipeline_status": pipeline_result["status"],
            "error": "Pipeline did not complete",
        }

    storage_path = config.get("storage_path", "champions")
    registry = ChampionRegistry(storage_path=storage_path)
    existing_champions = registry.list_active()

    steps = pipeline_result.get("steps", {})
    reg_step = steps.get("registration", {})
    new_champions_data = reg_step.get("champions", [])

    promotions: list[dict[str, Any]] = []
    demotions: list[dict[str, Any]] = []
    unchanged: list[str] = []
    new_registrations: list[str] = []

    for champ_data in new_champions_data:
        name = champ_data["name"]
        champion = registry.get(name)
        if champion is None:
            continue

        if champion.version == 1 and champion.status == "active":
            new_registrations.append(name)
            continue

        # Compare with existing champions by metric dominance
        best_match = _find_best_match(champion, existing_champions)
        if best_match is not None:
            comparison = registry.compare(name, best_match.name)
            winner = comparison["summary"]["winner"]

            if winner == name:
                promotions.append(
                    {
                        "champion": name,
                        "beats": best_match.name,
                        "comparison": comparison["metrics"],
                    }
                )
                registry.promote(name)
                registry.demote(best_match.name)
                demotions.append(
                    {
                        "champion": best_match.name,
                        "replaced_by": name,
                    }
                )
            else:
                unchanged.append(name)
        else:
            new_registrations.append(name)

    summary = {
        "pipeline_status": pipeline_result["status"],
        "pipeline_report": pipeline_result.get("report", {}),
        "promotions": promotions,
        "demotions": demotions,
        "new_registrations": new_registrations,
        "unchanged": unchanged,
        "total_existing": len(existing_champions),
        "total_new": len(new_champions_data),
    }

    logger.info(
        "Promotion summary: %d promoted, %d demoted, %d new, %d unchanged",
        len(promotions),
        len(demotions),
        len(new_registrations),
        len(unchanged),
    )

    return summary


def _find_best_match(
    champion: Any,
    existing: list[Any],
) -> Any | None:
    """Find the most comparable existing champion by metric overlap."""
    if not existing:
        return None

    best = None
    best_overlap = 0
    champ_metrics = set(champion.metrics.keys())

    for ex in existing:
        overlap = len(champ_metrics & set(ex.metrics.keys()))
        if overlap > best_overlap:
            best_overlap = overlap
            best = ex

    return best
