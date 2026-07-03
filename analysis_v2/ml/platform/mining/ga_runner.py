"""ga_runner — 包装 GeneticMiner 适配 factors_all 面板格式。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from analysis_v2.ml.platform.primitives.expression_utils import count_nodes, expr_depth
from analysis_v2.ml.platform.mining.adapters import GeneticMiner, MiningResult
from analysis_v2.ml.platform.primitives.expression_utils import count_expression_complexity

logger = logging.getLogger(__name__)


@dataclass
class GARunResult:
    """GA 挖掘结果（含扩展字段）。"""

    best_factors: list[dict[str, Any]] = field(default_factory=list)
    fitness_history: list[float] = field(default_factory=list)
    generation_stats: list[dict[str, Any]] = field(default_factory=list)
    n_generations_run: int = 0
    early_stopped: bool = False
    population_size: int = 0
    base_factors_used: list[str] = field(default_factory=list)
    panel_shape: tuple[int, int] = (0, 0)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_factors": self.best_factors,
            "fitness_history": self.fitness_history,
            "generation_stats": self.generation_stats,
            "n_generations_run": self.n_generations_run,
            "early_stopped": self.early_stopped,
            "population_size": self.population_size,
            "base_factors_used": self.base_factors_used,
            "panel_shape": list(self.panel_shape),
            "error": self.error,
        }


def _prepare_mining_panel(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
) -> pd.DataFrame:
    """将 factors_all 风格面板转换为 GeneticMiner 期望的格式。

    GeneticMiner 期望 MultiIndex (date, symbol)，列包含因子 + 'returns'。
    factors_all 面板是 MultiIndex (date, instrument) 包含 'future_return_1d'。
    """
    df = factor_panel.copy()
    if "future_return_1d" in returns_panel.columns:
        returns_series = returns_panel["future_return_1d"]
    else:
        returns_series = returns_panel.iloc[:, 0]
    df["returns"] = returns_series.reindex(df.index)
    return df


def run_ga(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    base_factors: list[str] | None = None,
    population_size: int = 80,
    n_generations: int = 25,
    max_depth: int = 6,
    eval_sample_ratio: float = 0.5,
    seed: int = 42,
) -> GARunResult:
    """在给定的单周期面板上跑 GA。

    Args:
        factor_panel: MultiIndex (date, symbol/instrument) × 因子列
        returns_panel: MultiIndex × 1 列 (future_return_1d)
        base_factors: GA 候选的基础因子列名，None=用全部
        population_size: 种群大小
        n_generations: 最大代数
        max_depth: 表达式最大深度
        eval_sample_ratio: fitness 评估的采样比例（加速）
        seed: 随机种子

    Returns:
        GARunResult 含 best_factors 等
    """
    if base_factors is None:
        base_factors = [c for c in factor_panel.columns if c not in {"future_return_1d", "returns"}]

    panel = _prepare_mining_panel(factor_panel, returns_panel)

    if panel.shape[0] < 100 or len(base_factors) < 2:
        return GARunResult(
            error=f"insufficient data: panel={panel.shape}, base_factors={len(base_factors)}",
            base_factors_used=base_factors,
            panel_shape=panel.shape,
        )

    try:
        miner = GeneticMiner(
            base_factors=base_factors,
            data=panel,
            return_column="returns",
            population_size=population_size,
            n_generations=n_generations,
            max_depth=max_depth,
            eval_sample_ratio=eval_sample_ratio,
            seed=seed,
            early_stop_patience=5,
        )
        result: MiningResult = miner.run()
        best: list[dict[str, Any]] = []
        seen: set[str] = set()
        for i, item in enumerate(result.best_factors or []):
            if isinstance(item, dict):
                expr = item.get("expression", "")
                if not isinstance(expr, str) or not expr or expr in seen:
                    continue
                seen.add(expr)
                best.append(
                    {
                        "rank": len(best) + 1,
                        "expression": expr,
                        "fitness": float(item.get("fitness", 0.0)),
                        "ic_mean": float(item.get("ic_mean", 0.0)),
                        "ic_ir": float(item.get("ic_ir", 0.0)),
                        "ic_positive_ratio": float(item.get("ic_positive_ratio", 0.0)),
                        "complexity": count_expression_complexity(expr),
                        "n_nodes": count_nodes(expr) if expr else 0,
                        "depth": expr_depth(expr) if expr else 0,
                    }
                )
            elif isinstance(item, str):
                if item in seen:
                    continue
                seen.add(item)
                best.append(
                    {
                        "rank": len(best) + 1,
                        "expression": item,
                        "fitness": 0.0,
                        "complexity": count_expression_complexity(item),
                        "n_nodes": count_nodes(item),
                        "depth": expr_depth(item),
                    }
                )

        for ind in miner.get_population()[:max(5, population_size // 2)]:
            try:
                expr = ind[0] if hasattr(ind, "__getitem__") else str(ind)
            except Exception:
                continue
            if not isinstance(expr, str) or expr in seen:
                continue
            seen.add(expr)
            best.append(
                {
                    "rank": len(best) + 1,
                    "expression": expr,
                    "fitness": float(ind.fitness.values[0]) if ind.fitness.values else 0.0,
                    "ic_mean": getattr(ind, "ic_mean", 0.0),
                    "ic_ir": getattr(ind, "ic_ir", 0.0),
                    "ic_positive_ratio": getattr(ind, "ic_positive_ratio", 0.0),
                    "complexity": count_expression_complexity(expr),
                    "n_nodes": count_nodes(expr),
                    "depth": expr_depth(expr),
                }
            )

        fitness_history: list[float] = []
        fh = result.fitness_history
        if isinstance(fh, list) and fh:
            if all(isinstance(x, (int, float)) for x in fh):
                fitness_history = [float(x) for x in fh]
            elif all(isinstance(x, list) for x in fh):
                for gen in fh:
                    if gen and isinstance(gen[0], (int, float)):
                        fitness_history.append(float(max(gen)))
        gen_stats_raw = result.generation_stats
        n_gens_run = 0
        if isinstance(gen_stats_raw, dict):
            n_gens_run = int(gen_stats_raw.get("n_generations", 0))
        gen_stats_list: list[dict[str, Any]] = []
        if isinstance(gen_stats_raw, dict):
            gen_stats_list = [dict(gen_stats_raw)]
        elif isinstance(gen_stats_raw, list):
            gen_stats_list = list(gen_stats_raw)

        return GARunResult(
            best_factors=best,
            fitness_history=fitness_history,
            generation_stats=gen_stats_list,
            n_generations_run=n_gens_run,
            early_stopped=bool(result.early_stopped),
            population_size=population_size,
            base_factors_used=base_factors,
            panel_shape=panel.shape,
        )
    except Exception as e:
        logger.exception("GA failed: %s", e)
        return GARunResult(
            error=str(e),
            base_factors_used=base_factors,
            panel_shape=panel.shape,
        )


__all__ = ["GARunResult", "run_ga"]
