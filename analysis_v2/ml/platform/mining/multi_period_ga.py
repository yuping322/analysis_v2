"""multi_period_ga — 包装 RobustGeneticMiner 跑多年期并行 GA。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from analysis_v2.ml.platform.primitives.expression_utils import count_nodes, expr_depth
from analysis_v2.ml.platform.mining.adapters import RobustGeneticMiner
from analysis_v2.ml.platform.primitives.expression_utils import count_expression_complexity
from analysis_v2.ml.platform.mining.ga_runner import _prepare_mining_panel

logger = logging.getLogger(__name__)


@dataclass
class MultiPeriodGAResult:
    """多周期 GA 挖掘结果。"""

    best_factors: list[dict[str, Any]] = field(default_factory=list)
    period_names: list[str] = field(default_factory=list)
    n_generations_run: int = 0
    early_stopped: bool = False
    population_size: int = 0
    base_factors_used: list[str] = field(default_factory=list)
    panel_shapes: dict[str, tuple[int, int]] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_factors": self.best_factors,
            "period_names": self.period_names,
            "n_generations_run": self.n_generations_run,
            "early_stopped": self.early_stopped,
            "population_size": self.population_size,
            "base_factors_used": self.base_factors_used,
            "panel_shapes": {k: list(v) for k, v in self.panel_shapes.items()},
            "error": self.error,
        }


def _split_panel_by_year(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """按年拆分为多个子面板（'2024', '2025', ...）。"""
    if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels < 2:
        return {"all": panel}
    dates = panel.index.get_level_values(0)
    years = sorted(dates.year.unique())
    out: dict[str, pd.DataFrame] = {}
    for y in years:
        mask = dates.year == y
        sub = panel.loc[mask]
        if len(sub) > 100:
            out[str(int(y))] = sub
    return out


def run_multi_period_ga(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    base_factors: list[str] | None = None,
    population_size: int = 80,
    n_generations: int = 25,
    max_depth: int = 5,
    eval_sample_ratio: float = 0.5,
    seed: int = 42,
    period_mode: str = "year",
) -> MultiPeriodGAResult:
    """多周期 GA 挖掘：把数据按年拆分，多个周期同时评估 fitness。

    Args:
        factor_panel: MultiIndex(date, symbol) 因子面板
        returns_panel: MultiIndex × future_return_1d
        base_factors: GA 候选因子列，None=全部
        population_size: 种群
        n_generations: 代数
        max_depth: 表达式最大深度
        eval_sample_ratio: 采样比例
        seed: 随机种子
        period_mode: "year"=按年，"all"=单周期

    Returns:
        MultiPeriodGAResult
    """
    if base_factors is None:
        base_factors = [c for c in factor_panel.columns if c not in {"future_return_1d", "returns"}]

    panel = _prepare_mining_panel(factor_panel, returns_panel)

    if period_mode == "year":
        period_data = _split_panel_by_year(panel)
    else:
        period_data = {"all": panel}

    period_data = {k: v for k, v in period_data.items() if v.shape[0] >= 100}
    if not period_data:
        return MultiPeriodGAResult(
            error="No valid periods (each need >= 100 rows)",
            base_factors_used=base_factors,
        )

    panel_shapes = {k: v.shape for k, v in period_data.items()}

    try:
        miner = RobustGeneticMiner(
            period_data=period_data,
            base_factors=base_factors,
            return_column="returns",
            population_size=population_size,
            n_generations=n_generations,
            max_depth=max_depth,
            eval_sample_ratio=eval_sample_ratio,
            transform_bias=0.7,
            early_stop_patience=6,
        )
        result = miner.run()

        best: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in result.best_factors or []:
            if not isinstance(item, dict):
                continue
            expr = item.get("expression", "")
            if not isinstance(expr, str) or not expr or expr in seen:
                continue
            seen.add(expr)
            entry: dict[str, Any] = {
                "rank": len(best) + 1,
                "expression": expr,
                "fitness": float(item.get("fitness", 0.0)),
                "ic_mean": float(item.get("ic_mean", 0.0)),
                "ic_ir": float(item.get("ic_ir", 0.0)),
                "ic_positive_ratio": float(item.get("ic_positive_ratio", 0.0)),
                "complexity": count_expression_complexity(expr),
                "n_nodes": count_nodes(expr),
                "depth": expr_depth(expr),
                "n_periods_valid": int(item.get("n_periods_valid", 0)),
                "all_positive": bool(item.get("all_positive", False)),
                "multi_factor_penalty": float(item.get("multi_factor_penalty", 0.0)),
            }
            if "period_ic_irs" in item:
                entry["period_ic_irs"] = item["period_ic_irs"]
            best.append(entry)

        if miner._population is not None:
            for ind in miner._population[:max(10, population_size // 2)]:
                try:
                    expr = ind[0]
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

        fh = result.fitness_history
        gen_stats = result.generation_stats
        n_gens_run = int(gen_stats.get("n_generations", 0) if gen_stats else 0)
        early = bool(getattr(result, "early_stopped", False))

        return MultiPeriodGAResult(
            best_factors=best,
            period_names=list(period_data.keys()),
            n_generations_run=n_gens_run,
            early_stopped=early,
            population_size=population_size,
            base_factors_used=base_factors,
            panel_shapes=panel_shapes,
        )
    except Exception as e:
        logger.exception("Multi-period GA failed: %s", e)
        return MultiPeriodGAResult(
            error=str(e),
            base_factors_used=base_factors,
            panel_shapes=panel_shapes,
        )


__all__ = ["MultiPeriodGAResult", "run_multi_period_ga"]
