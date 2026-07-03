"""registry — alpha_lab A+ 冠军注册表(继承 ChampionRegistry)。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from analysis_v2.ml.platform.registry.champion_registry import ChampionFactor, ChampionRegistry

logger = logging.getLogger(__name__)


@dataclass
class APlusChampionFactor(ChampionFactor):
    """A+ 冠军因子(含 alpha_lab 评分字段)。"""

    a_plus_score: float = 0.0
    a_plus: bool = False
    is_grade: str = "D"
    periods_evaluated: list[str] = field(default_factory=list)
    pools_evaluated: list[str] = field(default_factory=list)
    anti_overfit_score: float = 0.0


class ALChampionRegistry(ChampionRegistry):
    """alpha_lab 专用注册表。

    在 ChampionRegistry 基础上加了 A+ 专用查询方法。
    """

    def register_a_plus(
        self,
        name: str,
        expression: str,
        score: Any,
        generation: int = 0,
        parent_names: list[str] | None = None,
    ) -> APlusChampionFactor:
        """注册 APlusScore 到 registry。

        返回 ``APlusChampionFactor``(已实例化,字段从 score 提取)。
        ``metrics`` 仍写入 base ``ChampionFactor.metrics`` dict 用于序列化/查询。
        """
        a_plus_score = float(getattr(score, "total_score", 0.0))
        is_a_plus = bool(getattr(score, "is_a_plus", False))
        grade = str(getattr(score, "grade", "D"))
        ao_score = float(getattr(getattr(score, "anti_overfit", None), "score", 0.0))
        ic_hl = float(getattr(score, "ic_half_life", 0.0))
        complexity = int(getattr(score, "complexity", 0))

        period_stats = getattr(score, "period_stats", {}) or {}
        periods_evaluated = list(period_stats.keys())
        pool_scores = getattr(score, "pool_scores", {}) or {}
        pools_evaluated = list(pool_scores.keys())

        metrics: dict[str, Any] = {
            "a_plus_score": a_plus_score,
            "a_plus": is_a_plus,
            "is_grade": grade,
            "anti_overfit_score": ao_score,
            "ic_half_life": ic_hl,
            "complexity": complexity,
            "periods_evaluated": periods_evaluated,
            "pools_evaluated": pools_evaluated,
        }
        for pname, pstat in period_stats.items():
            metrics[f"ir_{pname}"] = float(getattr(pstat, "ic_ir", 0.0))
            metrics[f"ic_mean_{pname}"] = float(getattr(pstat, "ic_mean", 0.0))
        for pool_name, ps in pool_scores.items():
            metrics[f"pool_ir_{pool_name}"] = float(getattr(ps, "ic_ir", 0.0))
            metrics[f"pool_passed_{pool_name}"] = bool(getattr(ps, "passed", False))

        base = self.register(
            name=name,
            expression=expression,
            metrics=metrics,
            generation=generation,
            parent_names=parent_names,
        )

        try:
            champ = APlusChampionFactor(
                name=base.name,
                expression=base.expression,
                version=base.version,
                created_at=base.created_at,
                updated_at=base.updated_at,
                metrics=base.metrics,
                status=base.status,
                generation=base.generation,
                parent_names=list(base.parent_names),
                a_plus_score=a_plus_score,
                a_plus=is_a_plus,
                is_grade=grade,
                periods_evaluated=periods_evaluated,
                pools_evaluated=pools_evaluated,
                anti_overfit_score=ao_score,
            )
            with self._lock:
                self._champions[champ.name] = champ
                self._dirty = True
                self._save()
            return champ
        except Exception as e:
            logger.warning("APlusChampionFactor construction failed for %s: %s", name, e)
            return base  # type: ignore[return-value]

    def list_a_plus(self) -> list[ChampionFactor]:
        return [c for c in self.list_all() if c.metrics.get("a_plus", False)]

    def list_top_a_plus(self, top_k: int = 20) -> list[ChampionFactor]:
        return sorted(
            self.list_a_plus(),
            key=lambda c: c.metrics.get("a_plus_score", 0.0),
            reverse=True,
        )[:top_k]

    def list_by_grade(self, grade: str) -> list[ChampionFactor]:
        return [c for c in self.list_all() if c.metrics.get("is_grade") == grade]


__all__ = ["ALChampionRegistry", "APlusChampionFactor"]
