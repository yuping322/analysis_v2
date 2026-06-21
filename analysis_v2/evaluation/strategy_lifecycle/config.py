"""
LifecycleConfig — 生命周期阶段定义与晋升条件
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Stage(Enum):
    RESEARCH = "research"
    VERIFIED = "verified"
    PRODUCTION = "production"
    LIVE = "live"

    @property
    def order(self) -> int:
        return {"research": 0, "verified": 1, "production": 2, "live": 3}[self.value]

    @property
    def label_cn(self) -> str:
        return {"research": "研究", "verified": "验证", "production": "生产", "live": "实盘"}[self.value]


_STAGE_LABEL = {s: s.label_cn for s in Stage}


def stage_label(s: Stage) -> str:
    return _STAGE_LABEL[s]


@dataclass
class LifecycleConfig:
    research_to_verified_criteria: dict[str, float] = field(default_factory=lambda: {
        "min_sharpe": 0.5, "min_ic": 0.02, "oos_passed": True,
    })
    verified_to_production_criteria: dict[str, float] = field(default_factory=lambda: {
        "pipeline_ready": True, "oos_sharpe": 0.3,
    })
    production_to_live_criteria: dict[str, float] = field(default_factory=lambda: {
        "trading_infra_ready": True, "risk_approved": True,
    })
    stuck_warning_days: int = 90
