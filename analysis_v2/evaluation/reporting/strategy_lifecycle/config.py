"""
LifecycleConfig — 生命周期阶段定义与晋升条件
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Stage(Enum):
    RESEARCH = "research"
    CANDIDATE = "candidate"
    PAPER = "paper"
    LIVE = "live"

    @property
    def order(self) -> int:
        return {"research": 0, "candidate": 1, "paper": 2, "live": 3}[self.value]

    @property
    def label_cn(self) -> str:
        return {
            "research": "研究",
            "candidate": "候选",
            "paper": "模拟盘",
            "live": "实盘",
        }[self.value]


_STAGE_LABEL = {s: s.label_cn for s in Stage}


def stage_label(s: Stage) -> str:
    return _STAGE_LABEL[s]


@dataclass
class LifecycleConfig:
    research_to_candidate_criteria: dict[str, float] = field(
        default_factory=lambda: {
            "cert_passed": True,
            "ledger_entry": True,
        }
    )
    candidate_to_paper_criteria: dict[str, float] = field(
        default_factory=lambda: {
            "pipeline_ready": True,
            "cert_on_file": True,
        }
    )
    paper_to_live_criteria: dict[str, float] = field(
        default_factory=lambda: {
            "tracking_error_pp": 2.0,
            "consecutive_months": 3,
        }
    )
    live_kill_criteria: dict[str, float] = field(
        default_factory=lambda: {
            "ic_nw_t_neg_quarters": 2,  # rolling 3y IC NW t < 0 连续 2 季
        }
    )
    stuck_warning_days: int = 90  # candidate/paper 滞留超过此天数 → 报告标红
