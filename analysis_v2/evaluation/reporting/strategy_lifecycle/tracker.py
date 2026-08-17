"""
StrategyLifecycleTracker — 策略状态追踪

跟踪每个策略所处的生命周期阶段、滞留原因、关键证据。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from .config import LifecycleConfig, Stage, stage_label

Bottleneck = Literal[
    "data_infra",
    "no_pipeline",
    "no_live_channel",
    "strategy_flaw",
    "verification_missing",
]


@dataclass
class StrategyLifecycleEntry:
    name: str
    stage: Stage
    profit_potential: int
    stuck_reason: str
    stuck_since: datetime | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    bottleneck: Bottleneck | None = None

    @property
    def stuck_days(self) -> int:
        if self.stuck_since is None:
            return 0
        return (datetime.now() - self.stuck_since).days

    def is_stuck(self, warning_days: int = 90) -> bool:
        return self.stuck_days > warning_days

    def summary(self) -> str:
        stage_cn = stage_label(self.stage)
        stuck = f", 滞留{self.stuck_days}d" if self.stuck_since else ""
        return f"{self.name}: {stage_cn} (潜力{self.profit_potential}/5{stuck}) — {self.stuck_reason}"


class StrategyStatus:
    RESEARCH = "research"
    VERIFIED = "verified"
    PRODUCTION = "production"
    LIVE = "live"


class StrategyLifecycleTracker:
    def __init__(self, config: LifecycleConfig | None = None):
        self.config = config or LifecycleConfig()
        self._entries: dict[str, StrategyLifecycleEntry] = {}

    def register(self, entry: StrategyLifecycleEntry) -> None:
        self._entries[entry.name] = entry

    def batch_register(self, entries: list[StrategyLifecycleEntry]) -> None:
        for e in entries:
            self._entries[e.name] = e

    def get(self, name: str) -> StrategyLifecycleEntry | None:
        return self._entries.get(name)

    def get_by_stage(self, stage: Stage) -> list[StrategyLifecycleEntry]:
        return [e for e in self._entries.values() if e.stage == stage]

    def promote(
        self, name: str, new_stage: Stage, reason: str = ""
    ) -> StrategyLifecycleEntry | None:
        entry = self._entries.get(name)
        if entry is None:
            return None
        entry.stage = new_stage
        entry.stuck_reason = reason
        entry.stuck_since = None
        return entry

    def mark_stuck(self, name: str, reason: str) -> None:
        entry = self._entries.get(name)
        if entry is None:
            return
        entry.stuck_reason = reason
        if entry.stuck_since is None:
            entry.stuck_since = datetime.now()

    def all(self) -> list[StrategyLifecycleEntry]:
        return sorted(self._entries.values(), key=lambda e: e.stage.order)

    def count_by_stage(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self._entries.values():
            key = e.stage.value
            counts[key] = counts.get(key, 0) + 1
        return counts

    def conversion_rate(self, from_stage: Stage, to_stage: Stage) -> float:
        from_count = len(self.get_by_stage(from_stage))
        total = len(self._entries)
        if total == 0:
            return 0.0
        from_plus = sum(
            1 for e in self._entries.values() if e.stage.order >= from_stage.order
        )
        to_plus = sum(
            1 for e in self._entries.values() if e.stage.order >= to_stage.order
        )
        if from_plus == 0:
            return 0.0
        return to_plus / from_plus

    def stuck_strategies(
        self, warning_days: int | None = None
    ) -> list[StrategyLifecycleEntry]:
        wd = warning_days or self.config.stuck_warning_days
        return [e for e in self._entries.values() if e.is_stuck(wd)]

    def bottleneck_analysis(self) -> dict[str, list[str]]:
        analysis: dict[str, list[str]] = {}
        for e in self._entries.values():
            key = e.bottleneck or "unknown"
            if key not in analysis:
                analysis[key] = []
            analysis[key].append(e.name)
        return analysis

    def summary_text(self) -> str:
        lines = []
        lines.append(f"策略生命周期总览 ({len(self._entries)} 个策略)")
        lines.append("")
        for stage in Stage:
            entries = self.get_by_stage(stage)
            lines.append(f"{stage_label(stage)}: {len(entries)} 个")
            for e in entries:
                lines.append(f"  {e.summary()}")
        lines.append("")
        stuck = self.stuck_strategies()
        if stuck:
            lines.append(f"滞留策略 ({len(stuck)} 个):")
            for e in stuck:
                lines.append(f"  {e.summary()}")
        return "\n".join(lines)
