from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from .config import MINUTE_SIGNALS, PRE_MARKET_SIGNALS

logger = logging.getLogger(__name__)


@dataclass
class SignalSlot:
    name: str
    hit_rate: float
    n_events: int
    optimal_percentile: float
    sharpe: float
    tier: str  # predictive | anti | noise | rare
    weight: float = 1.0

    @property
    def is_active(self) -> bool:
        return self.tier in ("predictive", "anti", "rare")


@dataclass
class GoldenSignals:
    minute: list[SignalSlot] = field(default_factory=list)
    daily: list[SignalSlot] = field(default_factory=list)

    @property
    def active_minute(self) -> list[str]:
        return [s.name for s in self.minute if s.is_active]

    @property
    def active_daily(self) -> list[str]:
        return [s.name for s in self.daily if s.is_active]

    @property
    def weight_map(self) -> dict[str, float]:
        m = {}
        for s in self.minute + self.daily:
            m[s.name] = s.weight
        return m


def classify_tier(hr: float, n: int, min_events: int = 5) -> str:
    if n >= min_events and hr >= 0.55:
        return "predictive"
    if n >= min_events and hr < 0.45:
        return "anti"
    if n < min_events:
        return "rare"
    return "noise"


class SignalSelector:
    def __init__(self, calibration_path: str | None = None):
        self._calibration: dict = {}
        if calibration_path:
            with open(calibration_path) as f:
                self._calibration = json.load(f)

    def load_calibration(self, data: dict) -> None:
        self._calibration = data

    def select(self, min_events: int = 5) -> GoldenSignals:
        minute_names = list(MINUTE_SIGNALS)
        daily_names = list(PRE_MARKET_SIGNALS)

        def _build_slot(name: str) -> SignalSlot:
            c = self._calibration.get(name, {})
            hr = c.get("hit_rate_1", 0.5)
            n = c.get("n_events", 0)
            pct = c.get("optimal_percentile", 0.5)
            s = c.get("sharpe_1", 0.0)
            tier = classify_tier(hr, n, min_events=min_events)
            if tier == "predictive":
                w = 1.5
            elif tier == "anti":
                w = 0.5
            elif tier == "rare" and n > 0 and (hr <= 0.0 or hr >= 0.99):
                w = 0.3
            else:
                w = 1.0
            return SignalSlot(
                name=name,
                hit_rate=hr,
                n_events=n,
                optimal_percentile=pct,
                sharpe=s,
                tier=tier,
                weight=w,
            )

        return GoldenSignals(
            minute=[_build_slot(n) for n in minute_names],
            daily=[_build_slot(n) for n in daily_names],
        )

    @staticmethod
    def print_golden(gs: GoldenSignals) -> None:
        lines = [
            f"\n{'=' * 70}",
            "  Golden Signal List",
            f"{'=' * 70}",
            f"  {'信号名':<28s} {'级别':>10s} {'命中率':>8s} {'事件数':>8s} {'权重':>6s}",
            f"  {'-' * 26:<28s} {'-' * 8:>10s} {'-' * 6:>8s} {'-' * 6:>8s} {'-' * 4:>6s}",
        ]
        for sig in gs.minute + gs.daily:
            lines.append(
                f"  {sig.name:<28s} {sig.tier:>10s} {sig.hit_rate:>7.1%} {sig.n_events:>7d} {sig.weight:>5.1f}"
            )
        active = [s.name for s in gs.minute if s.is_active]
        lines.append("")
        lines.append(f"  Active minute signals ({len(active)}): {', '.join(active)}")
        lines.append(f"{'=' * 70}")
        print("\n".join(lines))
