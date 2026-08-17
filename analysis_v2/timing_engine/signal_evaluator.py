"""Comprehensive signal evaluation: invert, vote, daily, redesign.

Tests all 4 approaches on the 42-day dataset and outputs comparison.
"""

from __future__ import annotations

import bisect
import logging
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..core.utils import invert_direction
from .config import VoteThresholds
from .signal_validator import SignalEvent, SignalValidator
from .voting import VotingAggregator

logger = logging.getLogger(__name__)


@dataclass
class ApproachResult:
    name: str
    description: str
    hit_rate: float
    sharpe: float
    total_events: int
    n_signals: int
    best_signal: str = ""
    best_hit_rate: float = 0.0


def evaluate_approach_a_invert(
    events: list[SignalEvent], bars: list[dict], lookaheads: tuple[int, ...] = (1, 3, 5)
) -> ApproachResult:
    """Approach A: Invert signal directions (buy→sell, sell→buy)."""
    inverted = []
    for ev in events:
        new_dir = invert_direction(ev.direction)
        inverted.append(
            SignalEvent(ev.signal_name, new_dir, ev.strength, ev.bar_time, ev.bar_close)
        )
    v = SignalValidator()
    for e in inverted:
        v.add_signal(e)
    report = v.validate(
        bars, lookaheads=lookaheads, min_directional=1, dedup_per_bar=True
    )
    # Overall average hit rate
    all_hits = []
    for _name, s in report.per_signal.items():
        all_hits.append(s.hit_rate_1)
    avg_hr = float(np.mean(all_hits)) if all_hits else 0
    avg_sh = (
        float(np.mean([s.sharpe_1 for s in report.per_signal.values()]))
        if report.per_signal
        else 0
    )
    best_sig = (
        max(report.per_signal.items(), key=lambda x: x[1].hit_rate_1)
        if report.per_signal
        else ("", 0)
    )
    return ApproachResult(
        name="A: Invert",
        description="Flip buy↔sell directions",
        hit_rate=avg_hr,
        sharpe=avg_sh,
        total_events=len(inverted),
        n_signals=len(report.per_signal),
        best_signal=best_sig[0] if isinstance(best_sig, tuple) else "",
        best_hit_rate=best_sig[1].hit_rate_1
        if isinstance(best_sig, tuple) and len(best_sig) > 1
        else 0,
    )


def evaluate_approach_b_vote(
    events: list[SignalEvent], bars: list[dict], lookaheads: tuple[int, ...] = (1, 3, 5)
) -> ApproachResult:
    """Approach B: VotingAggregator combines per-bar signal groups."""
    from .orchestrator import SignalResult

    def _bar_idx(bars, target):
        times = [b["time"] for b in bars]
        idx = bisect.bisect_left(times, target)
        return idx if idx < len(bars) else None

    bar_events: dict[int, list[SignalResult]] = defaultdict(list)
    for ev in events:
        trig_idx = _bar_idx(bars, ev.bar_time)
        if trig_idx is None:
            continue
        if trig_idx in bar_events:
            # Check if same signal+direction already in this bar
            existing = {(sr.signal_name, sr.direction) for sr in bar_events[trig_idx]}
            if (ev.signal_name, ev.direction) in existing:
                continue
        bar_events[trig_idx].append(
            SignalResult(
                symbol="000001",
                signal_name=ev.signal_name,
                signal_type="intraday",
                direction=ev.direction,
                strength=ev.strength,
                date=ev.bar_time,
            )
        )

    thresholds = VoteThresholds(
        min_buy_signals=2,
        min_sell_signals=2,
        strength_threshold=0.3,
        bullish_multiplier=1.5,
        bearish_multiplier=1.5,
    )
    voter = VotingAggregator(thresholds=thresholds)

    decisions = []  # (bar_idx, direction, confidence)
    for bar_idx in sorted(bar_events.keys()):
        sigs = bar_events[bar_idx]
        summary = voter.aggregate(sigs)
        decision = voter.decide(summary)
        if decision.direction != "neutral":
            decisions.append((bar_idx, decision.direction, decision.confidence))

    # Evaluate decision hit rates
    hits_1 = 0
    total_1 = 0
    for bar_idx, direction, _confidence in decisions:
        exit_idx = bar_idx + 1
        if exit_idx < len(bars):
            ret = (bars[exit_idx]["close"] / bars[bar_idx]["close"] - 1) * 100
            is_hit = (direction == "bullish" and ret > 0) or (
                direction == "bearish" and ret < 0
            )
            if is_hit:
                hits_1 += 1
            total_1 += 1

    hr = hits_1 / total_1 if total_1 else 0
    returns = []
    for bar_idx, direction, _ in decisions:
        exit_idx = bar_idx + 1
        if exit_idx < len(bars):
            ret = (bars[exit_idx]["close"] / bars[bar_idx]["close"] - 1) * 100
            if direction == "bearish":
                ret = -ret
            returns.append(ret)
    sh = (
        float(np.mean(returns) / np.std(returns))
        if len(returns) > 1 and np.std(returns) > 0
        else 0
    )

    return ApproachResult(
        name="B: Voting",
        description=f"VotingAggregator on {len(bar_events)} bars with decisions",
        hit_rate=hr,
        sharpe=sh,
        total_events=len(decisions),
        n_signals=len(set(e.signal_name for e in events)),
    )


def evaluate_approach_d_daily(
    events: list[SignalEvent], bars: list[dict], lookaheads: tuple[int, ...] = (1, 3, 5)
) -> ApproachResult:
    """Approach D: Daily signal calibration (longer frequency)."""
    v = SignalValidator()
    for e in events:
        v.add_signal(e)
    report = v.validate(
        bars, lookaheads=lookaheads, min_directional=5, dedup_per_bar=True
    )
    all_hits = [s.hit_rate_1 for s in report.per_signal.values() if s.directional >= 5]
    avg_hr = float(np.mean(all_hits)) if all_hits else 0
    avg_sh = (
        float(
            np.mean(
                [s.sharpe_1 for s in report.per_signal.values() if s.directional >= 5]
            )
        )
        if report.per_signal
        else 0
    )
    best = (
        max(report.per_signal.items(), key=lambda x: x[1].hit_rate_1)
        if report.per_signal
        else ("", None)
    )
    return ApproachResult(
        name="D: Daily",
        description="Existing daily signal hit rates",
        hit_rate=avg_hr,
        sharpe=avg_sh,
        total_events=sum(s.directional for s in report.per_signal.values()),
        n_signals=len(report.per_signal),
        best_signal=best[0] if isinstance(best, tuple) else "",
        best_hit_rate=best[1].hit_rate_1 if isinstance(best, tuple) and best[1] else 0,
    )


@dataclass
class EvaluationReport:
    results: dict[str, ApproachResult] = field(default_factory=dict)

    def print(self):
        print(f"\n{'=' * 70}")
        print("  Signal Evaluation Report")
        print(f"{'=' * 70}")
        print(
            f"  {'Approach':<20s} {'HitRate':>8s} {'Sharpe':>8s} {'Events':>8s} {'Sigs':>5s} {'BestSig':>20s} {'BestHR':>8s}"
        )
        print(
            f"  {'-' * 18:<20s} {'-' * 6:>8s} {'-' * 6:>8s} {'-' * 6:>8s} {'-' * 3:>5s} {'-' * 18:>20s} {'-' * 6:>8s}"
        )
        for _name, r in sorted(self.results.items()):
            print(
                f"  {r.name:<20s} {r.hit_rate:>7.1%} {r.sharpe:>7.3f} {r.total_events:>7d} {r.n_signals:>4d} {r.best_signal:>20s} {r.best_hit_rate:>7.1%}"
            )
        print(f"{'=' * 70}")

    def recommend(self) -> str:
        best = max(self.results.values(), key=lambda r: r.hit_rate)
        return f"Best approach: {best.name} ({best.hit_rate:.1%} hit rate)"
