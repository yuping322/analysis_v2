"""Signal forward-return validator.

For each signal event at bar T, measures the forward return at
T+1, T+3, T+5 bars to determine whether the signal was predictive.
"""

from __future__ import annotations

import bisect
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SignalEvent:
    signal_name: str
    direction: str
    strength: float
    bar_time: datetime
    bar_close: float

    @property
    def is_directional(self) -> bool:
        return self.direction in ("buy", "sell")


@dataclass
class SignalForwardStats:
    signal_name: str
    total: int
    directional: int
    buy_count: int
    sell_count: int
    avg_ret_1: float
    avg_ret_3: float
    avg_ret_5: float
    hit_rate_1: float
    hit_rate_3: float
    hit_rate_5: float
    sharpe_1: float
    sharpe_3: float
    sharpe_5: float
    details: list[dict] = field(default_factory=list)

    @property
    def avg_strength(self) -> float:
        if not self.details:
            return 0.0
        strengths = [d.get("strength", 0.0) for d in self.details]
        return sum(strengths) / len(strengths)


@dataclass
class ValidationReport:
    total_signals: int
    directional_signals: int
    overall_hit_rate_1: float
    overall_hit_rate_5: float
    overall_sharpe_1: float
    overall_sharpe_5: float
    per_signal: dict[str, SignalForwardStats]
    strong_signals: int
    weak_signals: int
    noisy_signals: int

    @property
    def strong_list(self) -> list[str]:
        return [
            n
            for n, s in self.per_signal.items()
            if s.directional >= 10 and s.hit_rate_1 >= 0.55
        ]

    @property
    def weak_list(self) -> list[str]:
        return [
            n
            for n, s in self.per_signal.items()
            if s.directional >= 10 and s.hit_rate_1 < 0.45
        ]


def _to_dt(v):
    if isinstance(v, str):
        s = str(v).replace("-", "")[:8]
        return datetime.strptime(s, "%Y%m%d")
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    return v


def _precompute_bar_times(bars: list[dict]) -> list[datetime]:
    return [_to_dt(b["time"]) for b in bars]


def _find_bar_index(
    bars: list[dict], target_time, bar_times: list[datetime] = None
) -> int | None:
    """Binary search for first bar index where bar['time'] >= target_time."""
    if bar_times is not None:
        times = bar_times
    else:
        times = [_to_dt(b["time"]) for b in bars]
    target_time = _to_dt(target_time)
    idx = bisect.bisect_left(times, target_time)
    return idx if idx < len(bars) else None


def compute_forward_returns(
    bars: list[dict],
    signal: SignalEvent,
    lookaheads: list[int] = (1, 3, 5),
    bar_times: list[datetime] = None,
) -> dict:
    result = {}
    trigger_idx = _find_bar_index(bars, signal.bar_time, bar_times)
    if trigger_idx is None:
        return dict.fromkeys(lookaheads, np.nan)

    trigger_close = bars[trigger_idx]["close"]

    for la in lookaheads:
        idx = trigger_idx + la
        if idx < len(bars):
            future_close = bars[idx]["close"]
            result[la] = (future_close / trigger_close - 1) * 100
        else:
            result[la] = np.nan

    return result


@dataclass
class CalibrationEntry:
    signal_name: str
    optimal_percentile: float
    hit_rate_1: float
    hit_rate_5: float
    n_events: int
    sharpe_1: float
    overall_avg_ret_1: float
    percentile_results: dict[str, dict] = field(default_factory=dict)

    @property
    def is_predictive(self) -> bool:
        return self.n_events >= 5 and self.hit_rate_1 >= 0.55

    @property
    def is_anti_predictive(self) -> bool:
        return self.n_events >= 5 and self.hit_rate_1 < 0.45


class SignalValidator:
    """Validates signal events by measuring forward returns.

    Usage:
        validator = SignalValidator()
        for signal in signal_events:
            validator.add_signal(signal)
        bars = [{"time": bar.timestamp, "close": bar.close} for bar in timeline]
        report = validator.validate(bars)
        validator.print_report(report)
    """

    def __init__(self):
        self._events: list[SignalEvent] = []

    def add_signal(self, event: SignalEvent) -> None:
        self._events.append(event)

    def add_event(
        self,
        signal_name: str,
        direction: str,
        strength: float,
        bar_time: datetime,
        bar_close: float,
    ) -> None:
        self._events.append(
            SignalEvent(
                signal_name=signal_name,
                direction=direction,
                strength=strength,
                bar_time=bar_time,
                bar_close=bar_close,
            )
        )

    def _dedup_by_bar(self, entries: list[dict]) -> list[dict]:
        """Per-bar dedup: same (bar_idx, direction) → keep max strength."""
        deduped = {}
        for e in entries:
            key = (e["bar_idx"], e["direction"])
            if key not in deduped or e["strength"] > deduped[key]["strength"]:
                deduped[key] = e
        return list(deduped.values())

    def _filter_top_percentile(self, entries: list[dict], pct: float) -> list[dict]:
        """Keep only entries with strength >= given percentile."""
        if not entries or pct >= 1.0:
            return entries
        strengths = sorted(e["strength"] for e in entries)
        threshold = strengths[int(len(strengths) * pct)]
        return [e for e in entries if e["strength"] >= threshold]

    def validate(
        self,
        bars: list[dict],
        lookaheads: list[int] = (1, 3, 5),
        min_directional: int = 10,
        dedup_per_bar: bool = True,
        strength_percentile: float = 0.0,
        include_hold: bool = False,
        hold_flat_threshold: float = 0.005,
        bar_times: list[datetime] = None,
    ) -> ValidationReport:
        grouped: dict[str, list[dict]] = defaultdict(list)
        bar_count = len(bars)
        directional_total = 0
        bar_times = bar_times if bar_times is not None else _precompute_bar_times(bars)

        for ev in self._events:
            is_dir = ev.is_directional
            if not is_dir and not include_hold:
                continue
            if is_dir:
                directional_total += 1
            rets = compute_forward_returns(bars, ev, lookaheads, bar_times)
            trigger_idx = _find_bar_index(bars, ev.bar_time, bar_times)
            if trigger_idx is None:
                continue
            entry = {
                "signal_name": ev.signal_name,
                "direction": ev.direction,
                "strength": ev.strength,
                "bar_time": ev.bar_time,
                "bar_close": ev.bar_close,
                "bar_idx": trigger_idx,
                "forward_returns": rets,
            }
            grouped[ev.signal_name].append(entry)

        per_signal: dict[str, SignalForwardStats] = {}
        all_ret_1 = []
        all_ret_3 = []
        all_ret_5 = []

        for name, entries in sorted(grouped.items()):
            # A: per-bar dedup
            if dedup_per_bar:
                entries = self._dedup_by_bar(entries)

            # B: strength percentile filter
            if strength_percentile > 0:
                entries = self._filter_top_percentile(entries, strength_percentile)

            if not entries:
                continue
            n = len(entries)
            def _signed_return(dir_: str, ret: float) -> float:
                return -ret if dir_ == "sell" else ret

            rets_1 = [
                _signed_return(e["direction"], e["forward_returns"][1])
                for e in entries
                if not np.isnan(e["forward_returns"].get(1, np.nan))
            ]
            rets_3 = [
                _signed_return(e["direction"], e["forward_returns"][3])
                for e in entries
                if not np.isnan(e["forward_returns"].get(3, np.nan))
            ]
            rets_5 = [
                _signed_return(e["direction"], e["forward_returns"][5])
                for e in entries
                if not np.isnan(e["forward_returns"].get(5, np.nan))
            ]

            if not rets_1:
                continue

            buy_count = sum(1 for e in entries if e["direction"] == "buy")
            sell_count = sum(1 for e in entries if e["direction"] == "sell")
            hold_count = sum(1 for e in entries if e["direction"] == "hold")

            def _is_hit(dir_: str, ret: float, threshold: float) -> bool:
                if dir_ == "hold":
                    return abs(ret) < threshold
                if dir_ == "buy":
                    return ret > 0
                if dir_ == "sell":
                    return ret < 0
                return False

            hits_1 = sum(
                1
                for e in entries
                if not np.isnan(e["forward_returns"].get(1, np.nan))
                and _is_hit(
                    e["direction"], e["forward_returns"][1], hold_flat_threshold
                )
            )
            hits_3 = sum(
                1
                for e in entries
                if not np.isnan(e["forward_returns"].get(3, np.nan))
                and _is_hit(
                    e["direction"], e["forward_returns"][3], hold_flat_threshold
                )
            )
            hits_5 = sum(
                1
                for e in entries
                if not np.isnan(e["forward_returns"].get(5, np.nan))
                and _is_hit(
                    e["direction"], e["forward_returns"][5], hold_flat_threshold
                )
            )

            avg_r1 = float(np.mean(rets_1)) if rets_1 else 0.0
            avg_r3 = float(np.mean(rets_3)) if rets_3 else 0.0
            avg_r5 = float(np.mean(rets_5)) if rets_5 else 0.0
            h1 = hits_1 / len(rets_1) if rets_1 else 0.0
            h3 = hits_3 / len(rets_3) if rets_3 else 0.0
            h5 = hits_5 / len(rets_5) if rets_5 else 0.0
            s1 = (
                float(np.mean(rets_1) / np.std(rets_1))
                if len(rets_1) > 1 and np.std(rets_1) > 0
                else 0.0
            )
            s3 = (
                float(np.mean(rets_3) / np.std(rets_3))
                if len(rets_3) > 1 and np.std(rets_3) > 0
                else 0.0
            )
            s5 = (
                float(np.mean(rets_5) / np.std(rets_5))
                if len(rets_5) > 1 and np.std(rets_5) > 0
                else 0.0
            )

            per_signal[name] = SignalForwardStats(
                signal_name=name,
                total=n,
                directional=n,
                buy_count=buy_count,
                sell_count=sell_count,
                avg_ret_1=avg_r1,
                avg_ret_3=avg_r3,
                avg_ret_5=avg_r5,
                hit_rate_1=h1,
                hit_rate_3=h3,
                hit_rate_5=h5,
                sharpe_1=s1,
                sharpe_3=s3,
                sharpe_5=s5,
                details=entries,
            )

            all_ret_1.extend(rets_1)
            all_ret_3.extend(rets_3)
            all_ret_5.extend(rets_5)

        overall_returns_1 = all_ret_1
        overall_returns_5 = all_ret_5
        overall_h1 = float(np.mean(all_ret_1)) if all_ret_1 else 0.0
        overall_h5 = float(np.mean(all_ret_5)) if all_ret_5 else 0.0
        overall_s1 = (
            float(np.mean(all_ret_1) / np.std(all_ret_1))
            if len(all_ret_1) > 1 and np.std(all_ret_1) > 0
            else 0.0
        )
        overall_s5 = (
            float(np.mean(all_ret_5) / np.std(all_ret_5))
            if len(all_ret_5) > 1 and np.std(all_ret_5) > 0
            else 0.0
        )

        strong = sum(
            1
            for s in per_signal.values()
            if s.directional >= min_directional and s.hit_rate_1 >= 0.55
        )
        weak = sum(
            1
            for s in per_signal.values()
            if s.directional >= min_directional and s.hit_rate_1 < 0.45
        )
        noisy = len(per_signal) - strong - weak

        return ValidationReport(
            total_signals=len(self._events),
            directional_signals=directional_total,
            overall_hit_rate_1=float(
                sum(1 for s in per_signal.values() if s.hit_rate_1 > 0.5)
                / len(per_signal)
            )
            if per_signal
            else 0.0,
            overall_hit_rate_5=float(
                sum(1 for s in per_signal.values() if s.hit_rate_5 > 0.5)
                / len(per_signal)
            )
            if per_signal
            else 0.0,
            overall_sharpe_1=overall_s1,
            overall_sharpe_5=overall_s5,
            per_signal=per_signal,
            strong_signals=strong,
            weak_signals=weak,
            noisy_signals=noisy,
        )

    @staticmethod
    def print_report(report: ValidationReport):
        lines = []
        lines.append(f"\n{'=' * 80}")
        lines.append("  信号回测验证报告 — Forward-Return Analysis")
        lines.append(f"{'=' * 80}")
        lines.append(f"  总信号事件: {report.total_signals}")
        lines.append(f"  方向性信号: {report.directional_signals}")
        lines.append(f"  Overall 1-bar hit rate: {report.overall_hit_rate_1:.2%}")
        lines.append(f"  Overall 5-bar hit rate: {report.overall_hit_rate_5:.2%}")
        lines.append(f"  Overall Sharpe(1bar):  {report.overall_sharpe_1:.3f}")
        lines.append(f"  Overall Sharpe(5bar):  {report.overall_sharpe_5:.3f}")
        lines.append("")
        lines.append("  信号质量分布 (≥10次触发):")
        lines.append(f"    ✅ 强信号 (命中率≥55%): {report.strong_signals}")
        if report.strong_signals:
            lines.append(f"       {', '.join(report.strong_list)}")
        lines.append(f"    ⚡ 弱信号 (命中率<45%): {report.weak_signals}")
        if report.weak_signals:
            lines.append(f"       {', '.join(report.weak_list)}")
        lines.append(f"    📊 噪声信号: {report.noisy_signals}")
        lines.append("")

        lines.append(
            f"  {'信号名':<28s} {'触发':>5s} {'Buy':>5s} {'Sell':>5s} "
            f"{'R1':>7s} {'R5':>7s} {'H1':>6s} {'H5':>6s} {'S1':>6s} {'S5':>6s}"
        )
        lines.append(
            f"  {'-' * 26:<28s} {'-' * 3:>5s} {'-' * 3:>5s} {'-' * 3:>5s} "
            f"{'-' * 5:>7s} {'-' * 5:>7s} {'-' * 4:>6s} {'-' * 4:>6s} {'-' * 4:>6s} {'-' * 4:>6s}"
        )

        for name in sorted(report.per_signal.keys()):
            s = report.per_signal[name]
            if s.directional < 1:
                continue
            lines.append(
                f"  {name:<28s} {s.total:>5d} {s.buy_count:>5d} {s.sell_count:>5d} "
                f"{s.avg_ret_1:>7.3f} {s.avg_ret_5:>7.3f} "
                f"{s.hit_rate_1:>6.2%} {s.hit_rate_5:>6.2%} "
                f"{s.sharpe_1:>6.3f} {s.sharpe_5:>6.3f}"
            )

        lines.append(f"{'=' * 80}")
        print("\n".join(lines))

    @staticmethod
    def print_calibration(results: dict[str, CalibrationEntry]):
        lines = []
        lines.append(f"\n{'=' * 80}")
        lines.append("  信号参数校准结果")
        lines.append(f"{'=' * 80}")
        lines.append(
            f"  {'信号名':<28s} {'最佳pct':>8s} {'命中率':>8s} {'事件数':>8s} {'Sharpe':>8s} {'评估':>10s}"
        )
        lines.append(
            f"  {'-' * 26:<28s} {'-' * 6:>8s} {'-' * 6:>8s} {'-' * 6:>8s} {'-' * 6:>8s} {'-' * 8:>10s}"
        )
        predictive = 0
        anti = 0
        for name in sorted(results.keys()):
            r = results[name]
            label = (
                "✅ 有效"
                if r.is_predictive
                else ("❌ 反指" if r.is_anti_predictive else "⚡ 噪声")
            )
            if r.is_predictive:
                predictive += 1
            elif r.is_anti_predictive:
                anti += 1
            lines.append(
                f"  {name:<28s} {r.optimal_percentile:>7.0%} {r.hit_rate_1:>7.1%} {r.n_events:>7d} {r.sharpe_1:>7.3f} {label:>10s}"
            )
        lines.append("")
        lines.append(
            f"  Summary: 有效={predictive}  反指={anti}  噪声={len(results) - predictive - anti}"
        )
        lines.append(f"{'=' * 80}")
        print("\n".join(lines))

    def calibrate(
        self,
        bars: list[dict],
        lookaheads: list[int] = (1, 3, 5),
        min_events: int = 3,
        percentiles: list[float] = None,
        include_hold: bool = False,
    ) -> dict[str, CalibrationEntry]:
        if percentiles is None:
            percentiles = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]

        bar_times = _precompute_bar_times(bars)
        signal_names = sorted(
            set(e.signal_name for e in self._events if e.is_directional)
        )
        results: dict[str, CalibrationEntry] = {}

        for name in signal_names:
            events = [
                e for e in self._events if e.signal_name == name and e.is_directional
            ]
            if not events:
                continue

            precomputed = []
            for e in events:
                rets = compute_forward_returns(bars, e, lookaheads, bar_times)
                trigger_idx = _find_bar_index(bars, e.bar_time, bar_times)
                if trigger_idx is None:
                    continue
                precomputed.append(
                    {
                        "signal_name": e.signal_name,
                        "direction": e.direction,
                        "strength": e.strength,
                        "bar_idx": trigger_idx,
                        "forward_returns": rets,
                    }
                )

            if not precomputed:
                continue

            pct_results = {}
            for pct in percentiles:
                filtered = self._filter_top_percentile(precomputed, pct)
                deduped = self._dedup_by_bar(filtered)
                stats = self._compute_stats(deduped, lookaheads)
                pct_results[str(pct)] = stats

            candidates = [
                (p, r) for p, r in pct_results.items() if r["n"] >= min_events
            ]
            if not candidates:
                candidates = list(pct_results.items())
            best_pct_str, best = max(candidates, key=lambda x: x[1]["hit_rate_1"])
            best_pct = float(best_pct_str)

            results[name] = CalibrationEntry(
                signal_name=name,
                optimal_percentile=best_pct,
                hit_rate_1=best["hit_rate_1"],
                hit_rate_5=best["hit_rate_5"],
                n_events=best["n"],
                sharpe_1=best["sharpe_1"],
                overall_avg_ret_1=best["avg_ret_1"],
                percentile_results=pct_results,
            )

        return results

    @staticmethod
    def _compute_stats(entries: list[dict], lookaheads: list[int]) -> dict:
        if not entries:
            return {
                "hit_rate_1": 0.0,
                "hit_rate_5": 0.0,
                "n": 0,
                "sharpe_1": 0.0,
                "avg_ret_1": 0.0,
            }

        rets_1_valid = [
            (-e["forward_returns"][1] if e["direction"] == "sell" else e["forward_returns"][1])
            for e in entries
            if not np.isnan(e["forward_returns"].get(1, np.nan))
        ]
        rets_5_valid = [
            (-e["forward_returns"][5] if e["direction"] == "sell" else e["forward_returns"][5])
            for e in entries
            if not np.isnan(e["forward_returns"].get(5, np.nan))
        ]

        if not rets_1_valid:
            return {
                "hit_rate_1": 0.0,
                "hit_rate_5": 0.0,
                "n": 0,
                "sharpe_1": 0.0,
                "avg_ret_1": 0.0,
            }

        hits_1 = sum(
            1
            for e in entries
            if not np.isnan(e["forward_returns"].get(1, np.nan))
            and (
                (e["direction"] == "buy" and e["forward_returns"][1] > 0)
                or (e["direction"] == "sell" and e["forward_returns"][1] < 0)
            )
        )
        hits_5 = sum(
            1
            for e in entries
            if not np.isnan(e["forward_returns"].get(5, np.nan))
            and (
                (e["direction"] == "buy" and e["forward_returns"][5] > 0)
                or (e["direction"] == "sell" and e["forward_returns"][5] < 0)
            )
        )

        avg_r1 = float(np.mean(rets_1_valid))
        h1 = hits_1 / len(rets_1_valid) if rets_1_valid else 0.0
        h5 = hits_5 / len(rets_5_valid) if rets_5_valid else 0.0
        s1 = (
            float(np.mean(rets_1_valid) / np.std(rets_1_valid))
            if len(rets_1_valid) > 1 and np.std(rets_1_valid) > 0
            else 0.0
        )

        return {
            "hit_rate_1": h1,
            "hit_rate_5": h5,
            "n": len(entries),
            "sharpe_1": s1,
            "avg_ret_1": avg_r1,
        }
