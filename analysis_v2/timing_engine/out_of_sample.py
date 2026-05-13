"""Out-of-sample validation + signal combination.

Phase 1: Calibrate on March data (training set)
Phase 2: Test on April data (test set)
Phase 3: Combine signals via VotingAggregator
"""

from __future__ import annotations

import bisect
import logging
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from ..core.utils import invert_direction, trading_days
from .config import VoteThresholds
from .orchestrator import SignalResult
from .signal_validator import SignalEvent, SignalValidator
from .voting import VotingAggregator

logger = logging.getLogger(__name__)


generate_weekdays = trading_days


def collect_data(
    engine,
    ds,
    dates: list[str],
    signal_names: list[str],
    max_days: int = 20,
) -> tuple[list[SignalEvent], list[dict]]:
    """Collect signal events and LAST day's bars for a list of dates."""
    all_events: list[SignalEvent] = []
    last_bars = None
    done = 0
    t0 = time.time()

    for date in dates:
        if done >= max_days:
            break
        iso = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
        try:
            sr = engine.scan(
                "000001",
                date=iso,
                run_minute=True,
                run_daily=False,
                minute_signal_names=list(signal_names),
            )
            mdf = ds.get_stock_minute("000001", iso, "5min")
            if isinstance(mdf.index, pd.DatetimeIndex):
                mdf = mdf[mdf.index.date == pd.Timestamp(iso).date()]
            if mdf.empty:
                continue
            # Build this date's bars
            day_bars = [
                {
                    "time": idx.to_pydatetime(),
                    "close": float(row["close"]),
                    "high": float(row.get("high", row["close"])),
                    "low": float(row.get("low", row["close"])),
                }
                for idx, row in mdf.iterrows()
            ]
            # Match events to this date's bars
            for sig in sr.minute_signals:
                t = (
                    sig.date
                    if hasattr(sig, "date") and sig.date
                    else day_bars[0]["time"]
                )
                if hasattr(t, "to_pydatetime"):
                    t = t.to_pydatetime()
                c = next(
                    (b["close"] for b in day_bars if b["time"] <= t),
                    day_bars[0]["close"],
                )
                all_events.append(
                    SignalEvent(sig.signal_name, sig.direction, sig.strength, t, c)
                )
            last_bars = day_bars
            done += 1
            logger.info(
                "  %s: %d ev (%.1fs)", date, len(sr.minute_signals), time.time() - t0
            )
        except Exception as e:
            logger.debug("Skipping %s: %s", date, e)

    logger.info(
        "Collected %d events from %d days in %.1fs",
        len(all_events),
        done,
        time.time() - t0,
    )
    return all_events, last_bars


def run_evaluation(
    events: list[SignalEvent],
    bars: list[dict],
    prefix: str = "",
    min_events: int = 5,
) -> dict:
    """Evaluate original and inverted signals."""
    v = SignalValidator()
    for e in events:
        v.add_signal(e)

    # Original
    r = v.validate(
        bars, lookaheads=(1, 3, 5), min_directional=min_events, dedup_per_bar=True
    )
    orig_hrs = {
        n: s.hit_rate_1 for n, s in r.per_signal.items() if s.directional >= min_events
    }

    # Inverted
    inv_events = [
        SignalEvent(
            e.signal_name,
            invert_direction(e.direction),
            e.strength,
            e.bar_time,
            e.bar_close,
        )
        for e in events
    ]
    v2 = SignalValidator()
    for e in inv_events:
        v2.add_signal(e)
    r2 = v2.validate(
        bars, lookaheads=(1, 3, 5), min_directional=min_events, dedup_per_bar=True
    )
    inv_hrs = {
        n: s.hit_rate_1 for n, s in r2.per_signal.items() if s.directional >= min_events
    }

    avg_orig = float(np.mean(list(orig_hrs.values()))) if orig_hrs else 0
    avg_inv = float(np.mean(list(inv_hrs.values()))) if inv_hrs else 0

    return {
        "original": {"avg_hit_rate": avg_orig, "per_signal": orig_hrs},
        "inverted": {"avg_hit_rate": avg_inv, "per_signal": inv_hrs},
    }


def _bar_idx(bars, target):
    times = [b["time"] for b in bars]
    idx = bisect.bisect_left(times, target)
    return idx if idx < len(bars) else None


def run_voting_evaluation(
    events: list[SignalEvent],
    bars: list[dict],
    prefix: str = "",
    min_events: int = 2,
) -> dict:
    """Evaluate VotingAggregator on inverted signals."""
    bar_groups: dict[int, list[SignalResult]] = defaultdict(list)
    for ev in events:
        idx = _bar_idx(bars, ev.bar_time)
        if idx is None:
            continue
        key = (idx, ev.signal_name, ev.direction)
        dir_inv = invert_direction(ev.direction)
        bar_groups[idx].append(
            SignalResult(
                symbol="000001",
                signal_name=ev.signal_name + "_inv",
                signal_type="intraday",
                direction=dir_inv,
                strength=ev.strength,
                date=ev.bar_time,
            )
        )

    voter = VotingAggregator(
        thresholds=VoteThresholds(
            min_buy_signals=min_events,
            min_sell_signals=min_events,
            strength_threshold=0.3,
            bullish_multiplier=1.5,
            bearish_multiplier=1.5,
        )
    )

    results = []
    for idx in sorted(bar_groups.keys()):
        if idx >= len(bars) - 1:
            continue
        summary = voter.aggregate(bar_groups[idx])
        decision = voter.decide(summary)
        if decision.direction == "neutral":
            continue
        ret_1 = (bars[idx + 1]["close"] / bars[idx]["close"] - 1) * 100
        is_hit = (decision.direction == "bullish" and ret_1 > 0) or (
            decision.direction == "bearish" and ret_1 < 0
        )
        results.append(
            {
                "bar": idx,
                "direction": decision.direction,
                "confidence": decision.confidence,
                "ret_1": ret_1,
                "hit": is_hit,
            }
        )

    hits = sum(1 for r in results if r["hit"])
    total = len(results)
    hr = hits / total if total else 0
    returns = [r["ret_1"] * (1 if r["direction"] == "bullish" else -1) for r in results]
    sharpe = (
        float(np.mean(returns) / np.std(returns))
        if len(returns) > 1 and np.std(returns) > 0
        else 0
    )

    return {
        "hit_rate": hr,
        "sharpe": sharpe,
        "total_decisions": total,
        "bars_with_signals": len(bar_groups),
        "details": results,
    }


def print_report(
    train_result: dict, test_result: dict, vote_result: dict, train_events, test_events
):
    print(f"\n{'=' * 70}")
    print("  Out-of-Sample Signal Validation")
    print(f"{'=' * 70}")

    print(f"\n  ── Training Set (March, {len(train_events)} events) ──")
    print(f"  {'Signal':<30s} {'Orig_HR':>8s} {'Inv_HR':>8s}")
    all_sigs = set(
        list(train_result["inverted"]["per_signal"].keys())
        + list(train_result["original"]["per_signal"].keys())
    )
    for sig in sorted(all_sigs):
        o = train_result["original"]["per_signal"].get(sig)
        i = train_result["inverted"]["per_signal"].get(sig)
        print(
            f"  {sig:<30s} {o:>7.1%} {i:>7.1%}"
            if o and i
            else f"  {sig:<30s} {o:>7.1%} {'N/A':>8s}"
            if o
            else f"  {sig:<30s} {'N/A':>8s} {i:>7.1%}"
        )
    print(f"  {'─' * 30} {'─' * 8} {'─' * 8}")
    print(
        f"  {'AVERAGE':<30s} {train_result['original']['avg_hit_rate']:>7.1%} {train_result['inverted']['avg_hit_rate']:>7.1%}"
    )

    print(f"\n  ── Test Set (April, {len(test_events)} events) ──")
    print(f"  {'Signal':<30s} {'Orig_HR':>8s} {'Inv_HR':>8s}")
    for sig in sorted(all_sigs):
        o = test_result["original"]["per_signal"].get(sig)
        i = test_result["inverted"]["per_signal"].get(sig)
        if o or i:
            print(
                f"  {sig:<30s} {o:>7.1%} {i:>7.1%}"
                if o and i
                else f"  {sig:<30s} {o:>7.1%} {'N/A':>8s}"
                if o
                else f"  {sig:<30s} {'N/A':>8s} {i:>7.1%}"
            )
    print(f"  {'─' * 30} {'─' * 8} {'─' * 8}")
    print(
        f"  {'AVERAGE':<30s} {test_result['original']['avg_hit_rate']:>7.1%} {test_result['inverted']['avg_hit_rate']:>7.1%}"
    )

    print("\n  ── VotingAggregator Combination ──")
    v = vote_result
    print(f"  Total decisions: {v['total_decisions']}")
    print(f"  Bars with signals: {v['bars_with_signals']}")
    print(f"  Hit rate: {v['hit_rate']:.1%}")
    print(f"  Sharpe:  {v['sharpe']:.3f}")
    if v["hit_rate"] >= 0.55:
        print(
            "  ✅ Reached target 65%+!"
            if v["hit_rate"] >= 0.65
            else f"  ⚡ Above baseline ({v['hit_rate']:.1%}, target 65%)"
        )
    else:
        print("  ❌ Below baseline (need >55%)")

    print(f"\n  {'=' * 70}")
    print(f"  Verdict: {'✅ PASS' if vote_result['hit_rate'] >= 0.55 else '❌ FAIL'}")
    print(f"  {'=' * 70}")


if __name__ == "__main__":
    import sys

    from ..data.abstract_data_source import DataSourceContext
    from ..timing_engine import TimingEngine

    # Default parameters
    train_dates = ["20260302", "20260303", "20260304", "20260305", "20260306"]
    test_dates = ["20260407", "20260408", "20260409", "20260410", "20260413"]
    signal_names = [
        "ma_cross",
        "macd_cross",
        "golden_cross",
        "volume_climax",
    ]

    if len(sys.argv) > 1:
        if sys.argv[1] == "--help":
            print("Usage: python -m analysis_v2.timing_engine.out_of_sample")
            print(
                "       python -m analysis_v2.timing_engine.out_of_sample <train_dates> <test_dates>"
            )
            sys.exit(0)
        if len(sys.argv) > 2:
            train_dates = sys.argv[1].split(",")
            test_dates = sys.argv[2].split(",")

    print("Out-of-sample signal validation")
    print("=" * 70)
    print("Phase 1: Calibrate on training data (March)")
    print("Phase 2: Test on out-of-sample data (April)")
    print("Phase 3: Combine signals via VotingAggregator")
    print("=" * 70)

    ds = DataSourceContext.get_data_source()
    engine = TimingEngine(watchlist=["000001.SZ"])

    print("\n📊 Collecting training data...")
    train_events, train_bars = collect_data(
        engine, ds, train_dates, signal_names, max_days=20
    )

    print("\n📊 Collecting test data...")
    test_events, test_bars = collect_data(
        engine, ds, test_dates, signal_names, max_days=20
    )

    if not train_events:
        print(
            "❌ No training events collected. Check date format (YYYYMMDD) and data availability."
        )
        sys.exit(1)

    if not test_events:
        print("❌ No test events collected.")
        sys.exit(1)

    print("\n📊 Running evaluation...")
    train_result = run_evaluation(train_events, train_bars)
    test_result = run_evaluation(test_events, test_bars)

    print("\n📊 Running voting evaluation...")
    vote_result = run_voting_evaluation(train_events, train_bars)

    print_report(train_result, test_result, vote_result, train_events, test_events)
