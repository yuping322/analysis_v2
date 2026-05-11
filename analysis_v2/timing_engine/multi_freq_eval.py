"""Multi-frequency evaluation: minute (30d) + daily (10d) + comparison."""

from __future__ import annotations

import logging
import time

import numpy as np

from ..core.utils import invert_direction
from .signal_validator import SignalEvent, SignalValidator

logger = logging.getLogger(__name__)


def collect_daily(engine, ds, dates, signal_names, max_days=10):
    """Collect daily signal events."""
    events = []
    day_bars = None
    t0 = time.time()
    for i, date in enumerate(dates):
        if i >= max_days:
            break
        iso = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
        try:
            sr = engine.scan(
                "000001",
                date=iso,
                run_minute=False,
                run_daily=True,
                daily_signal_names=list(signal_names),
            )
            ddf = ds.get_stock_daily("000001", end_date=iso, count=60)
            if isinstance(ddf, dict):
                continue
            if ddf.empty:
                continue
            day_bars = [
                {"time": idx.to_pydatetime(), "close": float(row["close"])}
                for idx, row in ddf.iterrows()
            ]
            for sig in sr.daily_signals:
                t = (
                    sig.date
                    if hasattr(sig, "date") and sig.date
                    else day_bars[-1]["time"]
                )
                if hasattr(t, "to_pydatetime"):
                    t = t.to_pydatetime()
                c = next(
                    (b["close"] for b in day_bars if b["time"] <= t),
                    day_bars[-1]["close"],
                )
                events.append(
                    SignalEvent(sig.signal_name, sig.direction, sig.strength, t, c)
                )
            logger.info(
                "  %s: %d ev (%.1fs)", date, len(sr.daily_signals), time.time() - t0
            )
        except Exception as e:
            logger.debug("Skip %s: %s", date, e)
    return events, day_bars


def calibrate_and_report(events, bars, label, min_ev=5):
    """Run calibration and return results dict."""
    v = SignalValidator()
    for e in events:
        v.add_signal(e)
    cal = v.calibrate(bars, lookaheads=(1, 3, 5), min_events=min_ev)
    results = {}
    for name, r in sorted(cal.items()):
        results[name] = {
            "hit_rate": round(r.hit_rate_1, 4),
            "n_events": r.n_events,
            "optimal_pct": r.optimal_percentile,
            "predictive": r.is_predictive,
            "anti": r.is_anti_predictive,
        }
    # Inverted
    inv = [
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
    for e in inv:
        v2.add_signal(e)
    cal2 = v2.calibrate(bars, lookaheads=(1, 3, 5), min_events=min_ev)
    inv_results = {}
    for name, r in sorted(cal2.items()):
        inv_results[name] = {
            "hit_rate": round(r.hit_rate_1, 4),
            "n_events": r.n_events,
            "predictive": r.is_predictive,
            "anti": r.is_anti_predictive,
        }
    return results, inv_results


def print_comparison(minute_cal, min_inv, daily_cal, day_inv):
    print(f"\n{'=' * 80}")
    print("  Multi-Frequency Signal Evaluation")
    print(f"{'=' * 80}")

    print("\n  ── Minute Signals (30d calibration) ──")
    print(
        f"  {'Signal':<30s} {'Orig_HR':>8s} {'Inv_HR':>8s} {'N_Orig':>7s} {'Best':>10s}"
    )
    print(f"  {'-' * 28:<30s} {'-' * 6:>8s} {'-' * 6:>8s} {'-' * 5:>7s} {'-' * 8:>10s}")
    for sig in sorted(set(list(minute_cal.keys()) + list(min_inv.keys()))):
        o = minute_cal.get(sig, {})
        i = min_inv.get(sig, {})
        o_hr = o.get("hit_rate", 0)
        i_hr = i.get("hit_rate", 0)
        o_n = o.get("n_events", 0)
        best_hr = max(o_hr, i_hr)
        if o_n >= 5:
            print(
                f"  {sig:<30s} {o_hr:>7.1%} {i_hr:>7.1%} {o_n:>6d} {'Orig' if o_hr >= i_hr else 'Inv':>10s}"
            )

    print("\n  ── Daily Signals (10d calibration) ──")
    print(
        f"  {'Signal':<30s} {'Orig_HR':>8s} {'Inv_HR':>8s} {'N_Orig':>7s} {'Best':>10s}"
    )
    print(f"  {'-' * 28:<30s} {'-' * 6:>8s} {'-' * 6:>8s} {'-' * 5:>7s} {'-' * 8:>10s}")
    for sig in sorted(set(list(daily_cal.keys()) + list(day_inv.keys()))):
        o = daily_cal.get(sig, {})
        i = day_inv.get(sig, {})
        o_hr = o.get("hit_rate", 0)
        i_hr = i.get("hit_rate", 0)
        o_n = o.get("n_events", 0)
        best_hr = max(o_hr, i_hr)
        if o_n >= 5:
            print(
                f"  {sig:<30s} {o_hr:>7.1%} {i_hr:>7.1%} {o_n:>6d} {'Orig' if o_hr >= i_hr else 'Inv':>10s}"
            )

    print("\n  ── Overall Stats ──")
    min_best = [
        max(o.get("hit_rate", 0), min_inv.get(s, {}).get("hit_rate", 0))
        for s, o in minute_cal.items()
        if o.get("n_events", 0) >= 5
    ]
    day_best = [
        max(o.get("hit_rate", 0), day_inv.get(s, {}).get("hit_rate", 0))
        for s, o in daily_cal.items()
        if o.get("n_events", 0) >= 5
    ]
    print(
        f"  Minute: {len(min_best)} signals, avg_best_hr={np.mean(min_best):.1%}"
        if min_best
        else "  Minute: no signals"
    )
    print(
        f"  Daily:  {len(day_best)} signals, avg_best_hr={np.mean(day_best):.1%}"
        if day_best
        else "  Daily: no signals"
    )

    min_above50 = sum(1 for h in min_best if h >= 0.5)
    day_above50 = sum(1 for h in day_best if h >= 0.5)
    print(f"  Minute ≥50%: {min_above50}/{len(min_best)}" if min_best else "")
    print(f"  Daily  ≥50%: {day_above50}/{len(day_best)}" if day_best else "")

    if min_best and day_best:
        best_freq = "Minute" if np.mean(min_best) > np.mean(day_best) else "Daily"
        print(
            f"\n  🏆 Best frequency: {best_freq} (avg {max(np.mean(min_best), np.mean(day_best)):.1%})"
        )
    print(f"{'=' * 80}")
