"""
Calibration pipeline — routine that collects data, runs calibration,
selects golden signals, and outputs a report.

Usage:
    python -m analysis_v2.timing_engine.calibrate_pipeline --days 20 --symbol 000001
    python -m analysis_v2.timing_engine.calibrate_pipeline --quick  # 5 days fast test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd

from ..core.utils import invert_direction, trading_days
from .golden_config import build_golden_config, print_golden_config
from .market_regime import RegimeDetector
from .parameter_calibrator import ParameterCalibrator, print_calibration_report
from .signal_validator import SignalEvent, SignalValidator

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "calibration")
DEFAULT_CALIBRATION_DIR = os.path.join(PROJECT_ROOT, "data_cache", "calibration")

logger = logging.getLogger(__name__)

# Global daily data cache for the pipeline run (shared by _collect_daily and ParameterCalibrator)
_pipeline_daily_cache: dict[str, pd.DataFrame] = {}
_pipeline_orig_get_stock_daily = None


def _warm_tushare_cache(ds, symbol: str, dates: list[str]):
    """Warm the daily data cache by pre-fetching. Waits for Tushare rate limit if needed."""
    from ..core.data_context import DataSourceContext

    global _pipeline_orig_get_stock_daily, _pipeline_daily_cache
    _pipeline_orig_get_stock_daily = ds.get_stock_daily
    _pipeline_daily_cache.clear()

    def _cached_get(symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
        end_date_str = str(end_date)[:10] if end_date else end_date
        key = f"{symbol}:{end_date_str}"
        cached = _pipeline_daily_cache.get(key)
        if cached is not None:
            if count is None or len(cached) >= count:
                return cached
        raw = _pipeline_orig_get_stock_daily(
            symbol, start_date, end_date, count, adjust
        )
        if isinstance(raw, pd.DataFrame) and not raw.empty:
            _pipeline_daily_cache[key] = raw
        return raw

    # Warm: try each date, if all empty wait with exponential backoff and retry
    backoff = 5
    for attempt in range(3):
        ok = 0
        for d in dates:
            key = f"{symbol}:{d[:4]}-{d[4:6]}-{d[6:8]}"
            if key in _pipeline_daily_cache:
                ok += 1
                continue
            raw = _pipeline_orig_get_stock_daily(symbol, end_date=d, count=60)
            if isinstance(raw, pd.DataFrame) and not raw.empty:
                _pipeline_daily_cache[key] = raw
                ok += 1
        if ok > 0:
            break
        if attempt < 2:
            logger.warning(
                "  All data empty (attempt %d/3), waiting %ds before retry...",
                attempt + 1,
                backoff,
            )
            time.sleep(backoff)
            backoff *= 2

    ds.get_stock_daily = _cached_get
    DataSourceContext.set_data_source(ds)


def _ensure_ds():
    """Ensure DataSourceContext is initialized with a fast local-cache data source.

    2026-08-10：曾用 `data.eastmoney_adapter.EastMoneyDataSource()`
    显式绕开当年"慢 router/storage"，按用户指示随 eastmoney_adapter.py
    一并直接删除，不迁移——router.py/storage.py 早在 P6-B1
    （2026-08-07）就已删除，这条注释描述的场景本身已经过时。换成新栈
    `build_production_view()`（只读本地 parquet 缓存），比当年绕开的
    路径更快，不是退化。
    """
    from ..core.data_context import DataSourceContext
    from ..data import build_production_view

    ds = build_production_view()
    DataSourceContext.set_data_source(ds)
    return ds


def _get_engine():
    from .engine import TimingEngine

    return TimingEngine()


def _collect_minute(
    engine, ds, dates: list[str], max_days: int, symbol: str = "000001"
) -> tuple[list[SignalEvent], list[dict]]:
    """Collect minute signal events from historical data."""
    from .config import MINUTE_SIGNALS

    all_events = []
    bars = None
    done = 0
    t0 = time.time()

    for date in dates:
        if done >= max_days:
            break
        iso = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
        try:
            sr = engine.scan(
                symbol,
                date=iso,
                run_minute=True,
                run_daily=False,
                minute_signal_names=list(MINUTE_SIGNALS),
            )
            mdf = ds.get_stock_minute(symbol, iso, "5min")
            if isinstance(mdf.index, pd.DatetimeIndex):
                mdf = mdf[mdf.index.date == pd.Timestamp(iso).date()]
            if mdf.empty:
                continue
            day_bars = [
                {
                    "time": idx.to_pydatetime(),
                    "close": float(row["close"]),
                    "high": float(row.get("high", row["close"])),
                    "low": float(row.get("low", row["close"])),
                }
                for idx, row in mdf.iterrows()
            ]
            for sig in sr.minute_signals:
                t = (
                    sig.date
                    if hasattr(sig, "date") and sig.date
                    else day_bars[0]["time"]
                )
                if hasattr(t, "to_pydatetime"):
                    t = t.to_pydatetime()
                elif isinstance(t, str):
                    t = pd.Timestamp(t).to_pydatetime()
                c = next(
                    (b["close"] for b in day_bars if b["time"] <= t),
                    day_bars[0]["close"],
                )
                all_events.append(
                    SignalEvent(sig.signal_name, sig.direction, sig.strength, t, c)
                )
            if bars is None:
                bars = day_bars
            done += 1
            _report_progress("minute", date, len(sr.minute_signals), done, max_days, t0)
        except Exception as e:
            logger.debug("Skipping %s: %s", date, e)

    logger.info(
        "Collected %d minute events from %d days (%.1fs)",
        len(all_events),
        done,
        time.time() - t0,
    )
    return all_events, bars


def _collect_daily(
    engine, ds, dates: list[str], max_days: int, symbol: str = "000001"
) -> tuple[list[SignalEvent], list[dict]]:
    """Collect daily signal events from historical data."""
    from .config import INTRADAY_SIGNALS

    all_events = []
    bars = None
    done = 0
    t0 = time.time()

    _warm_tushare_cache(ds, symbol, dates)

    for date in dates:
        if done >= max_days:
            break
        iso = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
        try:
            # Fetch daily data ONCE (all 66 signal calls share this via cache wrapper)
            ddf = ds.get_stock_daily(symbol, end_date=iso, count=60)
            if isinstance(ddf, dict) or ddf.empty:
                logger.info(
                    "  [daily] %s: no daily data (type=%s)", date, type(ddf).__name__
                )
                continue

            # Run all 66 signals — get_stock_daily hits the cache after 1st call
            sr = engine.scan(
                symbol,
                date=iso,
                run_minute=False,
                run_daily=True,
                daily_signal_names=list(INTRADAY_SIGNALS),
            )

            n_signals = len(sr.daily_signals)
            bars = [
                {"time": idx.to_pydatetime(), "close": float(row["close"])}
                for idx, row in ddf.iterrows()
            ]
            for sig in sr.daily_signals:
                t = sig.date if hasattr(sig, "date") and sig.date else bars[-1]["time"]
                if hasattr(t, "to_pydatetime"):
                    t = t.to_pydatetime()
                elif isinstance(t, str):
                    t = pd.Timestamp(t).to_pydatetime()
                c = next(
                    (b["close"] for b in bars if b["time"] <= t), bars[-1]["close"]
                )
                all_events.append(
                    SignalEvent(sig.signal_name, sig.direction, sig.strength, t, c)
                )
            done += 1
            _report_progress("daily", date, n_signals, done, max_days, t0)
        except Exception as e:
            logger.warning("Skipping %s: %s (%s)", date, e, type(e).__name__)

    logger.info(
        "Collected %d daily events from %d days (%.1fs)",
        len(all_events),
        done,
        time.time() - t0,
    )
    return all_events, bars


def _report_progress(label, date, n, done, total, t0):
    elapsed = time.time() - t0
    logger.info("  [%s] %s: %d ev (%d/%d, %.1fs)", label, date, n, done, total, elapsed)


def _calibrate(events, bars, label: str, min_events: int = 5) -> dict:
    """Calibrate signals, both original and inverted. Returns detailed results."""
    by_name = defaultdict(list)
    for e in events:
        by_name[e.signal_name].append(e)

    results = {}
    for name, evs in sorted(by_name.items()):
        if len(evs) < min_events:
            continue

        def _eval(ev_list) -> tuple[float, int]:
            v = SignalValidator()
            for e in ev_list:
                v.add_signal(e)
            r = v.validate(
                bars, lookaheads=(1, 3, 5), min_directional=1, dedup_per_bar=True
            )
            sig = r.per_signal.get(name)
            return (sig.hit_rate_1, sig.directional) if sig else (0.0, 0)

        orig_hr, orig_n = _eval(evs)
        inv = [
            SignalEvent(
                e.signal_name,
                invert_direction(e.direction),
                e.strength,
                e.bar_time,
                e.bar_close,
            )
            for e in evs
        ]
        inv_hr, inv_n = _eval(inv)

        # Determine best version
        orig_predictive = orig_hr >= 0.55 and orig_n >= 5
        inv_predictive = inv_hr >= 0.55 and inv_n >= 5

        if orig_predictive and not inv_predictive:
            use_inverted = False
        elif inv_predictive and not orig_predictive:
            use_inverted = True
        else:
            use_inverted = inv_hr > orig_hr

        results[name] = {
            "original_hit_rate": round(orig_hr, 4),
            "inverted_hit_rate": round(inv_hr, 4),
            "n_events": orig_n,
            "use_inverted": use_inverted,
            "effective_hit_rate": round(inv_hr if use_inverted else orig_hr, 4),
            "direction": "inv" if use_inverted else "orig",
        }

    return results


def run_pipeline(
    symbol: str = "000001",
    days: int = 20,
    quick: bool = False,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> dict:
    """Main pipeline: collect → calibrate → select → report.

    Args:
        symbol: Stock code.
        days: Number of trading days to collect.
        quick: If True, collect only 5 days.
        output_dir: Directory for output files.

    Returns:
        Dict with pipeline summary.
    """
    ds = _ensure_ds()
    engine = _get_engine()
    os.makedirs(output_dir, exist_ok=True)
    t_start = time.time()

    # 1. Generate dates
    if quick:
        dates = trading_days("20260420", "20260430")
        max_min = 5
        max_daily = 3
    else:
        today = datetime.now().strftime("%Y%m%d")
        past = (datetime.now() - timedelta(days=days * 2)).strftime("%Y%m%d")
        dates = trading_days(past, today)
        max_min = days
        max_daily = min(days, 10)

    logger.info(
        "Date range: %s ~ %s (%d potential days)", dates[0], dates[-1], len(dates)
    )
    logger.info("Collecting %d minute + %d daily days...", max_min, max_daily)

    # 2. Collect daily data
    day_events, day_bars = _collect_daily(engine, ds, dates, max_daily, symbol)

    # 3. Collect minute data
    min_events, min_bars = _collect_minute(engine, ds, dates, max_min, symbol)
    if not min_events or min_bars is None:
        logger.error("No minute data collected")
        return {"error": "no minute data"}

    # 4. Calibrate
    logger.info("Calibrating minute signals (%d events)...", len(min_events))
    min_results = _calibrate(min_events, min_bars, "minute", min_events=5)

    day_results = {}
    if day_events and day_bars is not None:
        logger.info("Calibrating daily signals (%d events)...", len(day_events))
        day_results = _calibrate(day_events, day_bars, "daily", min_events=5)

    # 5. Market regime
    rd = RegimeDetector()
    regime = rd.detect(min_bars)

    # 6. Build golden signal list
    golden_minute = []
    for name, r in sorted(min_results.items()):
        sig_type = (
            "predictive"
            if r["effective_hit_rate"] >= 0.55
            else ("anti" if r["effective_hit_rate"] < 0.45 else "noise")
        )
        golden_minute.append(
            {
                "name": name,
                "hit_rate": r["effective_hit_rate"],
                "use_inverted": r["use_inverted"],
                "direction": r["direction"],
                "n_events": r["n_events"],
                "tier": sig_type,
                "weight": 1.5
                if sig_type == "predictive"
                else (0.5 if sig_type == "anti" else 1.0),
            }
        )

    golden_daily = []
    for name, r in sorted(day_results.items()):
        sig_type = (
            "predictive"
            if r["effective_hit_rate"] >= 0.55
            else ("anti" if r["effective_hit_rate"] < 0.45 else "noise")
        )
        golden_daily.append(
            {
                "name": name,
                "hit_rate": r["effective_hit_rate"],
                "use_inverted": r["use_inverted"],
                "direction": r["direction"],
                "n_events": r["n_events"],
                "tier": sig_type,
                "weight": 1.5
                if sig_type == "predictive"
                else (0.5 if sig_type == "anti" else 1.0),
            }
        )

    # 7. Parameter calibration (grid search on daily signals)
    # Skip market-breadth and market-sentiment signals that don't depend on symbol
    _SKIP_CALIBRATE = {
        "adl_divergence",
        "mcclellan",
        "above_ma_ratio",
        "nhl_ratio",
        "breadth_thrust",
        "crowding_ratio",
        "gisi",
    }
    logger.info("Calibrating signal parameters (grid search)...")
    param_cal = ParameterCalibrator()
    from .config import PRE_MARKET_SIGNALS

    cal_signals = [s for s in PRE_MARKET_SIGNALS if s not in _SKIP_CALIBRATE]
    logger.info(
        "  %d signals to calibrate (skipped %d market-level)",
        len(cal_signals),
        len(PRE_MARKET_SIGNALS) - len(cal_signals),
    )
    param_results = param_cal.calibrate_multi(
        cal_signals,
        symbol=symbol,
        end_date=dates[-1],
    )
    print_calibration_report(param_results)

    # 8. Save
    output = {
        "symbol": symbol,
        "pipeline_version": "2.0",
        "timestamp": datetime.now().isoformat(),
        "parameters": {"days_minute": max_min, "days_daily": max_daily, "quick": quick},
        "collection": {
            "minute_events": len(min_events),
            "daily_events": len(day_events),
            "regime": regime.regime.value,
            "regime_adx": round(regime.adx, 1),
            "regime_atr_pct": round(regime.atr_pct, 2),
        },
        "golden_minute": golden_minute,
        "golden_daily": golden_daily,
        "param_calibration": param_results,
        "summary": {
            "predictive_minute": sum(
                1 for g in golden_minute if g["tier"] == "predictive"
            ),
            "anti_minute": sum(1 for g in golden_minute if g["tier"] == "anti"),
            "predictive_daily": sum(
                1 for g in golden_daily if g["tier"] == "predictive"
            ),
            "anti_daily": sum(1 for g in golden_daily if g["tier"] == "anti"),
            "param_signals_calibrated": sum(
                1 for r in param_results.values() if "best_params" in r
            ),
            "total_time_s": round(time.time() - t_start, 1),
        },
    }

    path = os.path.join(output_dir, "pipeline_result.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info("Saved pipeline result to %s", path)

    # 8. Print report
    _print_report(output, output_dir)

    # 9. Generate engine-compatible golden config (directly usable by TimingEngine)
    logger.info("Generating engine config from calibration...")
    golden_path = os.path.join(output_dir, "golden_config.json")
    golden = build_golden_config(pipeline_result=output, output_path=golden_path)
    # Also save a dated copy under calibration/ pattern for auto-detection
    safe_sym = symbol.replace(".", "_")
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    cal_dir = DEFAULT_CALIBRATION_DIR
    os.makedirs(cal_dir, exist_ok=True)
    cal_path = os.path.join(cal_dir, f"{safe_sym}_timing_config_{date_str}.json")
    with open(cal_path, "w") as f:
        json.dump(golden, f, indent=2, ensure_ascii=False)
    logger.info("Saved dated config to %s", cal_path)
    print_golden_config(golden)
    logger.info("Saved engine config to %s", golden_path)

    return output


def _print_report(data: dict, output_dir: str = DEFAULT_OUTPUT_DIR):
    print(f"\n{'=' * 70}")
    print("  Signal Calibration Pipeline Report")
    print(f"  {data['symbol']}  |  {data['timestamp'][:10]}")
    print(f"{'=' * 70}")
    print(
        f"  Collection: {data['collection']['minute_events']} min + "
        f"{data['collection']['daily_events']} daily events"
    )
    print(
        f"  Regime: {data['collection']['regime'].upper()}  "
        f"ADX={data['collection']['regime_adx']}  "
        f"ATR={data['collection']['regime_atr_pct']}%"
    )
    print()

    for freq, gold in [
        ("MINUTE", data["golden_minute"]),
        ("DAILY", data["golden_daily"]),
    ]:
        if not gold:
            continue
        print(f"  ── {freq} Signals ──")
        print(
            f"  {'Signal':<28s} {'HR':>6s} {'Dir':>4s} {'N':>5s} {'Tier':>12s} {'Wt':>4s}"
        )
        print(
            f"  {'-' * 26:<28s} {'-' * 4:>6s} {'-' * 2:>4s} {'-' * 3:>5s} {'-' * 10:>12s} {'-' * 2:>4s}"
        )
        for g in gold:
            if g["n_events"] < 5:
                continue
            flag = (
                "✅"
                if g["tier"] == "predictive"
                else ("❌" if g["tier"] == "anti" else "⚡")
            )
            print(
                f"  {flag} {g['name']:<26s} {g['hit_rate']:>5.1%} "
                f"{g['direction']:>4s} {g['n_events']:>4d} {g['tier']:>12s} {g['weight']:>3.1f}"
            )
        print()

    s = data["summary"]
    print("  ── Summary ──")
    print(f"  Minute: {s['predictive_minute']} predictive, {s['anti_minute']} anti")
    print(f"  Daily:  {s['predictive_daily']} predictive, {s['anti_daily']} anti")
    print(f"  Params calibrated: {s['param_signals_calibrated']} signals")
    print(f"  Total time: {s['total_time_s']:.0f}s")
    print(f"{'=' * 70}")
    print(f"  Saved to {output_dir}/pipeline_result.json")
    print(f"{'=' * 70}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Signal calibration pipeline — collect → calibrate → golden signals"
    )
    parser.add_argument("--symbol", default="000001", help="Stock code")
    parser.add_argument("--days", type=int, default=20, help="Trading days to collect")
    parser.add_argument("--quick", action="store_true", help="Quick test (5 days)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Output directory")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

    run_pipeline(
        symbol=args.symbol, days=args.days, quick=args.quick, output_dir=args.output
    )


if __name__ == "__main__":
    main()
