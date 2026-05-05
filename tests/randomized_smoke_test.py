"""
Randomized smoke test — runs all 15 minute-level signals with
random stocks, random dates, random parameters, over multiple iterations.

Usage:  python tests/randomized_smoke_test.py [--iters N] [--seed S]
"""

import argparse
import random
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
_TESTS_DIR = str(Path(__file__).resolve().parent)
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, _TESTS_DIR)

from test_intraday_signals import MockMinuteDataSource, _generate_minute_bars
from analysis_v2.data.abstract_data_source import DataSourceContext

# ── stock symbols (mix of SH/SZ, real-looking and edge-case) ──────────────
STOCK_POOL = [
    "000001.SZ", "000002.SZ", "000858.SZ", "002415.SZ",
    "600000.SH", "600036.SH", "600519.SH", "600900.SH",
    "300750.SZ", "688981.SH",
    # edge cases
    "000001",        # no suffix
    "000001.SZ ",    # trailing space
    "SZ000001",      # weird format
    "A00001",        # invalid
    "",              # empty
]

# ── trading dates (2026, spread across months) ──────────────────────────
DATE_POOL = [
    "2026-01-05", "2026-01-15", "2026-02-02", "2026-02-18",
    "2026-03-09", "2026-03-23", "2026-04-01", "2026-04-15",
    "2026-04-30", "2026-05-04", "2026-05-11",
    "2026-06-01", "2026-06-30",
    "2026-12-01",                          # year boundary
    "2026-04-31",                          # invalid date
    "", None, "not-a-date", "2026/04/30",  # malformed
]

# ── bar counts (partial vs full day) ────────────────────────────────────
BAR_COUNT_POOL = [5, 8, 12, 18, 24, 30, 36, 42, 48, 60]

# ── each signal's default + random param sweeps ──────────────────────────
SIGNAL_PARAM_SWEEPS = {

    # intraday_signals.py
    "IntradayVWAPSignal": {
        "cls": "analysis_v2.signals.intraday_signals.IntradayVWAPSignal",
        "params": lambda s: {
            "std_multiplier": s.uniform(0.5, 4.0),
            "lookback": int(s.uniform(5, 40)),
        },
    },
    "IntradayMomentumSignal": {
        "cls": "analysis_v2.signals.intraday_signals.IntradayMomentumSignal",
        "params": lambda s: {
            "window": int(s.uniform(5, 30)),
            "overbought": s.uniform(0.005, 0.05),
            "oversold": s.uniform(-0.05, -0.005),
        },
    },
    "VolumeProfileSignal": {
        "cls": "analysis_v2.signals.intraday_signals.VolumeProfileSignal",
        "params": lambda s: {
            "bins": int(s.uniform(10, 40)),
            "value_area_pct": s.uniform(0.5, 0.9),
            "lookback": int(s.uniform(5, 30)),
        },
    },
    "IntradayBreakoutSignal": {
        "cls": "analysis_v2.signals.intraday_signals.IntradayBreakoutSignal",
        "params": lambda s: {
            "donchian_window": int(s.uniform(5, 40)),
            "atr_window": int(s.uniform(5, 30)),
            "atr_multiplier": s.uniform(0.5, 4.0),
        },
    },
    "IntradayMTFSignal": {
        "cls": "analysis_v2.signals.intraday_signals.IntradayMTFSignal",
        "params": lambda s: {
            "rsi_window": int(s.uniform(7, 21)),
            "oversold": int(s.uniform(20, 35)),
            "overbought": int(s.uniform(65, 80)),
        },
    },
    "IntradayOpeningGapSignal": {
        "cls": "analysis_v2.signals.intraday_signals.IntradayOpeningGapSignal",
        "params": lambda s: {
            "gap_threshold": s.uniform(0.002, 0.03),
            "confirm_bars": int(s.uniform(1, 5)),
        },
    },
    "IntradayVolumeSpikeSignal": {
        "cls": "analysis_v2.signals.intraday_signals.IntradayVolumeSpikeSignal",
        "params": lambda s: {
            "lookback": int(s.uniform(3, 20)),
            "multiplier": s.uniform(1.2, 5.0),
        },
    },
    "IntradayTimePatternSignal": {
        "cls": "analysis_v2.signals.intraday_signals.IntradayTimePatternSignal",
        "params": lambda s: {},
    },
    "IntradayPullbackSignal": {
        "cls": "analysis_v2.signals.intraday_signals.IntradayPullbackSignal",
        "params": lambda s: {
            "up_threshold": s.uniform(0.002, 0.02),
            "pullback_pct": s.uniform(0.001, 0.01),
            "min_bars": int(s.uniform(2, 8)),
        },
    },
    "IntradayAmihudLiquiditySignal": {
        "cls": "analysis_v2.signals.intraday_signals.IntradayAmihudLiquiditySignal",
        "params": lambda s: {
            "lookback": int(s.uniform(3, 15)),
        },
    },

    # minute_signals.py
    "MinuteMACrossSignal": {
        "cls": "analysis_v2.signals.minute_signals.MinuteMACrossSignal",
        "params": lambda s: {
            "fast": int(s.uniform(3, 15)),
            "slow": int(s.uniform(10, 40)),
        },
    },
    "MinuteRSISignal": {
        "cls": "analysis_v2.signals.minute_signals.MinuteRSISignal",
        "params": lambda s: {
            "window": int(s.uniform(7, 30)),
            "overbought": int(s.uniform(65, 85)),
            "oversold": int(s.uniform(15, 35)),
        },
    },
    "MinuteMACDSignal": {
        "cls": "analysis_v2.signals.minute_signals.MinuteMACDSignal",
        "params": lambda s: {
            "fast": int(s.uniform(5, 15)),
            "slow": int(s.uniform(15, 40)),
            "signal": int(s.uniform(5, 15)),
        },
    },
    "MinuteBollingerBreakoutSignal": {
        "cls": "analysis_v2.signals.minute_signals.MinuteBollingerBreakoutSignal",
        "params": lambda s: {
            "window": int(s.uniform(10, 40)),
            "num_std": s.uniform(1.0, 4.0),
        },
    },
    "MinuteVolumeBreakoutSignal": {
        "cls": "analysis_v2.signals.minute_signals.MinuteVolumeBreakoutSignal",
        "params": lambda s: {
            "window": int(s.uniform(5, 40)),
            "multiplier": s.uniform(1.2, 5.0),
        },
    },
}

# ── dynamic data generators ─────────────────────────────────────────────

REGIME_GENERATORS = {
    "flat": lambda n, s, base=100: (
        base + s.normal(0, 0.1, n),
        np.full(n, 50000 + s.integers(-5000, 5000)),
    ),
    "uptrend": lambda n, s, base=100: (
        base * (1 + np.linspace(0, s.uniform(0.005, 0.05), n)) + s.normal(0, 0.05, n),
        np.full(n, 50000 + s.integers(-10000, 10000)),
    ),
    "downtrend": lambda n, s, base=100: (
        base * (1 + np.linspace(0, -s.uniform(0.005, 0.05), n)) + s.normal(0, 0.05, n),
        np.full(n, 50000 + s.integers(-10000, 10000)),
    ),
    "volatile": lambda n, s, base=100: (
        base + np.cumsum(s.normal(0, 0.3, n)),
        np.full(n, 50000 + s.integers(0, 100000)),
    ),
    "gap+spike": lambda n, s, base=100: (
        base + np.cumsum(np.where(s.random(n) > 0.9, s.normal(0.01, 0.005, n), s.normal(0, 0.001, n))),
        50000 + np.where(s.random(n) > 0.85, s.integers(200000, 500000), s.integers(-20000, 20000)),
    ),
    "low_volume": lambda n, s, base=100: (
        base + s.normal(0, 0.1, n),
        np.full(n, max(1, int(s.uniform(1, 100)))),
    ),
    "zero_volume": lambda n, s, base=100: (
        base + s.normal(0, 0.1, n),
        np.zeros(n),
    ),
    "nan_inf": lambda n, s, base=100: (
        np.where(s.random(n) > 0.95, np.inf, base + s.normal(0, 0.2, n)),
        np.where(s.random(n) > 0.95, np.nan, np.full(n, 50000.0)),
    ),
}


def build_bars(n_bars, regime_name, seed_mod):
    s = np.random.default_rng(42 + seed_mod)
    close, volume = REGIME_GENERATORS[regime_name](n_bars, s)

    open_p = close * (1 + s.normal(0, 0.001, n_bars))
    high_p = np.maximum(open_p, close) * (1 + abs(s.normal(0, 0.002, n_bars)))
    low_p = np.minimum(open_p, close) * (1 - abs(s.normal(0, 0.002, n_bars)))

    morning = pd.date_range("2026-04-30 09:35", periods=min(n_bars, 24), freq="5min")
    afternoon = pd.date_range("2026-04-30 13:05", periods=max(0, n_bars - 24), freq="5min")
    index = morning.append(afternoon)[:n_bars]

    return pd.DataFrame({
        "open": open_p, "high": high_p, "low": low_p,
        "close": close, "volume": volume, "amount": close * volume,
    }, index=index)


# ── stats ────────────────────────────────────────────────────────────────

stats = {"total": 0, "passed": 0, "failed": 0, "errors": []}


def try_import(cls_path):
    parts = cls_path.split(".")
    mod_path = ".".join(parts[:-1])
    cls_name = parts[-1]
    import importlib
    mod = importlib.import_module(mod_path)
    return getattr(mod, cls_name)


def run_one(name, cfg, stock, date_str, n_bars, regime, iteration, rng_seed):
    stats["total"] += 1

    try:
        Cls = try_import(cfg["cls"])
    except Exception as e:
        stats["errors"].append(f"[IMPORT] {name}: {e}")
        stats["failed"] += 1
        return

    # build data
    df = build_bars(n_bars, regime, rng_seed)

    # inject prev_close mock for opening gap signal if needed
    ds = MockMinuteDataSource(minute_df=df)
    if name == "IntradayOpeningGapSignal":
        if not df.empty and "close" in df.columns:
            prev = float(df["close"].iloc[0]) * (1 + random.uniform(-0.03, 0.03))
            ds.get_stock_daily = lambda *a, **kw: pd.DataFrame({
                "close": [prev], "open": [prev * 0.99],
                "high": [prev * 1.01], "low": [prev * 0.98],
                "volume": [10000000], "amount": [prev * 10000000],
            }, index=pd.DatetimeIndex([pd.Timestamp("2026-04-29")]))

    # random params
    params = cfg["params"](random.Random(rng_seed))

    try:
        sig = Cls(data_source=ds, **params)
    except TypeError as e:
        stats["errors"].append(f"[INIT] {name}({params}): {e}")
        stats["failed"] += 1
        return

    try:
        result = sig.detect(stock, date_str)
    except Exception as e:
        trace = traceback.format_exc()
        stats["errors"].append(f"[DETECT] {name}(stock={stock!r}, date={date_str!r}, n_bars={n_bars}, regime={regime}, params={params}): {e}\n{trace}")
        stats["failed"] += 1
        return

    # verify contract
    required_cols = {"date", "type", "direction", "strength", "metadata"}
    if not result.empty:
        missing = required_cols - set(result.columns)
        if missing:
            stats["errors"].append(f"[CONTRACT] {name} missing columns {missing}")
            stats["failed"] += 1
            return

        for _, row in result.iterrows():
            if row["direction"] not in ("buy", "sell", "hold"):
                stats["errors"].append(f"[DIRECTION] {name}: invalid direction {row['direction']}")
                stats["failed"] += 1
                return
            if not isinstance(row["strength"], (int, float, np.floating)):
                stats["errors"].append(f"[STRENGTH] {name}: invalid strength type {type(row['strength'])}")
                stats["failed"] += 1
                return
            if not 0.0 <= row["strength"] <= 2.0:
                stats["errors"].append(f"[STRENGTH_RANGE] {name}: strength {row['strength']} out of range")
                stats["failed"] += 1
                return
            if not isinstance(row["metadata"], dict):
                stats["errors"].append(f"[METADATA] {name}: metadata not a dict")
                stats["failed"] += 1
                return

    stats["passed"] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=200, help="total iterations")
    parser.add_argument("--seed", type=int, default=42, help="rng seed")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    signal_names = list(SIGNAL_PARAM_SWEEPS.keys())

    for it in range(args.iters):
        name = rng.choice(signal_names)
        cfg = SIGNAL_PARAM_SWEEPS[name]
        stock = rng.choice(STOCK_POOL)
        date_str = rng.choice(DATE_POOL)
        n_bars = rng.choice(BAR_COUNT_POOL)
        regime = rng.choice(list(REGIME_GENERATORS.keys()))
        seed_mod = rng.randint(0, 99999)

        run_one(name, cfg, stock, date_str, n_bars, regime, it, seed_mod)

        if (it + 1) % 50 == 0:
            print(f"[{it+1}/{args.iters}] passed={stats['passed']} failed={stats['failed']} errors={len(stats['errors'])}", file=sys.stderr)

    # ── summary ──
    print(f"\n{'='*60}")
    print(f"Randomized smoke test results")
    print(f"{'='*60}")
    print(f"  Total runs:   {stats['total']}")
    print(f"  Passed:       {stats['passed']}")
    print(f"  Failed:       {stats['failed']}")
    print(f"  Error count:  {len(stats['errors'])}")

    if stats["failed"] > 0:
        print(f"\n  First 20 errors:")
        for i, err in enumerate(stats["errors"][:20]):
            print(f"\n  --- Error #{i+1} ---")
            for line in err.strip().split("\n"):
                print(f"  {line}")

    # return exit code
    sys.exit(0 if stats["failed"] == 0 else 1)


if __name__ == "__main__":
    main()
