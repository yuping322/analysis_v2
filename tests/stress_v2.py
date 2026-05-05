#!/usr/bin/env python3
"""
V2 Stress Test — even more aggressive than v1.

New attacks:
- Empty DataFrames, 1-row DataFrames
- All-zero prices, all-negative prices
- Extreme outlier prices (1e10, -1e10)
- Non-numeric columns (string "NaN", None)
- Missing required columns (no close, no volume)
- Duplicate index timestamps
- Monotonic bar close causing zero rolling std (division by zero)
- Every signal with ALL default params (tests 0 edge)
- Every signal with extreme params

Repeats batches until failures found or max_batches reached.
"""

import importlib, random, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PROJECT_ROOT)
from tests.test_intraday_signals import MockMinuteDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

# ── More degenerate data modes ──────────────────────────────────────────
def _ts(base_h=9, base_m=35, n=48):
    m = pd.date_range("2026-04-30 09:35", periods=min(n, 24), freq="5min")
    a = pd.date_range("2026-04-30 13:05", periods=max(0, n - 24), freq="5min")
    return m.append(a)[:n]

DATA_GENERATORS = {
    "normal":        lambda s, n: (s.normal(100, 1, n),       np.abs(s.normal(50000, 10000, n)).astype(float)),
    "monotonic":     lambda s, n: (np.linspace(100, 105, n),  np.full(n, 50000.0)),
    "flat_zero":     lambda s, n: (np.zeros(n),               np.zeros(n)),
    "all_neg":       lambda s, n: (np.full(n, -100.0),        np.full(n, 50000.0)),
    "huge_outliers": lambda s, n: (np.where(s.random(n)>0.95, 1e10 * s.choice([-1,1]), s.normal(100,1,n)), np.abs(s.normal(50000,10000,n)).astype(float)),
    "all_same":      lambda s, n: (np.full(n, 100.0),         np.full(n, 50000.0)),
    "nan_close":     lambda s, n: (np.full(n, np.nan),        np.full(n, 50000.0)),
    "inf_close":     lambda s, n: (np.full(n, np.inf),        np.full(n, 50000.0)),
    "sparse":        lambda s, n: (np.full(n, np.nan),        np.full(n, np.nan)),
    "three_bars":    lambda s, n: (np.array([100, 101, 100.5] + [np.nan]*(n-3)), np.array([50000]*3 + [np.nan]*(n-3))),
    "duplicate_idx": lambda s, n: (s.normal(100, 1, n),       np.abs(s.normal(50000, 10000, n)).astype(float)),
}

# ── Attack variants per signal type ──────────────────────────────────────
SIGNAL_DB = {
    "IntradayVWAPSignal":           ("analysis_v2.signals.intraday_signals", [{}]),
    "IntradayMomentumSignal":       ("analysis_v2.signals.intraday_signals", [{}, {"window": 1}, {"overbought": 0}, {"oversold": 0}]),
    "VolumeProfileSignal":          ("analysis_v2.signals.intraday_signals", [{}, {"bins": 2}, {"bins": 1000}]),
    "IntradayBreakoutSignal":       ("analysis_v2.signals.intraday_signals", [{}, {"donchian_window": 100, "atr_window": 100}]),
    "IntradayMTFSignal":            ("analysis_v2.signals.intraday_signals", [{}, {"rsi_window": 2}, {"oversold": 0}, {"overbought": 100}]),
    "IntradayOpeningGapSignal":     ("analysis_v2.signals.intraday_signals", [{}, {"gap_threshold": 0}, {"confirm_bars": 0}]),
    "IntradayVolumeSpikeSignal":    ("analysis_v2.signals.intraday_signals", [{}, {"lookback": 1}, {"multiplier": 0}]),
    "IntradayTimePatternSignal":    ("analysis_v2.signals.intraday_signals", [{}]),
    "IntradayPullbackSignal":       ("analysis_v2.signals.intraday_signals", [{}, {"up_threshold": 0}, {"pullback_pct": 0}, {"min_bars": 0}]),
    "IntradayAmihudLiquiditySignal":("analysis_v2.signals.intraday_signals", [{}, {"lookback": 1}]),
    "MinuteMACrossSignal":          ("analysis_v2.signals.minute_signals", [{}, {"fast": 1, "slow": 2}]),
    "MinuteRSISignal":              ("analysis_v2.signals.minute_signals", [{}, {"window": 2}, {"oversold": 0}, {"overbought": 100}]),
    "MinuteMACDSignal":             ("analysis_v2.signals.minute_signals", [{}, {"fast": 1, "slow": 2, "signal": 1}]),
    "MinuteBollingerBreakoutSignal":("analysis_v2.signals.minute_signals", [{}, {"window": 2}, {"num_std": 0}]),
    "MinuteVolumeBreakoutSignal":   ("analysis_v2.signals.minute_signals", [{}, {"window": 2}, {"multiplier": 0}]),
}

STOCKS = ["000001.SZ", "000001", "", None, " ", "中文", "A"*200, "NaN"]
DATES  = ["2026-04-30", "", None, "not-a-date", "2026/04/30", "2026-13-01", "0000-00-00"]
BAR_N  = [0, 1, 2, 3, 5, 10, 24, 48, 60, 100]

def make_df(gen_name, n_bars, seed_off):
    s = np.random.default_rng(42 + seed_off)
    if n_bars == 0:
        return pd.DataFrame(columns=["open","high","low","close","volume","amount"])

    close, volume = DATA_GENERATORS[gen_name](s, n_bars)
    # For duplicate_idx mode, return df with single time then duplicate
    if gen_name == "duplicate_idx":
        idx = pd.DatetimeIndex([pd.Timestamp("2026-04-30 09:35")] * n_bars)
    else:
        idx = _ts(9, 35, n_bars)

    open_p   = close * (1 + s.normal(0, 0.001, n_bars))
    high_p   = np.maximum(open_p, close) * (1 + np.abs(s.normal(0, 0.002, n_bars)))
    low_p    = np.minimum(open_p, close) * (1 - np.abs(s.normal(0, 0.002, n_bars)))
    amount   = close * volume

    return pd.DataFrame({
        "open": open_p[:n_bars], "high": high_p[:n_bars], "low": low_p[:n_bars],
        "close": close[:n_bars], "volume": volume[:n_bars], "amount": amount[:n_bars],
    }, index=idx)


def make_df_missing_cols():
    """Return DF missing 'close' column."""
    df = pd.DataFrame({"open": [100], "high": [101], "low": [99], "volume": [50000]}, index=pd.DatetimeIndex([pd.Timestamp("2026-04-30 09:35")]))
    return df


REQUIRED_COLS = {"date", "type", "direction", "strength", "metadata"}


def check_violations(result, name):
    v = []
    for _, row in result.iterrows():
        if row["direction"] not in ("buy", "sell", "hold"):
            v.append(f"dir={row['direction']}")
        s = row["strength"]
        if not isinstance(s, (int, float, np.floating)):
            v.append(f"str type={type(s).__name__}")
        elif not np.isfinite(s):
            v.append(f"str={s}")
        elif not (0.0 <= s <= 1.0):
            v.append(f"str={s}")
        if not isinstance(row["metadata"], dict):
            v.append(f"meta={type(row['metadata']).__name__}")
    return v


def try_import(mod_path, cls_name):
    return getattr(importlib.import_module(mod_path), cls_name)


def main():
    batch_size = 300
    max_batches = 200

    stats = {"total": 0, "passed": 0, "failed": 0, "batches": 0, "errors": []}
    global_rng = random.Random(99999)

    for batch in range(1, max_batches + 1):
        local_rng = random.Random(global_rng.randint(0, 999999))
        any_fail = False

        for _ in range(batch_size):
            name = local_rng.choice(list(SIGNAL_DB.keys()))
            mod_path, param_list = SIGNAL_DB[name]
            params = local_rng.choice(param_list)
            stock = local_rng.choice(STOCKS)
            date_str = local_rng.choice(DATES)
            n_bars = local_rng.choice(BAR_N)
            gen_name = local_rng.choice(list(DATA_GENERATORS.keys()))
            is_missing_cols = local_rng.random() < 0.05  # 5% chance missing cols

            stats["total"] += 1

            try:
                if is_missing_cols:
                    df = make_df_missing_cols()
                else:
                    df = make_df(gen_name, n_bars, local_rng.randint(0, 99999))

                ds = MockMinuteDataSource(minute_df=df)
                if name == "IntradayOpeningGapSignal" and not df.empty and "close" in df.columns:
                    prev = float(df["close"].iloc[0]) * (1 + local_rng.uniform(-0.1, 0.1))
                    ds.get_stock_daily = lambda *a, **kw: pd.DataFrame({"close": [prev]}, index=pd.DatetimeIndex([pd.Timestamp("2026-04-29")]))

                Cls = try_import(mod_path, name)
                sig = Cls(data_source=ds, **params)
                result = sig.detect(stock, date_str)
            except Exception as e:
                tb = traceback.format_exc()
                stats["errors"].append(f"[EXCEPTION] {name} stock={stock!r} date={date_str!r} bars={n_bars} mode={gen_name} params={params} missing_cols={is_missing_cols}: {e}\n{tb}")
                stats["failed"] += 1
                any_fail = True
                continue

            if not result.empty:
                missing = REQUIRED_COLS - set(result.columns)
                if missing:
                    stats["errors"].append(f"[COL] {name} missing {missing}")
                    stats["failed"] += 1
                    any_fail = True
                    continue
                viol = check_violations(result, name)
                if viol:
                    stats["errors"].append(f"[CONTRACT] {name} stock={stock!r} bars={n_bars} mode={gen_name}: {'; '.join(viol)}")
                    stats["failed"] += 1
                    any_fail = True
                    continue

            stats["passed"] += 1

        stats["batches"] += 1
        sys.stderr.write(f"batch {batch:3d}/{max_batches}  total={stats['total']}  passed={stats['passed']}  failed={stats['failed']}\n")

        if any_fail:
            print(f"\n*** FAILURE at batch {batch} ***")
            for i, err in enumerate(stats["errors"][-5:], 1):
                lines = err.strip().split("\n")
                print(f"\n--- Error #{i} ---")
                for line in lines[:3]:
                    print(f"  {line}")
            sys.exit(1)

    print(f"\nSTRESS V2 COMPLETE — {stats['total']} iterations, {stats['failed']} failures, NO BUGS FOUND")
    sys.exit(0)


if __name__ == "__main__":
    main()
