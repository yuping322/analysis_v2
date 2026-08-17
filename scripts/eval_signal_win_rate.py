"""
Evaluate signal historical win rate.
Usage: uv run python scripts/eval_signal_win_rate.py --signals s1,s2,... --output results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def _get_symbol_pool(size=100) -> list[str]:
    import glob

    pdf = None
    candidates = sorted(
        glob.glob("data_cache/market_data/daily/stock_daily/date=*-*-*")
    )
    if candidates:
        for d in reversed(candidates):
            fn = os.path.join(d, "data.parquet")
            try:
                pdf = pd.read_parquet(fn)
                if len(pdf) > 1000:
                    break
            except Exception:
                continue
        if pdf is None or len(pdf) == 0:
            pdf = pd.read_parquet(os.path.join(candidates[0], "data.parquet"))
    if pdf is None or pdf.empty or "symbol" not in pdf.columns:
        logger.warning("Symbol pool fallback: no valid parquet found")
        return ["000001.SZ", "000002.SZ", "000858.SZ", "002415.SZ", "600519.SH"]
    all_symbols = sorted(pdf["symbol"].unique().tolist())
    rng = np.random.RandomState(42)
    chosen = rng.choice(
        all_symbols, min(size, len(all_symbols)), replace=False
    ).tolist()
    result = []
    for s in chosen:
        code, exch = s.split(".")
        result.append(f"{code}.{exch.upper()}")
    return result


def _get_forward_returns(
    symbol: str, dates: list[str], ds, fwd_days: list[int]
) -> dict:
    try:
        start = min(dates) if dates else "2020-01-01"
        end = max(dates) if dates else "2026-06-30"
        df = ds.get_stock_daily(symbol, start_date=start, end_date=end)
        if df.empty or "close" not in df.columns:
            return {}
        df = df.sort_index()
        close = df["close"].values
        idx_map = {str(d.date()): i for i, d in enumerate(df.index)}
        result = {}
        for signal_date in dates:
            sd = signal_date[:10]
            if sd not in idx_map:
                continue
            i = idx_map[sd]
            fwd = {}
            for fd in fwd_days:
                j = min(i + fd, len(close) - 1)
                if j > i and close[i] > 0:
                    fwd[str(fd)] = float(close[j] / close[i] - 1)
                else:
                    fwd[str(fd)] = None
            result[sd] = fwd
        return result
    except Exception:
        return {}


def evaluate_signal(
    signal_name: str,
    symbols: list[str],
    end_date: str = "2026-05-01",
    fwd_days: list[int] | None = None,
    max_stocks: int = 50,
) -> dict:
    if fwd_days is None:
        fwd_days = [5, 20]

    from analysis_v2.data.context import DataSourceContext
    from analysis_v2.signals.base import SignalRegistry

    ds = DataSourceContext.get_data_source()
    DataSourceContext.set_data_source(ds)

    cls = SignalRegistry.get(signal_name)
    signal = cls()

    tf = getattr(cls, "timeframe", "daily")
    if tf not in ("daily", ""):
        return {
            "name": signal_name,
            "signal_type": getattr(cls, "signal_type", ""),
            "timeframe": tf,
            "description": getattr(cls, "description", ""),
            "skipped": True,
            "skip_reason": f"Non-daily timeframe: {tf}",
            "triggers": 0,
            "win_rate_5": None,
            "win_rate_20": None,
            "avg_return_5": None,
            "avg_return_20": None,
        }

    start_time = time.time()
    all_triggers: list[dict] = []

    for sym in symbols[:max_stocks]:
        try:
            result = signal.detect(sym, end_date=end_date)
            if result is None or result.empty:
                continue
            if "date" not in result.columns:
                continue
            result = result.copy()
            result["symbol"] = sym
            all_triggers.append(result)
        except Exception as e:
            logger.debug("Signal %s failed on %s: %s", signal_name, sym, e)
            continue

    if not all_triggers:
        elapsed = time.time() - start_time
        return {
            "name": signal_name,
            "signal_type": getattr(cls, "signal_type", ""),
            "timeframe": tf,
            "description": getattr(cls, "description", ""),
            "error": None,
            "triggers": 0,
            "win_rate_5": None,
            "win_rate_20": None,
            "avg_return_5": None,
            "avg_return_20": None,
            "avg_strength": None,
            "buy_pct": None,
            "sell_pct": None,
            "stocks_with_signals": 0,
            "stocks_tested": min(len(symbols), max_stocks),
            "elapsed_s": round(elapsed, 1),
        }

    triggers_df = pd.concat(all_triggers, ignore_index=True)
    triggers_df["date_str"] = triggers_df["date"].apply(
        lambda x: str(x)[:10] if hasattr(x, "str") else str(x)[:10]
    )

    stocks_with = triggers_df["symbol"].nunique()
    total_triggers = len(triggers_df)
    buy_count = (triggers_df["direction"] == "buy").sum()
    sell_count = (triggers_df["direction"] == "sell").sum()

    if "strength" in triggers_df.columns:
        avg_strength = float(triggers_df["strength"].mean())
    else:
        avg_strength = None

    results_5: list[float] = []
    results_20: list[float] = []

    for sym, grp in triggers_df.groupby("symbol"):
        dates = grp["date_str"].tolist()
        fwd = _get_forward_returns(sym, dates, ds, fwd_days)
        for _, row in grp.iterrows():
            sd = row["date_str"]
            if sd in fwd:
                if fwd[sd].get("5") is not None:
                    results_5.append(fwd[sd]["5"])
                if fwd[sd].get("20") is not None:
                    results_20.append(fwd[sd]["20"])

    win_rate_5 = float(np.mean([r > 0 for r in results_5])) if results_5 else None
    win_rate_20 = float(np.mean([r > 0 for r in results_20])) if results_20 else None
    avg_return_5 = float(np.mean(results_5)) if results_5 else None
    avg_return_20 = float(np.mean(results_20)) if results_20 else None

    elapsed = time.time() - start_time
    return {
        "name": signal_name,
        "signal_type": getattr(cls, "signal_type", ""),
        "timeframe": tf,
        "description": getattr(cls, "description", ""),
        "error": None,
        "triggers": total_triggers,
        "buy_signals": int(buy_count),
        "sell_signals": int(sell_count),
        "win_rate_5": win_rate_5,
        "win_rate_20": win_rate_20,
        "avg_return_5": avg_return_5,
        "avg_return_20": avg_return_20,
        "avg_strength": avg_strength,
        "buy_pct": float(buy_count / total_triggers) if total_triggers else None,
        "sell_pct": float(sell_count / total_triggers) if total_triggers else None,
        "stocks_with_signals": int(stocks_with),
        "stocks_tested": min(len(symbols), max_stocks),
        "triggers_per_stock": round(total_triggers / max(stocks_with, 1), 2),
        "elapsed_s": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--signals", type=str, required=True, help="Comma-separated signal names"
    )
    parser.add_argument("--output", type=str, required=True, help="Output JSON path")
    parser.add_argument("--symbols", type=int, default=80, help="Stock pool size")
    parser.add_argument(
        "--max-stocks", type=int, default=50, help="Max stocks per signal"
    )
    parser.add_argument(
        "--end-date", type=str, default="2026-05-01", help="Detection end date"
    )
    args = parser.parse_args()

    signal_names = [s.strip() for s in args.signals.split(",")]
    symbols = _get_symbol_pool(args.symbols)
    print(
        f"Signals: {len(signal_names)}, Stock pool: {len(symbols)}, Max per signal: {args.max_stocks}"
    )

    results = []
    for i, name in enumerate(signal_names):
        print(f"  [{i + 1}/{len(signal_names)}] {name} ...", end="", flush=True)
        try:
            r = evaluate_signal(
                name, symbols, end_date=args.end_date, max_stocks=args.max_stocks
            )
            results.append(r)
            trig = r.get("triggers", 0)
            wr5 = r.get("win_rate_5")
            wr20 = r.get("win_rate_20")
            wr5_str = f"{wr5:.1%}" if wr5 is not None else "N/A"
            wr20_str = f"{wr20:.1%}" if wr20 is not None else "N/A"
            print(f" triggers={trig}, WR5={wr5_str}, WR20={wr20_str}")
        except Exception as e:
            print(f" FAILED: {e}")
            results.append({"name": name, "error": str(e)})

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nDone. Results saved to {args.output}")
    print(
        f"Signals evaluated: {len(results)}, with triggers: {sum(1 for r in results if r.get('triggers', 0) > 0)}"
    )


if __name__ == "__main__":
    main()
