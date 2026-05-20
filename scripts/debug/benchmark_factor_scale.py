#!/usr/bin/env python
"""因子迁移性能基准：对比 compute() vs evaluate() 在大面板上的耗时。

用法::

    python scripts/debug/benchmark_factor_scale.py --factor ma_10
    python scripts/debug/benchmark_factor_scale.py --factor ma_10 --n-stocks 5000 --n-days 250
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.context import DataContext


def _build_large_panel(n_stocks: int = 5000, n_days: int = 250) -> pd.DataFrame:
    """构造 (date, symbol) 双索引大面板。"""
    rng = np.random.RandomState(42)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="B")
    symbols = [f"{i:06d}.SZ" for i in range(1, n_stocks + 1)]

    rows: list[dict] = []
    for d in dates:
        for s in symbols:
            base = rng.uniform(5, 200)
            rows.append(
                {
                    "date": d,
                    "symbol": s,
                    "open": base,
                    "high": base * 1.02,
                    "low": base * 0.98,
                    "close": base * rng.uniform(0.99, 1.01),
                    "volume": float(rng.randint(1e5, 1e7)),
                    "amount": float(rng.randint(1e6, 1e8)),
                }
            )
    return pd.DataFrame(rows)


def benchmark(factor_name: str, n_stocks: int = 1000, n_days: int = 100) -> dict:
    """对比 compute（单股逐调）与 evaluate（面板向量化）的耗时。"""
    fac = FactorRegistry.get(factor_name)

    df = _build_large_panel(n_stocks=n_stocks, n_days=n_days)

    # --- compute_batch path ---
    t0 = time.perf_counter()
    symbols = df["symbol"].unique().tolist()
    start = str(df["date"].min().date())
    end = str(df["date"].max().date())
    _batch = fac.compute_batch(symbols, start_date=start, end_date=end, count=n_days)
    t_batch = time.perf_counter() - t0

    # --- evaluate path ---
    ctx = DataContext.from_df(
        df, fac.batch_input_map(), mode="batch", symbol_col="symbol"
    )
    t0 = time.perf_counter()
    fac.evaluate(ctx)
    t_eval = time.perf_counter() - t0

    speedup = t_batch / t_eval if t_eval > 0 else float("inf")
    return {
        "factor": factor_name,
        "n_stocks": n_stocks,
        "n_days": n_days,
        "compute_batch_s": round(t_batch, 4),
        "evaluate_s": round(t_eval, 4),
        "speedup": round(speedup, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="因子迁移性能基准")
    p.add_argument("--factor", required=True, help="因子名 (如 ma_10)")
    p.add_argument("--n-stocks", type=int, default=1000)
    p.add_argument("--n-days", type=int, default=100)
    args = p.parse_args()

    print(f"Benchmarking {args.factor} on {args.n_stocks} stocks x {args.n_days} days...")
    result = benchmark(args.factor, n_stocks=args.n_stocks, n_days=args.n_days)

    print(
        f"  compute_batch:  {result['compute_batch_s']:.4f}s\n"
        f"  evaluate:       {result['evaluate_s']:.4f}s\n"
        f"  speedup:        {result['speedup']}x"
    )


if __name__ == "__main__":
    main()
