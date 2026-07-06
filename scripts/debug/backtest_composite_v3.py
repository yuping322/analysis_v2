"""Backtest composite ens_equal using run_factor_strategy_backtest (pure pandas)."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis_v2.core import FactorCache
from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig, run_factor_strategy_backtest,
)

COMMISSION = 0.0003
SLIPPAGE = 0.0005
CAPITAL = 1_000_000

RUN_DIR = Path(f"data_cache/temp/backtest/composite_v3_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
RUN_DIR.mkdir(parents=True, exist_ok=True)


def main():
    cache = FactorCache()
    ohlcv = cache.load_market_panel("2024-01-01", "2026-06-30")
    close = ohlcv["close"]
    close.index = pd.to_datetime(close.index)
    close.columns = [str(c).upper() for c in close.columns]
    print(f"close: {close.shape}")

    # Benchmark: equal-weight A-share
    bench = close.pct_change(fill_method=None).mean(axis=1)

    results = []
    configs = [
        ("ens_equal", "ens_equal_top30_daily", "daily", 30, "long"),
        ("ens_equal", "ens_equal_top50_daily", "daily", 50, "long"),
        ("ens_equal", "ens_equal_top100_daily", "daily", 100, "long"),
        ("ens_equal", "ens_equal_top50_weekly", "weekly", 50, "long"),
        ("ens_equal", "ens_equal_top50_ls", "daily", 50, "long_short"),
        ("mf_rev", "mf_rev_top30_daily", "daily", 30, "long"),
        ("mf_rev", "mf_rev_top50_weekly", "weekly", 50, "long"),
    ]

    for factor_file, name, reb, top_k, direction in configs:
        fp = Path(f"output/composite_strategy/composites/{factor_file}.parquet")
        factor_df = pd.read_parquet(fp)
        factor_df.index = pd.to_datetime(factor_df.index)
        factor_df.columns = [str(c).upper() for c in factor_df.columns]

        t0 = time.time()
        # Automatically covers T+1 costs via turnover * (commission + slippage)
        cfg = FactorStrategyConfig(
            top_k=top_k,
            rebalance=reb,
            direction=direction,
            initial_capital=CAPITAL,
            commission=COMMISSION,
            slippage=SLIPPAGE,
            stamp_tax=0.001,
            enforce_t_plus_1=True,
        )
        bt = run_factor_strategy_backtest(close, factor_df, config=cfg, benchmark=bench)
        elapsed = time.time() - t0

        r = bt.result
        d = bt.diagnostics
        m = {
            "label": name,
            "sharpe": float(r.sharpe_ratio or 0),
            "annual_return": float(r.annual_return or 0),
            "max_drawdown": float(r.max_drawdown or 0),
            "total_return": float(r.total_return or 0),
            "win_rate": float(r.win_rate or 0),
            "calmar": float(r.calmar_ratio or 0),
            "ir": float(getattr(r, "information_ratio", 0) or 0),
            "avg_turnover": float(d.get("avg_turnover", 0)),
            "avg_names": float(d.get("avg_names", 0)),
            "cost_bps": float(d.get("cost_bps_per_day", 0)),
            "elapsed_s": round(elapsed, 1),
        }
        print(f"  {name:30s}  sharpe={m['sharpe']:>6.2f}  ann={m['annual_return']:>7.4%}  "
              f"mdd={m['max_drawdown']:>7.2%}  names={m['avg_names']:>4.0f}  cost={m['cost_bps']:>5.1f}bps")
        results.append(m)

    # Summary
    print(f"\n{'Label':30s} {'Sharpe':>6s} {'AnnRet':>8s} {'MDD':>8s} {'IR':>6s} {'Names':>5s} {'Cost':>7s}")
    print("-" * 75)
    for m in results:
        print(f"{m['label']:30s} {m['sharpe']:6.2f} {m['annual_return']:7.4%} "
              f"{m['max_drawdown']:7.2%} {m['ir']:6.2f} {m['avg_names']:5.0f} {m['cost_bps']:6.1f}bp")

    # Report
    bench_mean = bench.mean()
    bench_ann = (1 + bench_mean) ** 252 - 1 if bench_mean > -1 else -1
    bench_vol = bench.std() * np.sqrt(252)
    bench_sharpe = bench_ann / bench_vol if bench_vol > 1e-12 else 0

    best = max(results, key=lambda x: x["sharpe"])
    lines = [
        "# Composite Strategy Backtest (FactorStrategy)",
        "",
        f"**Period**: 2024-01-01 ~ 2026-06-30",
        f"**Universe**: A-share (~5600 stocks, ~597 trading days)",
        f"**Cost**: commission={COMMISSION*1e4:.0f}bp + slippage={SLIPPAGE*1e4:.0f}bp = {(COMMISSION+SLIPPAGE)*1e4:.0f}bp per side, T+1",
        f"**Capital**: ¥{CAPITAL:,}",
        "",
        "## Benchmark (EW A-share)",
        f"| Ann Return | Vol | Sharpe |",
        f"|---|---|---|",
        f"| {bench_ann:.2%} | {bench_vol:.2%} | {bench_sharpe:.2f} |",
        "",
        "## Results",
        "",
        "| Strategy | Sharpe | Ann Ret | MDD | IR | Avg Names | Cost/day |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in results:
        lines.append(
            f"| {m['label']} | {m['sharpe']:.2f} | {m['annual_return']:.4%} | "
            f"{m['max_drawdown']:.2%} | {m['ir']:.2f} | {m['avg_names']:.0f} | {m['cost_bps']:.1f}bp |"
        )

    check_items = [
        ("Sharpe >= 1.0 (live)", best["sharpe"] >= 1.0),
        ("Sharpe >= 0.8 (iterate)", best["sharpe"] >= 0.8),
        ("Ann return >= 10%", best["annual_return"] >= 0.10),
        ("Max DD < 20%", -best["max_drawdown"] < 0.20),
        ("Beat benchmark Sharpe", best["sharpe"] > bench_sharpe),
    ]
    lines.extend(["", "## Threshold Check", "| Criterion | Value | Status |"])
    for lbl, ok in check_items:
        status = "✅" if ok else "❌"
        lines.append(f"| {lbl} | {best['sharpe']:.2f} | {status} |")

    if best["sharpe"] >= 1.0:
        verdict = f"**GO**: Best Sharpe={best['sharpe']:.2f} >= 1.0. Continue to paper exchange."
    elif best["sharpe"] >= 0.8:
        verdict = f"**WORTH ITERATING**: Sharpe={best['sharpe']:.2f}. Fix champion → use v3 ML."
    elif best["sharpe"] < bench_sharpe:
        verdict = f"**STOP**: Sharpe={best['sharpe']:.2f} < benchmark={bench_sharpe:.2f}. Adds no value."
    else:
        verdict = f"**WEAK**: Sharpe={best['sharpe']:.2f}. Beats benchmark but insufficient for live."

    lines.extend(["", "## Verdict", "", verdict, "",
                   f"Best: `{best['label']}` (Sharpe={best['sharpe']:.2f})", ""])

    (RUN_DIR / "report.md").write_text("\n".join(lines))
    with open(RUN_DIR / "result.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RUN_DIR}/")

if __name__ == "__main__":
    main()
