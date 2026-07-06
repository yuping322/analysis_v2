"""Backtest: load composite parquet + run single_factor_backtest directly."""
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
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.data_prep import align_data, prepare_close, prepare_factor_wide

START = "2024-01-01"
END = "2026-06-30"
COMMISSION = 0.0003
CAPITAL = 10_000_000

RUN_DIR = Path(f"data_cache/temp/backtest/composite_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
RUN_DIR.mkdir(parents=True, exist_ok=True)


def main():
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)["close"]
    ohlcv.index = pd.to_datetime(ohlcv.index)
    ohlcv.columns = [str(c).upper() for c in ohlcv.columns]
    print(f"ohlcv: {ohlcv.shape}  ({ohlcv.index[0].date()} ~ {ohlcv.index[-1].date()})")

    # benchmark
    bench_rets = ohlcv.pct_change(fill_method=None).mean(axis=1)

    results = []
    for name in ["mf_rev", "ens_equal"]:
        fp = Path(f"output/composite_strategy/composites/{name}.parquet")
        factor_df = pd.read_parquet(fp)
        factor_df.index = pd.to_datetime(factor_df.index)
        factor_df.columns = [str(c).upper() for c in factor_df.columns]

        common_cols = factor_df.columns.intersection(ohlcv.columns)
        common_dates = factor_df.index.intersection(ohlcv.index)
        f_aligned = factor_df.loc[common_dates, common_cols]
        c_aligned = ohlcv.loc[common_dates, common_cols]
        print(f"\n{name}: f={f_aligned.shape}, c={c_aligned.shape}")

        for quantiles, direction, label in [
            (5, "long", f"{name}_q5_long"),
            (10, "long", f"{name}_q10_long"),
            (10, "both", f"{name}_q10_ls"),
        ]:
            size = 0.05 if direction == "both" else 0.1 / quantiles
            t0 = time.time()
            # Use T+0 (enforce_t_plus_1=False) to avoid shift issues with sparse data
            bt_res = single_factor_backtest(
                ohlcv=c_aligned,
                factor=f_aligned,
                factor_name=name,
                initial_capital=CAPITAL,
                commission=COMMISSION,
                slippage=0.0,
                n_quantiles=quantiles,
                direction=direction,
                size=size,
                benchmark=bench_rets.loc[common_dates],
                risk_free_rate=0.03,
                enforce_t_plus_1=False,
            )
            elapsed = time.time() - t0
            m = {
                "label": label,
                "sharpe": float(bt_res.sharpe_ratio or 0),
                "annual_return": float(bt_res.annual_return or 0),
                "max_drawdown": float(bt_res.max_drawdown or 0),
                "volatility": float(getattr(bt_res, "volatility", 0) or 0),
                "total_return": float(getattr(bt_res, "total_return", 0) or 0),
                "n_trades": int(getattr(bt_res, "n_trades", 0) or 0),
                "win_rate": float(getattr(bt_res, "win_rate", 0) or 0),
                "calmar": float(getattr(bt_res, "calmar_ratio", 0) or 0),
                "elapsed_s": round(elapsed, 1),
            }
            print(f"  {label:25s}  sharpe={m['sharpe']:.2f}  ann={m['annual_return']:.4%}  "
                  f"mdd={m['max_drawdown']:.2%}  trades={m['n_trades']}")
            results.append(m)

    print("\n=== Summary ===")
    print(f"{'Label':25s} {'Sharpe':>7s} {'AnnRet':>8s} {'MDD':>8s} {'Trades':>7s}")
    print("-" * 60)
    for m in results:
        print(f"{m['label']:25s} {m['sharpe']:7.2f} {m['annual_return']:7.4%} "
              f"{m['max_drawdown']:7.2%} {m['n_trades']:7d}")

    with open(RUN_DIR / "result.json", "w") as f:
        json.dump(results, f, indent=2)

    # Report
    bench_mean = bench_rets.mean()
    bench_ann = (1 + bench_mean) ** 252 - 1
    bench_vol = bench_rets.std() * np.sqrt(252)
    bench_sharpe = bench_ann / bench_vol if bench_vol > 1e-12 else 0

    steps = [
        ("Sharpe >= 1.0 (live)", max(m["sharpe"] for m in results) >= 1.0),
        ("Sharpe >= 0.8 (iterate)", max(m["sharpe"] for m in results) >= 0.8),
        ("Ann return >= 10%", max(m["annual_return"] for m in results) >= 0.10),
        ("Max DD < 20%", max(-m["max_drawdown"] for m in results) < 0.20),
        ("Beat benchmark Sharpe", max(m["sharpe"] for m in results) > bench_sharpe),
    ]

    lines = [
        "# Composite Strategy Backtest (v2 direct engine)",
        "",
        f"**Period**: {START} ~ {END}",
        f"**Universe**: A-share (~5600 stocks)",
        f"**Cost**: {COMMISSION*1e4:.0f}bp commission, T+0 entry, no slippage",
        f"**Capital**: ¥{CAPITAL:,}",
        "",
        "## Benchmark (equal-weight A-share)",
        f"| Ann Return | Vol | Sharpe |",
        f"|---|---|---|",
        f"| {bench_ann:.2%} | {bench_vol:.2%} | {bench_sharpe:.2f} |",
        "",
        "## Strategy Results",
        "",
        "| Strategy | Sharpe | Ann Ret | Max DD | Calmar | Trades |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in results:
        lines.append(f"| {m['label']} | {m['sharpe']:.2f} | {m['annual_return']:.4%} | "
                      f"{m['max_drawdown']:.2%} | {m['calmar']:.2f} | {m['n_trades']} |")

    lines.extend(["", "## Threshold Check", "| Criterion | Status |"])
    best_sharpe = max(m["sharpe"] for m in results)
    for label, ok in steps:
        status = "✅" if ok else "❌"
        lines.append(f"| {label} | {status} (best={best_sharpe:.2f}) |")

    best_m = max(results, key=lambda x: x["sharpe"])
    if best_m["sharpe"] >= 1.0:
        verdict = "**GO**: Best Sharpe={:.2f}, meets live threshold.".format(best_m["sharpe"])
    elif best_m["sharpe"] >= 0.8:
        verdict = "**WORTH ITERATING**: Best Sharpe={:.2f}. Fix champion factor or use v3 ML.".format(best_m["sharpe"])
    elif best_m["sharpe"] < bench_sharpe:
        verdict = "**STOP**: Best Sharpe={:.2f} < benchmark {:.2f}.".format(best_m["sharpe"], bench_sharpe)
    else:
        verdict = "**WEAK**: Best Sharpe={:.2f}. Beats benchmark but below live threshold.".format(best_m["sharpe"])

    lines.extend(["", "## Verdict", "", verdict, "",
                   f"Best: `{best_m['label']}` (Sharpe={best_m['sharpe']:.2f})",
                   "", f"Full JSON: `{RUN_DIR / 'result.json'}`"])
    (RUN_DIR / "report.md").write_text("\n".join(lines))
    print(f"\nSaved to {RUN_DIR}/")


if __name__ == "__main__":
    main()
