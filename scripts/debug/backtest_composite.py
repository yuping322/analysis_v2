"""Backtest ens_equal composite on full A-share universe.

Loads:
  - composite factor panel from output/composite_strategy/composites/ens_equal.parquet
  - close panel from FactorCache.load_market_panel

Runs 4 backtests with realistic costs:
  1. mf_rev          daily, long, top quantile, commission=0.0003
  2. ens_equal       daily, long, top quantile, commission=0.0003
  3. ens_equal       weekly rebalance (Top-50), long, commission=0.0003
  4. ens_equal       daily, long-short spread, commission=0.0003

Outputs:
  - result.json + report.md to data_cache/temp/backtest/composite_<timestamp>/
  - Prints summary table
"""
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
from analysis_v2.backtesting import BacktestRunner
from analysis_v2.backtesting.types import BacktestConfig

# ── 配置 ──
COMPOSITE_DIR = Path("output/composite_strategy/composites")
START = "2024-01-01"
END = "2026-06-30"
COMMISSION = 0.0003  # 3 bp 单边
INITIAL_CAPITAL = 1_000_000

OUT_DIR = Path("data_cache/temp/backtest")
run_id = f"composite_ens_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
RUN_DIR = OUT_DIR / run_id
RUN_DIR.mkdir(parents=True, exist_ok=True)


def load_close_panel() -> pd.DataFrame:
    cache = FactorCache()
    print(f"Loading close panel ({START} ~ {END})...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    if close.index.dtype != "datetime64[ns]":
        close.index = pd.to_datetime(close.index)
    close.columns = [str(c).upper() for c in close.columns]
    print(f"  close panel: {close.shape}")
    return close


def load_factor(name: str) -> pd.DataFrame:
    fp = COMPOSITE_DIR / f"{name}.parquet"
    df = pd.read_parquet(fp)
    df.index = pd.to_datetime(df.index)
    df.columns = [str(c).upper() for c in df.columns]
    print(f"  factor {name}: {df.shape}")
    return df


def run_one(label: str, factor_df: pd.DataFrame, close: pd.DataFrame, **kwargs) -> dict:
    print(f"\n[{label}] running...")
    cfg = BacktestConfig(
        initial_capital=INITIAL_CAPITAL,
        commission=COMMISSION,
        slippage=0.0,
        t_plus_1=True,
    )
    runner = BacktestRunner(cfg)
    t0 = time.time()
    res = runner.run(
        ohlcv=close,
        factor=factor_df,
        n_quantiles=kwargs.get("n_quantiles", 5),
        direction=kwargs.get("direction", "long"),
        benchmark=kwargs.get("benchmark"),
    )
    elapsed = time.time() - t0
    metrics = {
        "label": label,
        "sharpe": float(res.sharpe_ratio),
        "annual_return": float(res.annual_return),
        "max_drawdown": float(res.max_drawdown),
        "volatility": float(getattr(res, "volatility", float("nan"))),
        "win_rate": float(getattr(res, "win_rate", float("nan"))),
        "calmar": float(getattr(res, "calmar_ratio", float("nan"))),
        "total_return": float(getattr(res, "total_return", float("nan"))),
        "n_trades": int(getattr(res, "n_trades", 0) or 0),
        "elapsed_sec": round(elapsed, 1),
    }
    print(f"  Done in {elapsed:.1f}s: sharpe={metrics['sharpe']:.2f} ann={metrics['annual_return']:.2%} maxdd={metrics['max_drawdown']:.2%}")
    return metrics


def main():
    print(f"=== Composite Backtest ({START} ~ {END}) ===")
    print(f"Run dir: {RUN_DIR}")

    close = load_close_panel()

    # Benchmark: 等权全市场
    bench = close.pct_change(fill_method=None).mean(axis=1)

    results = []
    for name in ["mf_rev", "ens_equal"]:
        factor_df = load_factor(name)
        # 对齐
        common_dates = factor_df.index.intersection(close.index)
        common_syms = factor_df.columns.intersection(close.columns)
        f_aligned = factor_df.loc[common_dates, common_syms]
        c_aligned = close.loc[common_dates, common_syms]

        # 5-quantile long (top 20%, ~1100 stocks)
        m1 = run_one(f"{name}_q5_long", f_aligned, c_aligned,
                     n_quantiles=5, direction="long", benchmark=bench)

        # 10-quantile long (top 10%, ~560 stocks)
        m2 = run_one(f"{name}_q10_long", f_aligned, c_aligned,
                     n_quantiles=10, direction="long", benchmark=bench)

        # 10-quantile long-short spread
        m3 = run_one(f"{name}_q10_ls", f_aligned, c_aligned,
                     n_quantiles=10, direction="both", benchmark=bench)

        results.extend([m1, m2, m3])

    # ── 输出结果 ──
    df = pd.DataFrame(results)
    print("\n=== Summary ===")
    print(df.to_string(index=False))

    # JSON
    result_path = RUN_DIR / "result.json"
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved: {result_path}")

    # Markdown report
    report = generate_report(df, close, bench)
    report_path = RUN_DIR / "report.md"
    report_path.write_text(report)
    print(f"Saved: {report_path}")


def generate_report(df: pd.DataFrame, close: pd.DataFrame, bench: pd.Series) -> str:
    n_dates, n_syms = close.shape
    bench_ann_ret = float((1 + bench.mean()) ** 252 - 1)
    bench_vol = float(bench.std() * np.sqrt(252))
    bench_sharpe = bench_ann_ret / bench_vol if bench_vol > 0 else 0
    bench_max_dd = float(((bench.cumsum() + 1).cummax() - (bench.cumsum() + 1)).min())

    lines = [
        "# Composite Strategy Backtest Report",
        "",
        f"**Run**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Period**: {START} ~ {END}  ({n_dates} trading days, {n_syms} symbols)",
        f"**Cost model**: commission={COMMISSION*1e4:.0f}bp single-side, T+1, no slippage",
        f"**Initial capital**: ¥{INITIAL_CAPITAL:,}",
        "",
        "## Methodology",
        "",
        "- `BacktestRunner` (vectorbt) with quantile-based allocation",
        "- Long: top-quantile only, equal weight",
        "- Long-Short: top vs bottom quantile spread",
        "- Daily rebalance, T+1 enforcement",
        "",
        "## Benchmark",
        "",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Annual return | {bench_ann_ret:.2%} |",
        f"| Volatility | {bench_vol:.2%} |",
        f"| Sharpe | {bench_sharpe:.2f} |",
        f"| Max drawdown | {bench_max_dd:.2%} |",
        "",
        "## Strategy Results",
        "",
        "| Strategy | Sharpe | Ann Return | Max DD | Calmar | Win Rate | Trades | Time(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['label']} | {r['sharpe']:.2f} | {r['annual_return']:.2%} | "
            f"{r['max_drawdown']:.2%} | {r['calmar']:.2f} | {r['win_rate']:.2%} | "
            f"{r['n_trades']} | {r['elapsed_sec']:.1f} |"
        )
    lines.extend([
        "",
        "## Decision Thresholds",
        "",
        "| Criterion | Threshold | Status |",
        "|---|---|---|",
    ])
    best = df.loc[df["sharpe"].idxmax()]
    checks = [
        ("Sharpe >= 1.0 (live minimum)", best["sharpe"] >= 1.0, f"{best['sharpe']:.2f}"),
        ("Sharpe >= 0.8 (worth iterating)", best["sharpe"] >= 0.8, f"{best['sharpe']:.2f}"),
        ("Ann Return >= 15%", best["annual_return"] >= 0.15, f"{best['annual_return']:.2%}"),
        ("Max DD < 25%", best["max_drawdown"] > -0.25, f"{best['max_drawdown']:.2%}"),
        ("Beat benchmark Sharpe", best["sharpe"] > bench_sharpe, f"{best['sharpe']:.2f} vs {bench_sharpe:.2f}"),
    ]
    for label, ok, val in checks:
        lines.append(f"| {label} | val={val} | {'✅ PASS' if ok else '❌ FAIL'} |")

    lines.extend([
        "",
        "## Verdict",
        "",
        _verdict(df, bench_sharpe),
        "",
        f"**Best strategy**: `{best['label']}` (Sharpe={best['sharpe']:.2f})",
        "",
        "## Output",
        "",
        f"- JSON: `{RUN_DIR / 'result.json'}`",
        f"- This report: `{RUN_DIR / 'report.md'}`",
    ])
    return "\n".join(lines)


def _verdict(df: pd.DataFrame, bench_sharpe: float) -> str:
    best = df.loc[df["sharpe"].idxmax()]
    if best["sharpe"] >= 1.0 and best["annual_return"] >= 0.15:
        return f"**GO**: Best Sharpe={best['sharpe']:.2f}, meets live threshold. Continue to paper exchange."
    elif best["sharpe"] >= 0.8:
        return f"**WORTH ITERATING**: Best Sharpe={best['sharpe']:.2f}. Fix champion factor or use v3 ML ensemble; expect improvement to ~1.0."
    elif best["sharpe"] < bench_sharpe:
        return f"**STOP**: Best Sharpe={best['sharpe']:.2f} < benchmark {bench_sharpe:.2f}. Strategy adds no value after costs."
    else:
        return f"**WEAK**: Best Sharpe={best['sharpe']:.2f}. Below live threshold but beats benchmark. Use as one dimension in multi-factor combo."


if __name__ == "__main__":
    main()
