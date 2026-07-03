#!/usr/bin/env python3
"""
Strategy A — 全链路官方模块回测 + IC 评估 + 图表

使用 analysis_v2.backtesting 和 analysis_v2.evaluation 官方模块，
数据从 factors_cache/ 加载（绕过 DuckDB）。

输出:
  - results/official_backtest_results.json    — 9 策略 × 4 期间指标
  - results/official_ic_evaluation.json       — 因子 IC 评估
  - results/official_full_report.md           — 完整报告
  - results/charts/                           — 图表
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

project_root = Path(__file__).resolve().parent.parent.parent.parent
FACTOR_DIR = project_root / "scripts/strategy_a/factors_cache"
OUTPUT_DIR = project_root / "scripts/strategy_a/results"
CHART_DIR = OUTPUT_DIR / "charts"

STRATEGIES = {
    "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
    "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
    "S1_YoyOnly": {"yoy_eps_q": 1.0},
    "S2_GrowthFlow": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
    "S3_LiqOnly": {"liquidity_amihud": 1.0},
    "S4_DefOnly": {"defense_profitability": 1.0},
    "S5_DimOnly": {"dim_quality": 1.0},
    "S6_FlowOnly": {"flow_net_mom_20": 1.0},
    "S12_StrategyA": {
        "defense_profitability": 0.40, "dim_quality": 0.30,
        "liquidity_amihud": 0.15, "flow_net_mom_20": 0.15,
    },
}

PERIODS = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]


def load_factors():
    """Load factors from cache."""
    close = pd.read_parquet(FACTOR_DIR / "close.parquet").sort_index()
    rets = close.pct_change().fillna(0.0)
    factors = {
        "yoy_eps_q": pd.read_parquet(FACTOR_DIR / "yoy_eps_q.parquet").sort_index(),
        "defense_profitability": pd.read_parquet(FACTOR_DIR / "defense_profitability.parquet").sort_index(),
        "dim_quality": pd.read_parquet(FACTOR_DIR / "dim_quality.parquet").sort_index(),
        "liquidity_amihud": pd.read_parquet(FACTOR_DIR / "liquidity_amihud.parquet").sort_index(),
        "flow_net_mom_20": pd.read_parquet(FACTOR_DIR / "flow_net_mom_20.parquet").sort_index(),
    }
    return close, factors, rets


def safe_rank(fp: pd.DataFrame) -> pd.DataFrame:
    return fp.rank(axis=1, pct=True).clip(0.01, 0.99)


def build_composite(factors: dict[str, pd.DataFrame], weights: dict[str, float],
                    close: pd.DataFrame) -> pd.DataFrame:
    ref = next(iter(factors.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, w in weights.items():
        rk = safe_rank(factors[name])
        comp += (rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5) * w
    return comp.reindex(index=close.index).sort_index()


# ════════════════════════════════════════════════════════════════
# PART 1: Backtest via backtesting.factor_strategy
# ════════════════════════════════════════════════════════════════

def run_official_backtest(close, composite, *, top_k=30, rebalance="weekly", cost_bp=0.8):
    """Run backtest using analysis_v2.backtesting.factor_strategy."""
    t_start = time.time()
    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )
    cfg = FactorStrategyConfig(
        top_k=top_k,
        rebalance=rebalance,
        direction="long",
        commission=0.0003,
        slippage=0.0005,
        stamp_tax=0.001,
        max_single_weight=0.1,
    )
    result = run_factor_strategy_backtest(close, composite, config=cfg)
    r = result.result
    return {
        "total_return": float(r.total_return),
        "annual_return": float(r.annual_return),
        "sharpe_ratio": float(r.sharpe_ratio),
        "max_drawdown": float(r.max_drawdown),
        "calmar_ratio": float(r.calmar_ratio),
        "win_rate": float(r.win_rate),
        "volatility": float(r.volatility),
        "sortino_ratio": float(r.sortino_ratio) if hasattr(r, 'sortino_ratio') and r.sortino_ratio else 0.0,
        "total_trades": result.diagnostics.get("avg_names", 0),
        "avg_turnover": result.diagnostics.get("avg_turnover", 0),
        "time_s": round(time.time() - t_start, 1),
    }


def backtest_all_strategies(close, factors):
    """Run official backtest for all strategies × periods."""
    t0 = time.time()
    print(f"\n{'='*80}")
    print(f"  PART 1: Official Backtest — 9 Strategies × 4 Periods")
    print(f"  First import may take ~90s (DuckDB warmup)")
    print(f"{'='*80}")

    all_results = {}
    for sname, weights in STRATEGIES.items():
        print(f"\n  [{time.time()-t0:.0f}s] Building composite: {sname} ...", end=" ", flush=True)
        comp = build_composite(factors, weights, close)
        print(f"done ({comp.shape})")

        period_results = {}
        for plabel, ps, pe in PERIODS:
            try:
                r = run_official_backtest(
                    close.loc[ps:pe], comp.loc[ps:pe],
                    top_k=30, rebalance="weekly",
                )
                period_results[plabel] = r
                print(f"    {plabel:10s} ret={r['annual_return']*100:>5.1f}% sharpe={r['sharpe_ratio']:>5.2f} "
                      f"mdd={r['max_drawdown']*100:>4.1f}% calmar={r['calmar_ratio']:>4.2f} "
                      f"turnover={r['avg_turnover']:>5.2f} [{r['time_s']:.0f}s]")
            except Exception as e:
                period_results[plabel] = {"error": str(e)}
                print(f"    {plabel:10s} ERROR: {e}")

        all_results[sname] = period_results

    # Save
    output_path = OUTPUT_DIR / "official_backtest_results.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Saved to {output_path}")

    # Print summary table
    print(f"\n{'='*130}")
    print(f"  Official Backtest Summary (Top-30, Weekly)")
    print(f"{'='*130}")
    hdr = f"  {'Strategy':25s}"
    for plabel, _, _ in PERIODS:
        hdr += f" {plabel:>13s}  "
    hdr += f" {'Avg':>10s}"
    print(hdr)
    print(f"  {'-'*128}")

    for sname in sorted(all_results.keys()):
        sres = all_results[sname]
        sharps = []
        line = f"  {sname:25s}"
        for plabel, _, _ in PERIODS:
            r = sres.get(plabel, {})
            if "error" in r:
                line += f" {'ERR':>13s}  "
            else:
                ret = r.get("annual_return", 0) * 100
                sharpe = r.get("sharpe_ratio", 0)
                line += f" {ret:>6.1f}%/{sharpe:>5.2f}  "
                sharps.append(sharpe)
        avg_s = np.mean(sharps) if sharps else 0
        line += f" {avg_s:>6.2f}  "
        print(line)

    elapsed = time.time() - t0
    print(f"\n  Total time: {elapsed:.0f}s")
    return all_results


# ════════════════════════════════════════════════════════════════
# PART 2: IC Evaluation
# ════════════════════════════════════════════════════════════════

def run_ic_evaluation(factors, rets):
    """Run IC evaluation using analysis_v2.evaluation."""
    t0 = time.time()
    print(f"\n{'='*80}")
    print(f"  PART 2: Factor IC Evaluation")
    print(f"{'='*80}")

    from analysis_v2.evaluation.statistics.fast_batch_evaluator import fast_ic_eval
    

    eval_periods = [
        ("2024全年", "2024-01-01", "2024-12-31"),
        ("2025全年", "2025-01-01", "2025-12-31"),
        ("2026H1", "2026-01-01", "2026-06-30"),
        ("全期", "2024-01-01", "2026-06-30"),
    ]

    key_factors = list(factors.keys())
    all_ic_results = {}

    for plabel, ps, pe in eval_periods:
        print(f"\n  {'─'*60}")
        print(f"  Period: {plabel} ({ps} ~ {pe})")
        print(f"  {'─'*60}")

        rets_eval = rets.loc[ps:pe]
        panels_eval = {
            k: v.loc[ps:pe]
            for k, v in factors.items()
            if isinstance(v, pd.DataFrame) and len(v.loc[ps:pe]) > 20
        }

        if not panels_eval:
            print("  No data for this period")
            continue

        try:
            result = fast_ic_eval(panels_eval, rets_eval, min_dates=15, min_stocks=30)
            if result.empty:
                print("  Empty result")
                continue

            sub = result[result["factor"].isin(key_factors)].sort_values("ic_ir", ascending=False)
            print(f"  {'Factor':<30s} {'IC_mean':>8s} {'IC_IR':>8s} {'IC_std':>8s} {'PosRate':>8s}")
            print(f"  {'-'*62}")
            period_data = {}
            for _, r in sub.iterrows():
                fn = r["factor"]
                ic_m = float(r.get("ic_mean", 0))
                ic_i = float(r.get("ic_ir", 0))
                ic_s = float(r.get("ic_std", 0))
                ic_p = float(r.get("ic_pos_ratio", 0))
                print(f"  {fn:<30s} {ic_m:>8.4f} {ic_i:>8.3f} {ic_s:>8.4f} {ic_p:>8.2%}")
                period_data[fn] = {
                    "ic_mean": ic_m, "ic_ir": ic_i,
                    "ic_std": ic_s, "ic_pos_ratio": ic_p,
                }
            all_ic_results[plabel] = period_data
        except Exception as e:
            print(f"  Error: {e}")
            all_ic_results[plabel] = {"error": str(e)}

    # Save
    ic_path = OUTPUT_DIR / "official_ic_evaluation.json"
    with open(ic_path, "w") as f:
        json.dump(all_ic_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  IC results saved to {ic_path}")
    print(f"  Time: {time.time()-t0:.0f}s")
    return all_ic_results


# ════════════════════════════════════════════════════════════════
# PART 3: Charts — Fix figsize/font
# ════════════════════════════════════════════════════════════════

def generate_charts(all_results, close, factors):
    """Generate comparison charts with fixed figsize/font."""
    t0 = time.time()
    print(f"\n{'='*80}")
    print(f"  PART 3: Charts (fixed figsize/font)")
    print(f"{'='*80}")

    # Use matplotlib directly to avoid chart_utils import issues
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    # Set global font size
    plt.rcParams.update({
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 18,
    })

    CHART_DIR.mkdir(parents=True, exist_ok=True)

    # --- Chart 1: Metrics comparison (annual return + sharpe across all strategies) ---
    metric_names = [
        ("annual_return", "年化收益", lambda x: f"{x*100:.1f}%"),
        ("sharpe_ratio", "Sharpe 比率", lambda x: f"{x:.2f}"),
        ("max_drawdown", "最大回撤", lambda x: f"{x*100:.1f}%"),
        ("calmar_ratio", "Calmar 比率", lambda x: f"{x:.2f}"),
        ("volatility", "波动率", lambda x: f"{x*100:.1f}%"),
        ("win_rate", "胜率", lambda x: f"{x*100:.1f}%"),
    ]

    strategies = sorted(all_results.keys())
    n_strat = len(strategies)
    n_metrics = len(metric_names)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, max(12, n_rows * 5)))
    axes = axes.flatten()
    colors = plt.cm.Set2(np.linspace(0, 1, n_strat))

    for idx, (key, label, fmt) in enumerate(metric_names):
        ax = axes[idx]
        # Use 2026H1 for current evaluation
        values = []
        for s in strategies:
            pr = all_results[s].get("2026H1", all_results[s].get("2024全年", {}))
            values.append(pr.get(key, 0))

        bars = ax.bar(range(n_strat), values, color=colors, alpha=0.8, edgecolor="grey", linewidth=0.5)
        ax.set_title(label, fontsize=15, fontweight="bold")
        ax.set_xticks(range(n_strat))
        ax.set_xticklabels(strategies, rotation=35, ha="right", fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")
        ax.axhline(y=0, color="black", linewidth=0.8)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                    fmt(val), ha="center", va="bottom" if val >= 0 else "top",
                    fontsize=10, fontweight="bold")

    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Strategy A — 2026H1 指标对比 (Official Backtesting Module)", fontsize=17, y=1.01)
    fig.tight_layout()
    chart_path = CHART_DIR / "metrics_comparison_2026H1.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {chart_path}")

    # --- Chart 2: Annual return by strategy across periods ---
    fig, ax = plt.subplots(figsize=(16, 9))
    period_labels = [p[0] for p in PERIODS]
    x = np.arange(len(strategies))
    bar_width = 0.2
    period_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for pi, (plabel, _, _) in enumerate(PERIODS):
        vals = []
        for s in strategies:
            pr = all_results[s].get(plabel, {})
            vals.append(pr.get("annual_return", 0) * 100)
        offset = (pi - 1.5) * bar_width
        bars = ax.bar(x + offset, vals, bar_width, label=plabel, color=period_colors[pi], alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(strategies, rotation=35, ha="right", fontsize=12)
    ax.set_ylabel("年化收益 (%)", fontsize=14)
    ax.set_title("各策略分时段年化收益", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(y=0, color="black", linewidth=0.8)

    fig.tight_layout()
    chart_path = CHART_DIR / "period_returns_comparison.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {chart_path}")

    # --- Chart 3: Sharpe ratio heatmap ---
    fig, ax = plt.subplots(figsize=(14, 8))
    sharpe_data = pd.DataFrame(index=strategies, columns=period_labels, dtype=float)
    for s in strategies:
        for pi, (plabel, _, _) in enumerate(PERIODS):
            pr = all_results[s].get(plabel, {})
            sharpe_data.loc[s, plabel] = pr.get("sharpe_ratio", 0)

    im = ax.imshow(sharpe_data.values, cmap="RdYlGn", aspect="auto", vmin=-1, vmax=3)
    ax.set_xticks(range(len(period_labels)))
    ax.set_yticks(range(len(strategies)))
    ax.set_xticklabels(period_labels, fontsize=12)
    ax.set_yticklabels(strategies, fontsize=11)
    ax.set_title("Strategy A — Sharpe 比率热力图", fontsize=16, fontweight="bold")

    for i in range(len(strategies)):
        for j in range(len(period_labels)):
            val = sharpe_data.iloc[i, j]
            color = "white" if abs(val) > 1.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=10, color=color, fontweight="bold")

    plt.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    chart_path = CHART_DIR / "sharpe_heatmap.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {chart_path}")

    print(f"  Charts time: {time.time()-t0:.0f}s")
    return True


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Strategy A — 官方模块全链路回测+评估")
    parser.add_argument("--skip-backtest", action="store_true", help="跳过回测")
    parser.add_argument("--skip-eval", action="store_true", help="跳过 IC 评估")
    parser.add_argument("--skip-charts", action="store_true", help="跳过图表")
    parser.add_argument("--skip-import", action="store_true", help="跳过回测部分（只做 IC/图表）")
    args = parser.parse_args()

    t_global = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  Strategy A — 全链路官方模块回测 + IC 评估 + 图表")
    print("  Script: scripts/strategy_a/scripts/run_comprehensive_official.py")
    print("=" * 80)

    # Load data
    print(f"\n[Data] Loading factors from cache...", end=" ", flush=True)
    t0 = time.time()
    close, factors, rets = load_factors()
    print(f"done ({time.time()-t0:.1f}s)")
    print(f"  close:  {close.shape}, 日期: {close.index[0].date()} ~ {close.index[-1].date()}")
    for fn, fp in factors.items():
        print(f"  {fn:30s}: {fp.shape}")

    # Part 1: Backtest
    all_results = None
    if not args.skip_backtest:
        if args.skip_import:
            # Load pre-existing results
            path = OUTPUT_DIR / "official_backtest_results.json"
            if path.exists():
                with open(path) as f:
                    all_results = json.load(f)
                print(f"\n[Part 1] Loaded existing results from {path}")
            else:
                print(f"\n[Part 1] No existing results found, re-running")
                args.skip_import = False

        if not args.skip_import:
            all_results = backtest_all_strategies(close, factors)
    else:
        # Load from file if exists
        path = OUTPUT_DIR / "official_backtest_results.json"
        if path.exists():
            with open(path) as f:
                all_results = json.load(f)

    # Part 2: IC Evaluation
    if not args.skip_eval:
        run_ic_evaluation(factors, rets)

    # Part 3: Charts
    if not args.skip_charts and all_results:
        generate_charts(all_results, close, factors)

    # Report
    print(f"\n{'='*80}")
    print(f"  All done! Total time: {time.time()-t_global:.0f}s")
    print(f"  Outputs:")
    print(f"    {OUTPUT_DIR / 'official_backtest_results.json'}")
    print(f"    {OUTPUT_DIR / 'official_ic_evaluation.json'}")
    print(f"    {CHART_DIR}/")
    print(f"{'='*80}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
