#!/usr/bin/env python3
"""Comprehensive comparison of ALL platform strategies (98 total).

This script computes all 86+ JQ factors + 8 strategy B factors, then runs
backtests for every registered strategy across multiple periods and rebalance
frequencies. Outputs a full comparison table as Markdown report + JSON + Parquet.

Usage:
    # Synthetic data (fast, ~30 seconds):
    uv run python3 scripts/compare_all_strategies.py

    # Real market data (requires data_cache/market_data/):
    uv run python3 scripts/compare_all_strategies.py --real-data
    uv run python3 scripts/compare_all_strategies.py --real-data --start 2024-01-01 --end 2024-12-31

    # Custom rebalances / top-k:
    uv run python3 scripts/compare_all_strategies.py --top-k 25 --rebalances 10d 20d
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.ml.platform.components.strategy.strategy_registry import (
    ALL_STRATEGIES,
    BT_PERIODS,
)

from analysis_v2.ml.platform.components.factors.baseline_factors import (
    compute_baseline_factor_panels,
)
from analysis_v2.ml.platform.components.factors.jq_factors import (
    JQ_FACTOR_CATEGORIES,
    compute_jq_factor_panels,
)
from analysis_v2.ml.platform.components.strategy.comparison import (
    compare_all,
    results_to_dataframe,
)
from analysis_v2.ml.platform.data.data_adapter import (
    compute_all_factors_b,
    load_raw_market_data,
)

logger = logging.getLogger("compare_all_strategies")


# ═════════════════════════════════════════════════════════════════════════
# Synthetic Data Generator
# ═════════════════════════════════════════════════════════════════════════


def make_synthetic_panels(
    n_dates: int = 120,
    n_stocks: int = 200,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Build synthetic market panels for factor computation.

    Matches tests/test_strategy_migration/test_integration.py fixture.
    """
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]

    log_ret = rng.randn(n_dates, n_stocks) * 0.015
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(log_ret, axis=0)),
        index=dates,
        columns=symbols,
    )
    high = close * (1.0 + rng.uniform(0.005, 0.03, (n_dates, n_stocks)))
    low = close * (1.0 - rng.uniform(0.005, 0.03, (n_dates, n_stocks)))
    volume = pd.DataFrame(
        rng.lognormal(14, 1.0, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    ).astype(float)
    amount = volume * close / 10.0
    pb = pd.DataFrame(
        rng.uniform(0.5, 5.0, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )
    circ_mv = pd.DataFrame(
        rng.uniform(1e8, 1e11, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )
    turnover_rate_f = pd.DataFrame(
        rng.uniform(0.0, 0.3, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )
    large_net_inflow = pd.DataFrame(
        rng.randn(n_dates, n_stocks) * 1e7,
        index=dates,
        columns=symbols,
    )
    close_index = pd.Series(
        5000.0 * np.exp(np.cumsum(rng.randn(n_dates) * 0.005)),
        index=dates,
        name="index",
    )
    n_industries = 10
    industry_df = pd.DataFrame(
        {
            "symbol": [s.lower() for s in symbols],
            "industry_code": [
                f"ind_{i}" for i in rng.randint(0, n_industries, size=n_stocks)
            ],
        }
    )
    pe = pd.DataFrame(
        rng.uniform(5.0, 50.0, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )

    return {
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
        "amount": amount,
        "pb": pb,
        "circ_mv": circ_mv,
        "turnover_rate_f": turnover_rate_f,
        "large_net_inflow": large_net_inflow,
        "close_index": close_index,
        "industry_df": industry_df,
        "pe": pe,
        "pe_ratio": pe * 0.95,
        "dv_ttm": pd.DataFrame(
            rng.uniform(0.0, 0.05, (n_dates, n_stocks)),
            index=dates,
            columns=symbols,
        ),
        "market_cap": pd.DataFrame(
            rng.uniform(1e10, 1e12, (n_dates, n_stocks)),
            index=dates,
            columns=symbols,
        ),
    }


# ═════════════════════════════════════════════════════════════════════════
# JQ Platform Reference Data
# ═════════════════════════════════════════════════════════════════════════

JQ_REFERENCE_RESULTS: dict[str, dict] = {
    "north_smart_money_hs300": {
        "total_return": 0.2460,
        "period": "2.5月",
        "rating": "★★★★★",
    },
    "quantgpt_v3_real_csi1000": {
        "total_return": 0.2438,
        "period": "1年",
        "rating": "★★★★★",
    },
    "quantgpt_v3_real_hs300": {
        "total_return": 0.1085,
        "period": "1年",
        "rating": "★★★★",
    },
    "money_flow_dominant_csi1000": {
        "total_return": 0.1707,
        "period": "2.5月",
        "rating": "★★★★",
    },
    "final_alpha_v7_csi1000": {
        "total_return": 0.2127,
        "period": "2.5月",
        "rating": "★★★★",
    },
    "high_sharpe_csi500": {
        "total_return": 0.1531,
        "period": "2.5月",
        "rating": "⚠️ 候选",
    },
    "high_return_csi1000": {
        "total_return": 0.0777,
        "period": "2.5月",
        "rating": "⚠️ 候选",
    },
    "month_end_effect": {"total_return": 0.1840, "period": "2.5月", "rating": "⚠️ 候选"},
}


# ═════════════════════════════════════════════════════════════════════════
# Main Comparison Runner
# ═════════════════════════════════════════════════════════════════════════


def run_comparison(
    panels: dict[str, pd.DataFrame],
    periods: list[tuple[str, str, str]] | None = None,
    rebalances: list[str] | None = None,
    top_k: int = 30,
    cost_bp: float = 0.8,
    include_ic: bool = False,
) -> dict:
    """Run full strategy comparison: compute factors + backtest."""
    total_t0 = time.time()

    # Step 1: Compute JQ factors
    logger.info(
        "\n  Step 1: Computing %d JQ factors...",
        len(compute_jq_factor_panels.__code__.co_consts),
    )
    t0 = time.time()
    jq_factors = compute_jq_factor_panels(panels)
    logger.info(
        "  → JQ factors: %d panels computed in %.1fs", len(jq_factors), time.time() - t0
    )

    # Step 2: Compute strategy B factors
    logger.info("\n  Step 2: Computing strategy B factors...")
    t0 = time.time()
    sb_factors = compute_all_factors_b(panels)
    logger.info(
        "  → Strategy B factors: %d panels computed in %.1fs",
        len(sb_factors),
        time.time() - t0,
    )

    # Step 3: Compute baseline factors (strategy_a + production stubs)
    logger.info("\n  Step 3: Computing baseline + production factors...")
    t0 = time.time()
    bl_factors = compute_baseline_factor_panels(panels)
    logger.info(
        "  → Baseline factors: %d panels computed in %.1fs",
        len(bl_factors),
        time.time() - t0,
    )

    # Step 4: Merge all factor panels
    factor_panels = dict(jq_factors)
    factor_panels.update(sb_factors)
    factor_panels.update(bl_factors)
    stubs = sum(1 for k in bl_factors if k.startswith("prod_"))
    logger.info(
        "\n  Step 4: Total factor panels: %d (%d real + %d prod stubs)",
        len(factor_panels),
        len(factor_panels) - stubs,
        stubs,
    )
    # Step 5: Run compare_all
    logger.info(
        "\n  Step 5: Running compare_all for %d strategies...", len(ALL_STRATEGIES)
    )
    t0 = time.time()
    results = compare_all(
        close=panels["close"],
        factor_panels=factor_panels,
        strategies=ALL_STRATEGIES,
        periods=periods or BT_PERIODS,
        rebalances=rebalances or ["5d", "10d", "20d"],
        top_k=top_k,
        cost_bp=cost_bp,
        include_ic=include_ic,
    )
    logger.info("  → compare_all: %.1fs", time.time() - t0)

    n_strats = sum(1 for k in results if k != "_ic_meta")
    logger.info(
        "\n  ✅ Total: %d strategies compared in %.1fs",
        n_strats,
        time.time() - total_t0,
    )

    return results


# ═════════════════════════════════════════════════════════════════════════
# Output Formatting
# ═════════════════════════════════════════════════════════════════════════


def build_comparison_report(
    results: dict,
    jq_ref: dict | None = None,
) -> str:
    """Build comprehensive Markdown comparison report."""
    df = results_to_dataframe(results)
    # Filter out empty periods (n_days < 5 => no actual data)
    before = len(df)
    if "n_days" in df.columns:
        df = df[df["n_days"].fillna(0) >= 5]
    lines: list[str] = []

    lines.append("# 全部策略对比结果\n")
    lines.append(f"**生成时间**: {datetime.now().isoformat()}")
    lines.append(f"**总策略数**: {df['strategy'].nunique() if not df.empty else 0}")
    lines.append(
        f"**总行数(策略×周期×调仓)**: {len(df)} (过滤掉 {before - len(df)} 个空周期)\n"
    )

    if df.empty:
        lines.append("> ⚠️ 无结果。可能原因：无可用因子数据、所有策略的因子依赖缺失。")
        return "\n".join(lines)

    # ── JQ Platform Reference Table ──────────────────────────────────
    if jq_ref:
        lines.append("## JQ平台参考表现\n")
        lines.append("| 策略 | JQ收益 | 周期 | 评级 |")
        lines.append("|---|---:|---:|---:|")
        for sname, meta in sorted(jq_ref.items(), key=lambda x: -x[1]["total_return"]):
            lines.append(
                f"| {sname} | {meta['total_return']:+.2%} | {meta['period']} | {meta['rating']} |"
            )
        lines.append("")

    # ── By Period × Rebalance ────────────────────────────────────────
    lines.append("## 分周期×调仓频率对比\n")
    for (period, reb), grp in sorted(
        df.groupby(["period", "rebalance"], sort=False),
        key=lambda x: x[0],
    ):
        n_strats = len(grp)
        lines.append(f"### {period} / 每{reb}调仓 ({n_strats}策略)\n")

        # Top 10
        top10 = grp.sort_values("total_return", ascending=False).head(10)
        cols = [
            "strategy",
            "total_return",
            "annual_return",
            "sharpe_ratio",
            "max_drawdown",
            "calmar_ratio",
            "win_rate",
            "avg_turnover",
        ]
        present = [c for c in cols if c in top10.columns]
        top10_pretty = top10[present].copy()
        top10_pretty["total_return"] = top10_pretty["total_return"].map(
            "{:+.2%}".format
        )
        if "annual_return" in present:
            top10_pretty["annual_return"] = top10_pretty["annual_return"].map(
                "{:+.2%}".format
            )
        if "max_drawdown" in present:
            top10_pretty["max_drawdown"] = top10_pretty["max_drawdown"].map(
                "{:.2%}".format
            )
        lines.append("**Top 10**:\n")
        lines.append(top10_pretty.to_markdown(index=False))
        lines.append("")

        # Bottom 5
        bottom5 = grp.sort_values("total_return").head(5)
        bottom5_pretty = bottom5[present].copy()
        bottom5_pretty["total_return"] = bottom5_pretty["total_return"].map(
            "{:+.2%}".format
        )
        if "annual_return" in present:
            bottom5_pretty["annual_return"] = bottom5_pretty["annual_return"].map(
                "{:+.2%}".format
            )
        if "max_drawdown" in present:
            bottom5_pretty["max_drawdown"] = bottom5_pretty["max_drawdown"].map(
                "{:.2%}".format
            )
        lines.append("**Bottom 5**:\n")
        lines.append(bottom5_pretty.to_markdown(index=False))
        lines.append("")

        # All strategy ranks
        all_sorted = grp.sort_values("total_return", ascending=False)
        all_sorted_pretty = all_sorted[present].copy()
        all_sorted_pretty["total_return"] = all_sorted_pretty["total_return"].map(
            "{:+.2%}".format
        )
        if "annual_return" in present:
            all_sorted_pretty["annual_return"] = all_sorted_pretty["annual_return"].map(
                "{:+.2%}".format
            )
        if "max_drawdown" in present:
            all_sorted_pretty["max_drawdown"] = all_sorted_pretty["max_drawdown"].map(
                "{:.2%}".format
            )
        lines.append(f"**完整排名 ({n_strats} 策略)**:\n")
        lines.append(all_sorted_pretty.to_markdown(index=False))
        lines.append("")

    # ── Aggregate Summary ────────────────────────────────────────────
    lines.append("## 聚合汇总\n")
    pivot = (
        df.pivot_table(
            index="strategy",
            values=["total_return", "sharpe_ratio"],
            aggfunc="mean",
        )
        .round(4)
        .sort_values("total_return", ascending=False)
    )
    lines.append(pivot.to_markdown())
    lines.append("")

    # Strategy groups
    lines.append("## 策略分组统计\n")
    if "period" in df.columns:
        for period in df["period"].unique():
            period_df = df[df["period"] == period]
            lines.append(f"### {period}\n")
            for reb in period_df["rebalance"].unique():
                reb_df = period_df[period_df["rebalance"] == reb]
                stats = {
                    "strategy_count": len(reb_df),
                    "best_return": reb_df["total_return"].max(),
                    "worst_return": reb_df["total_return"].min(),
                    "median_return": reb_df["total_return"].median(),
                    "mean_sharpe": reb_df["sharpe_ratio"].mean(),
                    "median_sharpe": reb_df["sharpe_ratio"].median(),
                }
                lines.append(
                    f"- **{reb}**: {stats['strategy_count']}策略, "
                    f"收益范围 {stats['worst_return']:+.2%} ~ {stats['best_return']:+.2%}, "
                    f"中位收益 {stats['median_return']:+.2%}, "
                    f"平均夏普 {stats['mean_sharpe']:.3f}"
                )
            lines.append("")

    # IC summary if available
    if results.get("_ic_meta"):
        lines.append("## 因子IC分析\n")
        ic_rows = []
        for fname, metrics in sorted(results["_ic_meta"].items()):
            cat = JQ_FACTOR_CATEGORIES.get(fname, "UNKNOWN")
            ic_rows.append(
                {
                    "factor": fname,
                    "category": cat,
                    "ic_mean": metrics.get("ic_mean", 0),
                    "ic_ir": metrics.get("ic_ir", 0),
                    "positive_pct": metrics.get("ic_positive_pct", 0),
                }
            )
        if ic_rows:
            ic_df = pd.DataFrame(ic_rows).sort_values("ic_mean", ascending=False)
            ic_df["ic_mean"] = ic_df["ic_mean"].map("{:+.4f}".format)
            ic_df["ic_ir"] = ic_df["ic_ir"].map("{:.4f}".format)
            ic_df["positive_pct"] = ic_df["positive_pct"].map("{:.1%}".format)
            lines.append(ic_df.to_markdown(index=False))
            lines.append("")

    # ── CSV/JSON summary ─────────────────────────────────────────────
    lines.append("## 原始数据\n")
    lines.append(
        "见同目录下 `results.json` (结构化数据) 和 `results.parquet` (DataFrame)。\n"
    )

    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Compare ALL platform strategies (98 total) and produce comprehensive table",
    )
    parser.add_argument(
        "--real-data",
        action="store_true",
        help="Load real market data from data_cache/market_data/",
    )
    parser.add_argument(
        "--start",
        default="2024-01-01",
        help="Start date (YYYY-MM-DD, default: 2024-01-01)",
    )
    parser.add_argument(
        "--end",
        default="2024-12-31",
        help="End date (YYYY-MM-DD, default: 2024-12-31)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=30,
        help="Top K stocks per rebalance (default: 30)",
    )
    parser.add_argument(
        "--cost-bp",
        type=float,
        default=0.8,
        help="Transaction cost in basis points (default: 0.8)",
    )
    parser.add_argument(
        "--group",
        choices=[
            "baseline",
            "new_factor",
            "single",
            "combined",
            "production",
            "legacy",
            "migrated_jq",
            "fusion",
            "all",
        ],
        default="all",
        help="策略组过滤 (默认 all)",
    )
    parser.add_argument(
        "--rebalances",
        nargs="+",
        default=["5d", "10d", "20d"],
        help="Rebalance frequencies (default: 5d 10d 20d)",
    )
    parser.add_argument(
        "--include-ic",
        action="store_true",
        help="Include factor IC analysis (adds ~50% compute time)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom output directory (default: auto-managed temp dir)",
    )
    parser.add_argument(
        "--dates",
        type=int,
        default=120,
        help="Number of synthetic dates (default: 120, only for synthetic data)",
    )
    parser.add_argument(
        "--stocks",
        type=int,
        default=200,
        help="Number of synthetic stocks (default: 200, only for synthetic data)",
    )
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # ── Output directory ─────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        data_source = "real" if args.real_data else "synth"
        output_dir = (
            Path("data_cache/temp/research")
            / f"strategy_comparison_{data_source}_{timestamp}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", output_dir)

    # ── Load / generate data ─────────────────────────────────────────
    if args.real_data:
        logger.info("Loading real market data %s → %s...", args.start, args.end)
        t0 = time.time()
        panels = load_raw_market_data(args.start, args.end, csi1000_only=False)
        logger.info("Data loaded: %d panels in %.1fs", len(panels), time.time() - t0)
    else:
        logger.info(
            "Generating synthetic data: %d dates × %d stocks...",
            args.dates,
            args.stocks,
        )
        t0 = time.time()
        panels = make_synthetic_panels(n_dates=args.dates, n_stocks=args.stocks)
        logger.info("Panels created: %d panels in %.1fs", len(panels), time.time() - t0)

    # ── Run comparison ───────────────────────────────────────────────
    total_t0 = time.time()
    results = run_comparison(
        panels,
        periods=BT_PERIODS,
        rebalances=args.rebalances,
        top_k=args.top_k,
        cost_bp=args.cost_bp,
        include_ic=args.include_ic,
    )
    total_time = time.time() - total_t0
    n_strats = sum(1 for k in results if k != "_ic_meta")

    # ── Save results ─────────────────────────────────────────────────
    df = results_to_dataframe(results)
    if "n_days" in df.columns:
        df = df[df["n_days"].fillna(0) >= 5]

    # Parquet + CSV
    df.to_parquet(output_dir / "results.parquet", index=False)
    df.to_csv(output_dir / "results.csv", index=False)

    # JSON (full structured results)
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, default=str, indent=2, ensure_ascii=False)

    # report.md (human-readable)
    report = build_comparison_report(results, jq_ref=JQ_REFERENCE_RESULTS)
    with open(output_dir / "report.md", "w") as f:
        f.write(report)

    # manifest.json (run metadata)
    manifest = {
        "command": "uv run python3 scripts/compare_all_strategies.py",
        "args": vars(args),
        "exit_code": 0,
        "timestamp": datetime.now().isoformat(),
        "group": args.group,
        "total_strategies": n_strats,
        "total_time_seconds": round(total_time, 1),
        "output_files": ["results.json", "results.parquet", "results.csv", "report.md"],
        "git_sha": __import__("subprocess")
        .check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=__import__("pathlib").Path(__file__).parent.parent,
            text=True,
        )
        .strip(),
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Latest index
    latest_dir = Path("data_cache/temp/strategy/compare_all_latest")
    latest_dir.mkdir(parents=True, exist_ok=True)
    (latest_dir / "path.txt").write_text(str(output_dir.resolve()))
    (latest_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    # latest index md
    idx = "# Compare-All Latest\n\n"
    idx += f"- run_id: `{output_dir.name}`\n"
    idx += f"- timestamp: {manifest.get('timestamp', '?')}\n"
    idx += f"- group: {args.group}\n"
    idx += f"- strategies: {n_strats}\n"
    idx += f"- elapsed_sec: {total_time:.1f}\n\n"
    idx += f"Full artifacts: `{output_dir}/`\n"
    (latest_dir / "index.md").write_text(idx)

    # ── Summary ──────────────────────────────────────────────────────
    sep = "=" * 72
    print(f"\n{sep}")
    print("  策略对比完成")
    print(
        f"  • {n_strats} 个策略 × {len(args.rebalances)} 种调仓频率 × {len(BT_PERIODS)} 个周期"
    )
    print(f"  • 总用时: {total_time:.1f}s")
    if not df.empty:
        best = df.loc[df["total_return"].idxmax()]
        print(
            f"  • 最佳策略: {best['strategy']} ({best['period']}/{best['rebalance']}) = {best['total_return']:+.2%}"
        )
        worst = df.loc[df["total_return"].idxmin()]
        print(
            f"  • 最差策略: {worst['strategy']} ({worst['period']}/{worst['rebalance']}) = {worst['total_return']:+.2%}"
        )
    print(f"  • 输出目录: {output_dir.resolve()}")
    print(f"{sep}\n")

    if args.real_data:
        print("💡 TIP: 对比 jqtest 平台结果见 report.md 的 'JQ平台参考表现' 章节")
    elif args.include_ic:
        print("💡 TIP: 用 --real-data 加载真实市场数据获取有意义的对比")

    return 0


if __name__ == "__main__":
    sys.exit(main())
