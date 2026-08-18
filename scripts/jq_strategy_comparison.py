#!/usr/bin/env python3
"""
JQ Strategy Comparison Runner — Full multi-strategy × multi-period × multi-rebalance comparison.

Loads raw market data from parquet, computes all 78+ JQ factor panels on-the-fly,
then runs compare_all() across all 92 strategies (21 platform + 71 JQ).

Usage::

    # Full comparison (2024-2026, all rebalance frequencies)
    uv run python scripts/jq_strategy_comparison.py

    # Quick test with shorter period
    uv run python scripts/jq_strategy_comparison.py --quick

    # Only JQ strategies
    uv run python scripts/jq_strategy_comparison.py --jq-only

    # Only platform (non-JQ) strategies
    uv run python scripts/jq_strategy_comparison.py --platform-only

    # Custom top-k
    uv run python scripts/jq_strategy_comparison.py --top-k 20

Output:
    data_cache/temp/reports/jq_comparison_<timestamp>/
    ├── report.md         # Human-readable summary
    ├── result.json       # Machine-readable metrics
    └── manifest.json     # Run metadata
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from analysis_v2.ml.platform.components.strategy.jq_strategies import (
    JQ_STRATEGIES,
)
from analysis_v2.ml.platform.components.strategy.strategy_registry import (
    ALL_STRATEGIES,
)

from analysis_v2.ml.platform.components.factors.jq_factors import (
    JQ_FACTOR_REGISTRY,
    compute_jq_factor_panels,
)
from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
    FACTOR_PANEL_DEPS as SB_PANEL_DEPS,
)
from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
    STRATEGY_B_FACTOR_NAMES,
    STRATEGY_B_FACTORS,
)

# ── Platform imports ──────────────────────────────────────────────────────
from analysis_v2.ml.platform.components.strategy.comparison import (
    compare_all,
    print_summary,
    results_to_dataframe,
)

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────

DEFAULT_PERIODS = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]

QUICK_PERIODS = [("2026H1", "2026-01-01", "2026-06-30")]
JQ_QUICK_PERIODS = [("2026Q2", "2026-04-01", "2026-06-30")]

DATA_DIR = Path("data_cache/market_data/daily")
STOCK_DAILY_DIR = DATA_DIR / "stock_daily"
STOCK_VALUATION_DIR = DATA_DIR / "stock_valuation"
MONEY_FLOW_DIR = DATA_DIR / "money_flow"
TEMP_REPORTS_DIR = Path("data_cache/temp/reports")


@dataclass
class RunMeta:
    command: str = ""
    timestamp: str = ""
    start_time: str = ""
    end_time: str = ""
    duration_s: float = 0.0
    n_strategies: int = 0
    n_periods: int = 0
    n_rebalances: int = 0
    top_k: int = 30
    status: str = "success"
    error: str = ""
    command_args: dict[str, Any] = field(default_factory=dict)


# ═════════════════════════════════════════════════════════════════════════
# Data Loading
# ═════════════════════════════════════════════════════════════════════════


def load_raw_market_panels(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    logger.info("Loading market data: %s → %s", start_date, end_date)
    con = duckdb.connect()
    t0 = time.time()

    stock_daily = con.execute(f"""
        SELECT symbol, date, open, high, low, close, volume, amount
        FROM read_parquet('{STOCK_DAILY_DIR}/**/*.parquet', hive_partitioning=true)
        WHERE date >= '{start_date}' AND date <= '{end_date}'
    """).fetchdf()
    if stock_daily.empty:
        raise ValueError(f"No stock_daily data for {start_date} → {end_date}")

    stock_valuation = con.execute(f"""
        SELECT symbol, date, pb_ratio, pe_ratio, market_cap, dv_ttm, circulating_market_cap
        FROM read_parquet('{STOCK_VALUATION_DIR}/**/*.parquet', hive_partitioning=true)
        WHERE date >= '{start_date}' AND date <= '{end_date}'
    """).fetchdf()

    try:
        money_flow = con.execute(f"""
            SELECT symbol, date, large_net_inflow, net_inflow
            FROM read_parquet('{MONEY_FLOW_DIR}/**/*.parquet', hive_partitioning=true)
            WHERE date >= '{start_date}' AND date <= '{end_date}'
        """).fetchdf()
    except Exception:
        logger.warning("No money_flow data, will use amount proxy")
        money_flow = pd.DataFrame(
            columns=["symbol", "date", "large_net_inflow", "net_inflow"]
        )

    logger.info(
        "Data loaded in %.1fs: stock_daily=%d rows, valuation=%d, money_flow=%d",
        time.time() - t0,
        len(stock_daily),
        len(stock_valuation),
        len(money_flow),
    )
    con.close()

    # Pivot to wide panels
    panels: dict[str, pd.DataFrame] = {}

    def _pivot(df: pd.DataFrame, col: str) -> pd.DataFrame:
        return df.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first"
        ).sort_index()

    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in stock_daily.columns:
            panels[col] = _pivot(stock_daily, col)
    for col in [
        "pb_ratio",
        "pe_ratio",
        "market_cap",
        "dv_ttm",
        "circulating_market_cap",
    ]:
        if col in stock_valuation.columns and not stock_valuation[col].isna().all():
            panels[col] = _pivot(stock_valuation, col)
    for col in ["large_net_inflow", "net_inflow"]:
        if col in money_flow.columns and not money_flow[col].isna().all():
            panels[col] = _pivot(money_flow, col)

    logger.info("Loaded %d panels: %s", len(panels), list(panels.keys()))
    return panels


def validate_panels(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    ref = panels.get("close")
    if ref is None:
        ref = next(iter(panels.values()))
    ref_idx = ref.sort_index().index
    ref_cols = ref.sort_index(axis=1).columns

    cleaned: dict[str, pd.DataFrame] = {}
    for name, p in panels.items():
        p_clean = p.sort_index().sort_index(axis=1)
        p_clean = p_clean.reindex(index=ref_idx, columns=ref_cols)
        cleaned[name] = p_clean
    return cleaned


# ═════════════════════════════════════════════════════════════════════════
# Factor Computation
# ═════════════════════════════════════════════════════════════════════════


def compute_all_factors(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    t0 = time.time()

    jq_panels: dict[str, Any] = {
        "close": panels.get("close"),
        "high": panels.get("high"),
        "low": panels.get("low"),
        "volume": panels.get("volume"),
        "amount": panels.get("amount"),
        "pb": panels.get("pb_ratio"),
        "pe_ratio": panels.get("pe_ratio"),
        "dv_ttm": panels.get("dv_ttm"),
        "large_net_inflow": panels.get("large_net_inflow"),
        "net_inflow": panels.get("net_inflow"),
        "circ_mv": panels.get("circulating_market_cap"),
        "market_cap": panels.get("market_cap"),
    }
    jq_panels = {k: v for k, v in jq_panels.items() if v is not None and not v.empty}
    logger.info("JQ panel deps available: %s", list(jq_panels.keys()))

    factor_names = list(JQ_FACTOR_REGISTRY.keys())
    all_factors = compute_jq_factor_panels(jq_panels, factor_names)
    logger.info("Computed %d JQ factors in %.1fs", len(all_factors), time.time() - t0)

    # Strategy B factors
    # Map panel names to strategy_b factor parameter names
    sb_panel_map: dict[str, str] = {
        "pb_ratio": "pb",
        "close_index": "close",
        "circulating_market_cap": "circ_mv",
        "turnover_rate_f": None,  # Not available
        "industry_df": None,  # Not available
    }
    for fname in STRATEGY_B_FACTOR_NAMES:
        fn = STRATEGY_B_FACTORS.get(fname)
        if fn is None:
            continue
        deps = SB_PANEL_DEPS.get(fname, [])
        kwargs: dict[str, Any] = {}
        for dep in deps:
            # Check direct panel name first
            if dep in panels and panels[dep] is not None:
                kwargs[dep] = panels[dep]
                continue
            # Check mapped name
            mapped = sb_panel_map.get(dep, dep)
            if mapped and mapped in panels and panels[mapped] is not None:
                kwargs[dep] = panels[mapped]
                continue
            if mapped is None:
                # Known unavailable dep — skip silently
                continue
            logger.warning("Strategy B factor '%s' missing dep '%s'", fname, dep)
        if not kwargs:
            logger.warning("Strategy B factor '%s' has zero kwargs", fname)
            continue
        try:
            result = fn(**kwargs)
            if isinstance(result, pd.DataFrame) and not result.empty:
                all_factors[fname] = result
        except Exception as e:
            logger.warning("Strategy B factor '%s' failed: %s", fname, e)

    logger.info(
        "Computed %d total factors in %.1fs", len(all_factors), time.time() - t0
    )
    return all_factors


# ═════════════════════════════════════════════════════════════════════════
# Run Comparison
# ═════════════════════════════════════════════════════════════════════════


def run_comparison(
    close: pd.DataFrame,
    factor_panels: dict[str, pd.DataFrame],
    jq_only: bool = False,
    platform_only: bool = False,
    periods: list[tuple[str, str, str]] | None = None,
    rebalances: list[str] | None = None,
    top_k: int = 30,
    cost_bp: float = 0.8,
    max_strategies: int | None = None,
) -> dict[str, Any]:
    strategies: dict[str, Any] = {}
    if not jq_only:
        strategies.update(ALL_STRATEGIES)
    if not platform_only:
        strategies.update(JQ_STRATEGIES)
    if not strategies:
        logger.warning("No strategies selected!")
        return {}

    if max_strategies and len(strategies) > max_strategies:
        keys = sorted(strategies.keys())[:max_strategies]
        strategies = {k: strategies[k] for k in keys}

    logger.info(
        "Running comparison: %d strategies × %d periods × %d rebalances, top_k=%d",
        len(strategies),
        len(periods or DEFAULT_PERIODS),
        len(rebalances or ["10d"]),
        top_k,
    )
    t0 = time.time()
    results = compare_all(
        close=close,
        factor_panels=factor_panels,
        strategies=strategies,
        periods=periods,
        rebalances=rebalances,
        top_k=top_k,
        cost_bp=cost_bp,
        include_ic=True,
    )
    logger.info("Comparison complete in %.1fs", time.time() - t0)
    return results


# ═════════════════════════════════════════════════════════════════════════
# Result Saving
# ═════════════════════════════════════════════════════════════════════════


def save_results(results: dict[str, Any], meta: RunMeta, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    flat = results_to_dataframe(results)
    result_data = {
        "meta": asdict(meta),
        "strategies": sorted(results.keys()),
        "summary": flat.to_dict(orient="records"),
    }
    with open(output_dir / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)

    report_lines: list[str] = [
        "# JQ Strategy Comparison Report\n",
        f"- **Date**: {meta.timestamp}",
        f"- **Duration**: {meta.duration_s:.1f}s",
        f"- **Strategies**: {meta.n_strategies}",
        f"- **Periods**: {meta.n_periods}",
        f"- **Rebalances**: {meta.n_rebalances}",
        f"- **Top-K**: {meta.top_k}",
        "",
    ]

    # IC summary
    if results.get("_ic_meta"):
        report_lines.append("\n## Factor IC Summary\n")
        report_lines.append("| Factor | IC Mean | IC IR | Pos% | Days |")
        report_lines.append("|--------|---------|-------|------|------|")
        for fname in sorted(results["_ic_meta"]):
            d = results["_ic_meta"][fname]
            report_lines.append(
                f"| {fname} | {d.get('ic_mean', 0):.4f} | {d.get('ic_ir', 0):.2f} | "
                f"{d.get('ic_positive_pct', 0):.1%} | {d.get('n_days', 0)} |"
            )

    # Top performers
    report_lines.append("\n## Top-Performing Strategies\n")
    period_labels = list({p[0] for p in DEFAULT_PERIODS})
    for plabel in period_labels:
        report_lines.append(f"### Period: {plabel}\n")
        report_lines.append(
            "| Rank | Strategy | Ret (10d) | Sharpe (10d) | Ret (20d) | Sharpe (20d) |"
        )
        report_lines.append(
            "|------|----------|-----------|--------------|-----------|--------------|"
        )
        top: list[tuple[str, float, float, float, float]] = []
        for sname, sdata in results.items():
            if sname == "_ic_meta":
                continue
            pd_data = sdata.get(plabel, {})
            r10 = pd_data.get("10d", {}).get("total_return", 0)
            s10 = pd_data.get("10d", {}).get("sharpe_ratio", 0)
            r20 = pd_data.get("20d", {}).get("total_return", 0)
            s20 = pd_data.get("20d", {}).get("sharpe_ratio", 0)
            top.append((sname, r10, s10, r20, s20))
        top.sort(key=lambda x: x[1], reverse=True)
        for i, (sn, r10, s10, r20, s20) in enumerate(top[:20]):
            report_lines.append(
                f"| {i + 1} | {sn} | {r10:+.1%} | {s10:+.2f} | {r20:+.1%} | {s20:+.2f} |"
            )
        report_lines.append("")

    with open(output_dir / "report.md", "w") as f:
        f.write("\n".join(report_lines))

    manifest = {
        "command": meta.command,
        "exit_code": 0,
        "start_time": meta.start_time,
        "end_time": meta.end_time,
        "duration_s": meta.duration_s,
        "n_strategies": meta.n_strategies,
        "top_k": meta.top_k,
        "output_files": {
            "result.json": str(output_dir / "result.json"),
            "report.md": str(output_dir / "report.md"),
        },
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Results saved to %s", output_dir)


def compute_cross_metrics(
    results: dict[str, Any],
) -> dict[str, dict[str, float]]:
    cross: dict[str, dict[str, float]] = {}
    for sname, sdata in results.items():
        if sname == "_ic_meta":
            continue
        returns: list[float] = []
        sharpes: list[float] = []
        calmars: list[float] = []
        for _plabel, pdata in sdata.items():
            for _rlabel, rdata in pdata.items():
                returns.append(rdata.get("total_return", 0.0))
                sharpes.append(rdata.get("sharpe_ratio", 0.0))
                calmars.append(rdata.get("calmar_ratio", 0.0))
        cross[sname] = {
            "mean_return": float(np.mean(returns)) if returns else 0.0,
            "mean_sharpe": float(np.mean(sharpes)) if sharpes else 0.0,
            "mean_calmar": float(np.mean(calmars)) if calmars else 0.0,
            "max_return": float(np.max(returns)) if returns else 0.0,
            "min_return": float(np.min(returns)) if returns else 0.0,
            "win_pct": float(np.mean([r > 0 for r in returns])) if returns else 0.0,
        }
    return cross


# ═════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════


import warnings

warnings.filterwarnings(
    "ignore", category=RuntimeWarning, message=".*constant.*correlation.*"
)
warnings.filterwarnings(
    "ignore", category=RuntimeWarning, message="An input array is constant"
)


def main():
    parser = argparse.ArgumentParser(
        description="JQ Strategy Comparison — multi-strategy × multi-period × multi-rebalance"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Quick run (shorter period)"
    )
    parser.add_argument("--jq-only", action="store_true", help="Only JQ strategies")
    parser.add_argument(
        "--platform-only", action="store_true", help="Only platform strategies"
    )
    parser.add_argument(
        "--top-k", type=int, default=30, help="Top-K stocks per rebalance"
    )
    parser.add_argument(
        "--cost-bp", type=float, default=0.8, help="Transaction cost (bp)"
    )
    parser.add_argument(
        "--rebalances",
        type=str,
        default="10d,20d",
        help="Comma-separated rebalance frequencies",
    )
    parser.add_argument(
        "--max-strategies", type=int, default=None, help="Max strategies (for testing)"
    )
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silence noisy loggers
    logging.getLogger("analysis_v2").setLevel(logging.WARNING)

    t_start = time.time()
    meta = RunMeta(
        command=" ".join(sys.argv),
        timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"),
        start_time=datetime.now().isoformat(),
        top_k=args.top_k,
    )

    periods = QUICK_PERIODS if args.quick else DEFAULT_PERIODS
    if args.quick and args.jq_only:
        periods = JQ_QUICK_PERIODS
    meta.n_periods = len(periods)

    all_start = min(p[1] for p in periods)
    all_end = max(p[2] for p in periods)
    data_start = (pd.Timestamp(all_start) - pd.DateOffset(months=4)).strftime(
        "%Y-%m-%d"
    )

    rebalances = args.rebalances.split(",")
    meta.n_rebalances = len(rebalances)

    logger.info("=" * 60)
    logger.info("JQ Strategy Comparison Runner")
    logger.info("=" * 60)
    logger.info("Periods: %s", periods)
    logger.info("Rebalances: %s", rebalances)
    logger.info("Top-K: %d", args.top_k)
    logger.info("Data range: %s → %s (4mo buffer)", data_start, all_end)

    # Step 1: Load data
    logger.info("\n── Step 1: Loading raw market data ──")
    try:
        raw_panels = load_raw_market_panels(data_start, all_end)
    except (ValueError, FileNotFoundError) as e:
        logger.error("Failed to load data: %s", e)
        return 1

    raw_panels = validate_panels(raw_panels)
    close = raw_panels.get("close")
    if close is None or close.empty:
        logger.error("No close price panel available")
        return 1
    logger.info("Close panel shape: %s", close.shape)

    # Step 2: Compute factors
    logger.info("\n── Step 2: Computing factor panels ──")
    factor_panels = compute_all_factors(raw_panels)
    if not factor_panels:
        logger.error("No factors computed")
        return 1
    jq_found = sum(1 for n in JQ_FACTOR_REGISTRY if n in factor_panels)
    logger.info("JQ factors available: %d/%d", jq_found, len(JQ_FACTOR_REGISTRY))

    # Step 3: Run comparison
    logger.info("\n── Step 3: Running comparison ──")
    results = run_comparison(
        close=close,
        factor_panels=factor_panels,
        jq_only=args.jq_only,
        platform_only=args.platform_only,
        periods=periods,
        rebalances=rebalances,
        top_k=args.top_k,
        cost_bp=args.cost_bp,
        max_strategies=args.max_strategies,
    )
    if not results:
        logger.error("Comparison returned no results")
        return 1
    meta.n_strategies = len(results) - (1 if "_ic_meta" in results else 0)

    # Step 4: Summary
    print_summary(results)

    cross = compute_cross_metrics(results)
    top = sorted(cross.items(), key=lambda x: x[1]["mean_sharpe"], reverse=True)
    print(f"\n{'─' * 60}")
    print("  Top 10 by Mean Sharpe (all periods x rebalances)")
    print(f"{'─' * 60}")
    print(f"  {'Strategy':30s} {'Ret':>9s} {'Sharpe':>9s} {'Calmar':>9s} {'Win%':>8s}")
    print(f"  {'─' * 65}")
    for name, m in top[:10]:
        print(
            f"  {name:30s} {m['mean_return']:>+8.1%} {m['mean_sharpe']:>+8.2f} {m['mean_calmar']:>+8.2f} {m['win_pct']:>7.1%}"
        )
    print()

    # Step 5: Save
    meta.command_args = {
        "rebalances": rebalances,
        "top_k": args.top_k,
        "cost_bp": args.cost_bp,
        "max_strategies": args.max_strategies,
        "periods": [(p[0], p[1], p[2]) for p in periods],
    }
    output_dir = (
        Path(args.output)
        if args.output
        else (TEMP_REPORTS_DIR / f"jq_comparison_{meta.timestamp}")
    )
    meta.end_time = datetime.now().isoformat()
    meta.duration_s = time.time() - t_start
    save_results(results, meta, output_dir)

    logger.info("\nDone! Duration: %.1fs — Results: %s", meta.duration_s, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
