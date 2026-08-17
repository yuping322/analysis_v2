"""JQ Strategy Comparison — comprehensive multi-strategy × multi-period backtest.

Computes all JQ factors from real market data, then runs compare_all()
across all JQ strategies + platform strategies.

Usage::

    uv run python3 scripts/compute_jq_comparison.py

Output::

    data_cache/temp/reports/jq_comparison_<run_id>/report.md
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# Ensure we can import from analysis_v2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis_v2.ml.platform.components.strategy.jq_strategies import JQ_STRATEGIES
from analysis_v2.ml.platform.components.strategy.strategy_registry import (
    ALL_STRATEGIES,
    BASELINE_STRATEGIES,
    NEW_FACTOR_STRATEGIES,
    SINGLE_FACTOR_STRATEGIES,
    StrategyMeta,
)

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_REPORTS_DIR
from analysis_v2.ml.platform.components.factors.jq_factors import (
    JQ_FACTOR_CATEGORIES,
    JQ_FACTOR_REGISTRY,
    compute_jq_factor_panels,
)
from analysis_v2.ml.platform.components.strategy.comparison import (
    compare_all,
    results_to_dataframe,
)
from analysis_v2.ml.platform.components.strategy.comparison import (
    print_summary as comparison_print_summary,
)

logger = logging.getLogger(__name__)


# ── Config ───────────────────────────────────────────────────────────────────

# Date range for the comparison
START_DATE = "2024-01-01"
END_DATE = "2024-12-31"  # Keep it to 1 year for speed

PERIODS = [
    ("2024H1", "2024-01-01", "2024-06-30"),
    ("2024H2", "2024-07-01", "2024-12-31"),
    ("2024全年", "2024-01-01", "2024-12-31"),
]

REBALANCES = ["10d", "20d"]
TOP_K = 30
COST_BP = 0.8  # 8 bp

# Strategy groups to compare
STRATEGY_GROUPS = {
    "jq": ("JQ Strategies (71)", JQ_STRATEGIES),
    "baseline": ("Baseline (8)", BASELINE_STRATEGIES),
    "new_factor": ("New Factor (6)", NEW_FACTOR_STRATEGIES),
    "single": ("Single Factor Decomp (5)", SINGLE_FACTOR_STRATEGIES),
}


def load_panels(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load raw market data panels for JQ factor computation.

    Returns a dict compatible with compute_jq_factor_panels():
        {column_name: DataFrame(date × symbol)}
    """
    cache = FactorCache()

    # 1. OHLCV data via load_market_panel
    logger.info("Loading market panel %s → %s ...", start, end)
    ohlcv = cache.load_market_panel(start, end)
    panels = dict(ohlcv)  # close, open, high, low, volume, amount, turnover_rate
    logger.info("  Loaded %d panels: %s", len(panels), list(panels.keys()))
    for k, v in panels.items():
        logger.info(
            "    %s: shape=%s, date range=[%s, %s]",
            k,
            v.shape,
            v.index.min(),
            v.index.max(),
        )

    # 2. Valuation data via load_meta_panel (stock_valuation)
    # Returns dict of date_str → DataFrame with symbol, pb_ratio, pe_ratio, market_cap, ...
    logger.info("Loading stock_valuation %s → %s ...", start, end)
    val_dict = cache.load_meta_panel("stock_valuation", start, end)
    logger.info("  Loaded %d valuation dates", len(val_dict))

    # Convert valuation dict into column→DataFrame format
    # First, collect all symbols
    all_symbols = set()
    for df in val_dict.values():
        all_symbols.update(df["symbol"].unique())
    all_symbols = sorted(all_symbols)

    # Build date→symbol DataFrames for each column we need
    dates = sorted(val_dict.keys())
    val_cols = {
        "pb": "pb_ratio",
        "pe_ratio": "pe_ratio",
        "dv_ttm": "dv_ratio",  # approximation — actual dv_ttm not available
        "circ_mv": "circulating_market_cap",
        "market_cap": "market_cap",
    }

    for panel_name, source_col in val_cols.items():
        data = {}
        for d in dates:
            df = val_dict[d]
            values = df.set_index("symbol")[source_col]
            # Only keep values for symbols in our universe
            data[d] = values
        val_panel = pd.DataFrame(data).T
        val_panel.index = pd.DatetimeIndex(val_panel.index)
        val_panel = val_panel.sort_index()
        val_panel.columns = [c for c in all_symbols if c in val_panel.columns]
        panels[panel_name] = val_panel
        logger.info(
            "    %s: shape=%s, date range=[%s, %s]",
            panel_name,
            val_panel.shape,
            val_panel.index.min(),
            val_panel.index.max(),
        )

    return panels


def compute_results(
    panels: dict[str, pd.DataFrame],
    group_name: str,
    strategies: dict[str, StrategyMeta],
) -> dict:
    """Compute factor panels and run comparison for a strategy group."""
    # Compute JQ factor panels
    logger.info("Computing JQ factors for %s ...", group_name)
    jq_panels = compute_jq_factor_panels(panels)
    logger.info("  Computed %d/%d JQ factors", len(jq_panels), len(JQ_FACTOR_REGISTRY))

    # Also add raw panels so strategies can reference them
    # (some production strategies might use raw data as factors)
    all_panels = dict(jq_panels)

    # Run comparison
    logger.info("Running comparison for %s ...", group_name)
    results = compare_all(
        close=panels["close"],
        factor_panels=all_panels,
        strategies=strategies,
        periods=PERIODS,
        rebalances=REBALANCES,
        top_k=TOP_K,
        cost_bp=COST_BP,
        include_ic=True,
    )
    logger.info("  Got results for %d strategies", len(results))
    return results


def generate_markdown_report(
    all_results: dict[str, dict],
    close_panel: pd.DataFrame,
    output_dir: Path,
) -> str:
    """Generate comprehensive Markdown report."""
    lines = []
    lines.append("# JQ Strategy Comparison Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    lines.append(f"- Periods: {', '.join(p[0] for p in PERIODS)}")
    lines.append(f"- Rebalances: {', '.join(REBALANCES)}")
    lines.append(f"- Top-K: {TOP_K}")
    lines.append(f"- Cost: {COST_BP} bp")
    lines.append(
        f"- Close panel: {close_panel.shape[1]} symbols × {close_panel.shape[0]} days"
    )
    lines.append(f"- Date range: {close_panel.index.min()} → {close_panel.index.max()}")
    lines.append("")

    # Per-group comparison tables
    for group_key, (group_label, _) in STRATEGY_GROUPS.items():
        results = all_results.get(group_key, {})
        if not results:
            continue

        lines.append(f"## {group_label}")
        lines.append("")

        df = results_to_dataframe(results)

        for rebalance in REBALANCES:
            sub = df[df["rebalance"] == rebalance].copy()
            if sub.empty:
                continue

            lines.append(f"### Rebalance: {rebalance}")
            lines.append("")
            lines.append(
                "| Strategy | Period | Total Return | Ann. Return | Sharpe | Max DD | Calmar | Win Rate |"
            )
            lines.append(
                "|----------|--------|-------------|-------------|-------|--------|--------|----------|"
            )
            for _, row in sub.sort_values(["strategy", "period"]).iterrows():
                tr = (
                    f"{row['total_return']:+.1%}"
                    if not pd.isna(row.get("total_return"))
                    else "N/A"
                )
                ar = (
                    f"{row['annual_return']:+.1%}"
                    if not pd.isna(row.get("annual_return"))
                    else "N/A"
                )
                sr = (
                    f"{row['sharpe_ratio']:.2f}"
                    if not pd.isna(row.get("sharpe_ratio"))
                    else "N/A"
                )
                md = (
                    f"{row['max_drawdown']:.1%}"
                    if not pd.isna(row.get("max_drawdown"))
                    else "N/A"
                )
                cr = (
                    f"{row['calmar_ratio']:.2f}"
                    if not pd.isna(row.get("calmar_ratio"))
                    else "N/A"
                )
                wr = (
                    f"{row['win_rate']:.1%}"
                    if not pd.isna(row.get("win_rate"))
                    else "N/A"
                )
                lines.append(
                    f"| {row['strategy']} | {row['period']} | {tr} | {ar} | {sr} | {md} | {cr} | {wr} |"
                )
            lines.append("")

        # Top 5 by total_return (mean across periods)
        lines.append(f"### Top 5 — {group_label}")
        lines.append("")
        summary = (
            df.groupby(["strategy", "rebalance"])
            .agg(
                mean_return=("total_return", "mean"),
                mean_sharpe=("sharpe_ratio", "mean"),
                mean_mdd=("max_drawdown", "mean"),
            )
            .reset_index()
        )
        top5 = summary.sort_values("mean_return", ascending=False).head(5)
        lines.append("| Strategy | Rebalance | Mean Return | Mean Sharpe | Mean MDD |")
        lines.append("|----------|-----------|-------------|-------------|----------|")
        for _, row in top5.iterrows():
            lines.append(
                f"| {row['strategy']} | {row['rebalance']} | "
                f"{row['mean_return']:+.1%} | {row['mean_sharpe']:.2f} | "
                f"{row['mean_mdd']:.1%} |"
            )
        lines.append("")

    # IC Summary
    lines.append("## IC Summary")
    lines.append("")
    ic_data = {}
    for group_key in all_results:
        if "_ic_meta" in all_results[group_key]:
            ic_data.update(all_results[group_key]["_ic_meta"])
    if ic_data:
        lines.append("| Factor | IC Mean | IC IR | Pos% | N Days | Confidence |")
        lines.append("|--------|---------|-------|------|--------|------------|")
        for fname, ic in sorted(ic_data.items()):
            conf = JQ_FACTOR_CATEGORIES.get(fname, "?")
            lines.append(
                f"| {fname} | {ic.get('ic_mean', 0):+.4f} | "
                f"{ic.get('ic_ir', 0):.2f} | "
                f"{ic.get('ic_positive_pct', 0):.0%} | "
                f"{ic.get('n_days', 0)} | {conf} |"
            )
        lines.append("")

    # Strategy count
    lines.append("## Stats")
    lines.append("")
    lines.append(f"- Total JQ factors: {len(JQ_FACTOR_REGISTRY)}")
    lines.append(f"- Total JQ strategies: {len(JQ_STRATEGIES)}")
    lines.append(f"- Total platform strategies: {len(ALL_STRATEGIES)}")
    lines.append("")

    report = "\n".join(lines)
    report_path = output_dir / "report.md"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(report)
    logger.info("Report saved to %s", report_path)
    return report


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    logger.info("=" * 60)
    logger.info("JQ Strategy Comparison")
    logger.info("=" * 60)

    # Output directory
    run_id = f"jq_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = TEMP_REPORTS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    t0 = time.time()
    panels = load_panels(START_DATE, END_DATE)
    close_panel = panels.get("close")
    if close_panel is None:
        logger.error("No close panel found!")
        sys.exit(1)
    logger.info("Data loaded in %.1fs", time.time() - t0)

    # Run comparisons per group
    all_results: dict[str, dict] = {}
    for group_key, (group_label, strategies) in STRATEGY_GROUPS.items():
        t1 = time.time()
        logger.info("\n--- %s ---", group_label)
        try:
            results = compute_results(panels, group_label, strategies)
            all_results[group_key] = results
            logger.info("  Done in %.1fs", time.time() - t1)

            # Print summary to stdout
            comparison_print_summary(results, strategies, "total_return")
            comparison_print_summary(results, strategies, "sharpe_ratio")

        except Exception as e:
            logger.error("Failed for %s: %s", group_label, e)
            import traceback

            traceback.print_exc()

    # Generate report
    logger.info("\n%s", "=" * 60)
    logger.info("Generating report ...")
    report = generate_markdown_report(all_results, close_panel, output_dir)
    logger.info("Report:\n%s", report[:500])

    # Save manifest
    manifest = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "config": {
            "start": START_DATE,
            "end": END_DATE,
            "periods": PERIODS,
            "rebalances": REBALANCES,
            "top_k": TOP_K,
            "cost_bp": COST_BP,
        },
        "results": {
            group_key: {
                "n_strategies": len(results) - (1 if "_ic_meta" in results else 0)
            }
            for group_key, results in all_results.items()
        },
        "close_panel_shape": list(close_panel.shape) if close_panel is not None else [],
        "duration_seconds": time.time() - t0,
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    logger.info("Manifest saved to %s", output_dir / "manifest.json")
    logger.info("\nDone in %.1fs", time.time() - t0)
    logger.info("Output: %s", output_dir)


if __name__ == "__main__":
    main()
