#!/usr/bin/env python3
"""Comprehensive Multi-Strategy Comparison Runner.

Produces a full comparison table of ALL strategies (platform 21 + JQ 71)
across multiple periods and rebalance frequencies.

Usage::
    uv run python scripts/compare_all_strategies.py
    uv run python scripts/compare_all_strategies.py --fast           # Use cached factors only
    uv run python scripts/compare_all_strategies.py --live           # Fresh compute from market data
    uv run python scripts/compare_all_strategies.py --periods 2024   # Single period
    uv run python scripts/compare_all_strategies.py --output report.md

Environment::
    DATA_CACHE_DIR  Override data_cache path (default: ./data_cache)
    START_DATE      Start date (default: 2023-10-01)
    END_DATE        End date (default: 2026-07-03)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("compare_all")

# ── Default Periods ────────────────────────────────────────────────────

DEFAULT_PERIODS: list[tuple[str, str, str]] = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]

DEFAULT_TOP_K = 30
DEFAULT_REBALANCES = ["5d", "10d", "20d"]
# Period label aliases (user-friendly → dict key)
PERIOD_LABELS: dict[str, str] = {
    "2024": "2024全年",
    "2025H1": "2025H1",
    "2025H2": "2025H2",
    "2026H1": "2026H1",
}

# Output directory for reports
OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "reports"

# Cache directories for strategy factors
STRATEGY_A_CACHE = PROJECT_ROOT / "scripts/strategy_a" / "factors_cache"
STRATEGY_B_CACHE = PROJECT_ROOT / "scripts/strategy_b" / "factors_cache"


# ═══════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════


def load_market_data(
    start_ymd: str = "2023-10-01",
    end_ymd: str = "2026-07-03",
    csi1000_only: bool = False,
) -> dict[str, Any] | None:
    """Load market data panels for factor computation.

    Returns None if market data not available.
    """
    try:
        from analysis_v2.ml.platform.data.data_adapter import load_raw_market_data
        logger.info("Loading market data %s → %s...", start_ymd, end_ymd)
        t0 = time.time()
        panels = load_raw_market_data(
            start_ymd=start_ymd,
            end_ymd=end_ymd,
            csi1000_only=csi1000_only,
        )
        logger.info("Market data loaded in %.1fs (%d stocks)", time.time() - t0, panels["close"].shape[1])
        return panels
    except Exception as e:
        logger.warning("Cannot load market data: %s", e)
        return None


# ═══════════════════════════════════════════════════════════════════════════
# Factor Computation
# ═══════════════════════════════════════════════════════════════════════════


def compute_baseline_factors(
    panels: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute baseline factors (the 5 from strategy_a).

    Tries cache first, falls back to live computation.
    """
    # Try cache first
    if STRATEGY_A_CACHE.exists():
        try:
            from analysis_v2.ml.platform.data.data_adapter import load_factors_baseline_from_cache
            close, factors = load_factors_baseline_from_cache(str(STRATEGY_A_CACHE))
            logger.info("Loaded %d baseline factors from cache", len(factors))
            return factors
        except Exception as e:
            logger.warning("Cache load failed: %s", e)

    if panels is None:
        logger.warning("No baseline factors available (no cache, no market data)")
        return factors

    # Compute from market data (approximation)
    logger.info("Computing baseline factors from market data...")
    close = panels["close"]

    # yoy_eps_q ≈ rank(-pe_ttm_growth). Use rolling earnings proxy.
    # For now, use a stub that returns neutral scores.
    factors["yoy_eps_q"] = pd.DataFrame(0.5, index=close.index, columns=close.columns)

    # defense_profitability ≈ vol(returns)^-1 + pb^-1
    rets = close.pct_change(fill_method=None)
    vol = rets.rolling(60).std()
    pb = panels.get("pb")
    if pb is not None:
        defense = (1.0 / vol).fillna(0).rank(axis=1, pct=True) + \
                  (-1.0 * pb).rank(axis=1, pct=True)
    else:
        defense = (1.0 / vol).fillna(0).rank(axis=1, pct=True)
    factors["defense_profitability"] = defense

    # dim_quality ≈ rank(-returns_vol) + rank(-turnover)
    to = panels.get("turnover_rate_f")
    if to is not None:
        dim = (-1.0 * vol).rank(axis=1, pct=True) + \
              (-1.0 * to).rank(axis=1, pct=True)
    else:
        dim = (-1.0 * vol).rank(axis=1, pct=True)
    factors["dim_quality"] = dim

    # liquidity_amihud ≈ rank(-abs(ret)/vol_amount)
    amt = panels.get("amount")
    if amt is not None:
        amihud = (rets.abs() / (amt + 1e-12)).fillna(0).rank(axis=1, pct=True)
        factors["liquidity_amihud"] = -amihud
    else:
        factors["liquidity_amihud"] = pd.DataFrame(0.5, index=close.index, columns=close.columns)

    # flow_net_mom_20 ≈ rank(rolling_sum(large_net_inflow, 20))
    mf = panels.get("large_net_inflow")
    if mf is not None:
        flow = mf.rolling(20).sum().rank(axis=1, pct=True)
        factors["flow_net_mom_20"] = flow
    else:
        factors["flow_net_mom_20"] = pd.DataFrame(0.5, index=close.index, columns=close.columns)

    logger.info("Computed %d baseline factors from market data", len(factors))
    return factors


def compute_strategy_b_factors(
    panels: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute Strategy B factors.

    Tries cache first, falls back to live computation.
    """
    factors: dict[str, pd.DataFrame] = {}

    # Try cache first
    if STRATEGY_B_CACHE.exists():
        try:
            from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache
            close, factors = load_factors_from_cache(str(STRATEGY_B_CACHE))
            logger.info("Loaded %d strategy B factors from cache", len(factors))
            return factors
        except Exception as e:
            logger.warning("Cache load failed: %s", e)

    if panels is None:
        logger.warning("No strategy B factors available")
        return factors

    # Compute from market data
    logger.info("Computing strategy B factors from market data...")
    try:
        from analysis_v2.ml.platform.data.data_adapter import compute_all_factors_b
        factors = compute_all_factors_b(panels)
        logger.info("Computed %d strategy B factors", len(factors))
    except Exception as e:
        logger.error("Failed to compute strategy B factors: %s", e)

    return factors


def compute_jq_factors(
    panels: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute JQ factors from market data.

    Stub factors return 0.5 constant. Returns empty dict if no market data.
    """
    if panels is None:
        logger.warning("No JQ factors available (no market data)")
        return {}

    try:
        from analysis_v2.ml.platform.components.factors.jq_factors import compute_jq_factor_panels
        logger.info("Computing JQ factors from market data...")
        t0 = time.time()
        factors = compute_jq_factor_panels(panels)
        logger.info(
            "Computed %d JQ factors in %.1fs",
            len(factors),
            time.time() - t0,
        )
        return factors
    except Exception as e:
        logger.error("Failed to compute JQ factors: %s", e)
        return {}


def merge_factor_panels(
    baseline: dict[str, pd.DataFrame],
    strategy_b: dict[str, pd.DataFrame],
    jq: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Merge all factor panels into a single dict for backtesting."""
    all_factors: dict[str, pd.DataFrame] = {}
    all_factors.update(baseline)
    all_factors.update(strategy_b)
    all_factors.update({k: v for k, v in jq.items() if k not in all_factors})
    logger.info("Total unique factors available: %d", len(all_factors))
    return all_factors


# ═══════════════════════════════════════════════════════════════════════════
# Comparison Execution
# ═══════════════════════════════════════════════════════════════════════════


def run_comparison(  # noqa: PLR0913
    close: pd.DataFrame,
    factor_panels: dict[str, pd.DataFrame],
    include_strategies: str = "all",
    periods: list[tuple[str, str, str]] | None = None,
    rebalances: list[str] | None = None,
    top_k: int = 30,
    include_ic: bool = True,
) -> dict[str, Any]:
    """Run the full strategy comparison.

    Args:
        close: Close price panel (date×symbol).
        factor_panels: Factor name → panel dict.
        include_strategies: "all" (92), "platform_only" (21), "jq_only" (71).
        periods: Period list.
        rebalances: Rebalance frequency list.
        top_k: Top N stocks per rebalance.
        include_ic: Compute IC metrics for each factor.

    Returns:
        Comparison results dict from compare_all().
    """
    if periods is None:
        periods = DEFAULT_PERIODS
    if rebalances is None:
        rebalances = DEFAULT_REBALANCES

    from analysis_v2.ml.platform.components.strategy.comparison import compare_all
    from analysis_v2.ml.platform.components.strategy.strategy_registry import (
        ALL_STRATEGIES as PLATFORM_STRATEGIES,
    )
    from analysis_v2.ml.platform.components.strategy.jq_strategies import (
        JQ_STRATEGIES as JQ_STRATEGIES_DICT,
    )

    # Build the strategy dict
    strategies: dict[str, Any] = {}
    if include_strategies in ("all", "platform_only"):
        strategies.update(PLATFORM_STRATEGIES)
    if include_strategies in ("all", "jq_only"):
        strategies.update(JQ_STRATEGIES_DICT)

    logger.info(
        "Running comparison: %d strategies, %d periods, %d rebalances, top_k=%d",
        len(strategies),
        len(periods),
        len(rebalances),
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
        include_ic=include_ic,
    )
    elapsed = time.time() - t0
    n_success = len([k for k in results if k != "_ic_meta"])
    n_total = len(strategies)
    logger.info("Comparison complete: %d/%d strategies in %.1fs", n_success, n_total, elapsed)
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Output
# ═══════════════════════════════════════════════════════════════════════════


def write_report(
    results: dict[str, Any],
    output_path: str | Path,
    strategies: dict[str, Any] | None = None,
) -> None:
    """Write comprehensive Markdown report.

    Includes: per-rebalance tables, IC summary, strategy count, period coverage.
    """
    from analysis_v2.ml.platform.components.strategy.comparison import results_to_dataframe

    df = results_to_dataframe(results)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# 全策略对比报告\n")
    lines.append(f"- 生成时间: {pd.Timestamp.now():%Y-%m-%d %H:%M}")
    lines.append(f"- 策略总数: {df['strategy'].nunique()}")
    lines.append(f"- 回测周期: {df['period'].nunique()}")
    lines.append(f"- 再平衡频率: {df['rebalance'].nunique()}")
    lines.append(f"- Top-K: {df['rebalance'].iloc[0] if len(df) > 0 else 'N/A'}")
    lines.append("")

    # Summary by rebalance frequency
    for rebalance in sorted(df["rebalance"].unique()):
        sub = df[df["rebalance"] == rebalance].copy()
        lines.append(f"\n## Rebalance: {rebalance}\n")
        lines.append("| Strategy | Period | Total Return | Sharpe | Max DD | Win Rate |")
        lines.append("|----------|--------|-------------|--------|--------|----------|")

        for _, row in sub.sort_values(["strategy", "period"]).iterrows():
            lines.append(
                f"| {row['strategy']} | {row['period']} | "
                f"{row.get('total_return', 0):+.4f} | "
                f"{row.get('sharpe_ratio', 0):.4f} | "
                f"{row.get('max_drawdown', 0):.4f} | "
                f"{row.get('win_rate', 0):.2%} |"
            )

    # IC summary
    if "_ic_meta" in results and results["_ic_meta"]:
        lines.append("\n## IC 汇总\n")
        lines.append("| Factor | IC Mean | IC IR | Pos% | Days |")
        lines.append("|--------|--------|-------|------|------|")
        for fname, ic_data in sorted(results["_ic_meta"].items()):
            lines.append(
                f"| {fname} | {ic_data.get('ic_mean', 0):.4f} | "
                f"{ic_data.get('ic_ir', 0):.2f} | "
                f"{ic_data.get('ic_positive_pct', 0):.1%} | "
                f"{ic_data.get('n_days', 0)} |"
            )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written to %s", output_path)


def write_json(
    results: dict[str, Any],
    output_path: str | Path,
) -> None:
    """Write results as JSON."""
    from analysis_v2.ml.platform.components.strategy.comparison import (
        results_to_dataframe,
    )

    df = results_to_dataframe(results)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to serializable format
    records = df.to_dict("records")
    cleaned: list[dict[str, Any]] = []
    for r in records:
        cleaned.append({k: (None if pd.isna(v) else v) for k, v in r.items()})

    data = {
        "generated_at": str(pd.Timestamp.now()),
        "n_strategies": df["strategy"].nunique(),
        "n_periods": df["period"].nunique(),
        "results": cleaned,
    }
    if "_ic_meta" in results:
        data["ic_summary"] = results["_ic_meta"]

    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("JSON written to %s", output_path)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Strategy Comprehensive Comparison Runner",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use cached factors only (skip fresh market data load)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Fresh compute from market data (overrides cache)",
    )
    parser.add_argument(
        "--periods",
        type=str,
        default="all",
        choices=["all", "2024", "2025H1", "2025H2", "2026H1"],
        help="Which period(s) to run",
    )
    parser.add_argument(
        "--strategies",
        type=str,
        default="all",
        choices=["all", "platform_only", "jq_only"],
        help="Which strategies to include",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_DIR / "comparison_report.md"),
        help="Output report path",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=str(OUTPUT_DIR / "comparison_results.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Top N stocks per rebalance",
    )
    parser.add_argument(
        "--rebalances",
        type=str,
        nargs="+",
        default=DEFAULT_REBALANCES,
        help="Rebalance frequencies",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    start_ymd = os.environ.get("START_DATE", "2023-10-01")
    end_ymd = os.environ.get("END_DATE", "2026-07-03")

    # Determine periods
    if args.periods == "all":
        periods = DEFAULT_PERIODS
    else:
        period_map = {p[0]: p for p in DEFAULT_PERIODS}
        period_label = PERIOD_LABELS.get(args.periods, args.periods)
        periods = [period_map[period_label]]

    # Load market data (unless --fast, then skip)
    panels: dict[str, Any] | None = None
    if args.live or not args.fast:
        panels = load_market_data(start_ymd, end_ymd)
    else:
        logger.info("Fast mode: using cached factors only")

    # Compute factor panels
    t0 = time.time()
    baseline_factors: dict[str, pd.DataFrame] = {}
    strategy_b_factors: dict[str, pd.DataFrame] = {}
    jq_factors: dict[str, pd.DataFrame] = {}

    if not args.fast or not panels:
        # Normal mode: compute everything we can
        baseline_factors = compute_baseline_factors(panels)
        strategy_b_factors = compute_strategy_b_factors(panels)
        jq_factors = compute_jq_factors(panels)
    else:
        # Fast mode: only cached factors
        baseline_factors = compute_baseline_factors(None)
        strategy_b_factors = compute_strategy_b_factors(None)

    all_factors = merge_factor_panels(baseline_factors, strategy_b_factors, jq_factors)

    # Determine close panel (from either cache or market data)
    close: pd.DataFrame | None = None
    if STRATEGY_B_CACHE.exists() and not args.live:
        try:
            from analysis_v2.ml.platform.data.data_adapter import load_factors_from_cache
            close, _ = load_factors_from_cache(str(STRATEGY_B_CACHE))
        except Exception:
            pass
    if close is None and panels is not None:
        close = panels["close"]
    if close is None:
        logger.error("No close data available. Cannot run comparison.")
        return 1

    # Run comparison
    results = run_comparison(
        close=close,
        factor_panels=all_factors,
        include_strategies=args.strategies,
        periods=periods,
        rebalances=args.rebalances,
        top_k=args.top_k,
        include_ic=True,
    )

    elapsed = time.time() - t0
    n_success = len([k for k in results if k != "_ic_meta"])
    logger.info("Total: %d strategies completed in %.1fs", n_success, elapsed)

    # Print summary to stdout
    from analysis_v2.ml.platform.components.strategy.comparison import print_summary
    print_summary(results, metric="total_return")
    print_summary(results, metric="sharpe_ratio")

    # Write report
    if args.output:
        write_report(results, args.output)
    if args.json:
        write_json(results, args.json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
