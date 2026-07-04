"""Comprehensive JQ + Strategy A/B + Full Strategy Comparison.

Computes ALL factors (83 JQ + 8 strategy B) from synthetic market data,
then runs compare_all across ALL_STRATEGIES (98 total) to produce:
  - data_cache/temp/reports/jqtest_comparison.md   (human-readable)
  - data_cache/temp/reports/jqtest_comparison.json (machine-readable)

Usage::

    uv run python3 scripts/run_jq_comparison.py

Output locations:
    data_cache/temp/reports/jqtest_comparison.md
    data_cache/temp/reports/jqtest_comparison.json
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("run_jq_comparison")

# ── Constants ──────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data_cache"
TEMP_REPORTS_DIR = CACHE_DIR / "temp" / "reports"
TEMP_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

N_DATES = 252
N_STOCKS = 500
SYMBOLS = [f"S{i:04d}" for i in range(N_STOCKS)]
DATE_RANGE = pd.date_range("2024-01-01", periods=N_DATES, freq="B")
TOP_K = 30
COST_BP = 0.8


# ── Logging ────────────────────────────────────────────────────────────


def _log_section(title: str) -> None:
    logger.info("")
    logger.info("═" * 60)
    logger.info("  %s", title)
    logger.info("═" * 60)


# ════════════════════════════════════════════════════════════════════════
# Synthetic Data Generation
# ════════════════════════════════════════════════════════════════════════


def _generate_synthetic_panels(
    n_dates: int = N_DATES,
    n_stocks: int = N_STOCKS,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate synthetic market data panels.

    Covers all required panels for both JQ factors and strategy B factors.
    LOW-confidence JQ stubs (profit, growth, analyst, debt, old_ema_placeholder)
    return constant 0.5 regardless of inputs.
    """
    rng = np.random.RandomState(seed)
    dates = DATE_RANGE[:n_dates]
    symbols = SYMBOLS[:n_stocks]

    # Base close price: random walk
    log_ret = rng.randn(n_dates, n_stocks) * 0.015
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(log_ret, axis=0)),
        index=dates,
        columns=symbols,
    )

    # Derived price panels
    high = close * (1.0 + rng.uniform(0.005, 0.03, (n_dates, n_stocks)))
    low = close * (1.0 - rng.uniform(0.005, 0.03, (n_dates, n_stocks)))

    # Volume: log-normal
    volume = pd.DataFrame(
        rng.lognormal(mean=14, sigma=1.0, size=(n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    ).astype(float)

    # Amount = volume * close / 10 (roughly)
    amount = volume * close / 10.0

    # PB ratio ~ uniform(0.5, 5)
    pb = pd.DataFrame(
        rng.uniform(0.5, 5.0, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )

    # Circulation market value ~ uniform(1e8, 1e11)
    circ_mv = pd.DataFrame(
        rng.uniform(1e8, 1e11, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )

    # Turnover rate ~ uniform(0, 0.3)
    turnover_rate_f = pd.DataFrame(
        rng.uniform(0.0, 0.3, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )

    # Large net inflow ~ normal
    large_net_inflow = pd.DataFrame(
        rng.randn(n_dates, n_stocks) * 1e7,
        index=dates,
        columns=symbols,
    )

    # Index close (CSI500) — needs DataFrame for cross-sectional alignment
    close_index = pd.DataFrame(
        5000.0 * np.exp(np.cumsum(rng.randn(n_dates, 1) * 0.005, axis=0)),
        index=dates,
        columns=["index"],
    )

    # Industry mapping
    n_industries = 10
    industry_labels = [f"industry_{i}" for i in range(n_industries)]
    industry_arr = rng.choice(industry_labels, size=n_stocks)
    industry_df = pd.DataFrame({
        "symbol": [s.lower() for s in symbols],
        "industry_code": [f"ind_{i}" for i in rng.randint(0, n_industries, size=n_stocks)],
    })

    # Supplementary panels for LOW-confidence stubs (just need them to exist)
    pe = pd.DataFrame(
        rng.uniform(5.0, 50.0, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )

    panels: dict[str, Any] = {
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
        "pe_ratio": pe * 1.0,
        # Stub panels for LOW confidence factors
        "pe_ttm": pe * 0.95,
        "free_share_ratio": pd.DataFrame(
            rng.uniform(0.2, 0.8, (n_dates, n_stocks)),
            index=dates,
            columns=symbols,
        ),
        "dv_ratio": pd.DataFrame(
            rng.uniform(0.0, 0.05, (n_dates, n_stocks)),
            index=dates,
            columns=symbols,
        ),
        "dv_ttm": pd.DataFrame(
            rng.uniform(0.0, 0.05, (n_dates, n_stocks)),
            index=dates,
            columns=symbols,
        ),
        "eps_ttm": pd.DataFrame(
            rng.uniform(0.1, 5.0, (n_dates, n_stocks)),
            index=dates,
            columns=symbols,
        ),
    }
    return panels


# ════════════════════════════════════════════════════════════════════════
# Factor Computation
# ════════════════════════════════════════════════════════════════════════


def compute_all_factors(panels: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Compute all JQ + strategy B factors from raw panels.

    Returns a combined factor_panels dict suitable for compare_all().
    """
    _log_section("Step 1: Computing JQ factors (83)")
    from analysis_v2.ml.platform.components.factors.jq_factors import (  # noqa: C0415
        compute_jq_factor_panels,
    )

    jq_panels = compute_jq_factor_panels(panels)
    logger.info("  Computed %d JQ factors", len(jq_panels))

    _log_section("Step 2: Computing Strategy B factors (8)")
    from analysis_v2.ml.platform.data.data_adapter import (  # noqa: C0415
        compute_all_factors_b,
    )

    sb_panels = compute_all_factors_b(panels)
    logger.info("  Computed %d Strategy B factors", len(sb_panels))

    _log_section("Step 2.5: Computing Baseline factors + Prod stubs")
    from analysis_v2.ml.platform.components.factors.baseline_factors import (  # noqa: C0415
        compute_baseline_factor_panels,
    )

    baseline_panels = compute_baseline_factor_panels(panels)
    logger.info(
        "  Computed %d baseline/prod factors",
        len(baseline_panels),
    )
    # Merge: JQ factors take priority (some names may overlap with old names)
    merged = dict(jq_panels)
    merged.update(sb_panels)
    merged.update(baseline_panels)
    logger.info("  Total unique factor panels: %d", len(merged))

    return merged


# ════════════════════════════════════════════════════════════════════════
# Comparison Runner
# ════════════════════════════════════════════════════════════════════════


def run_full_comparison(
    panels: dict[str, Any],
    use_ic: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run full multi-strategy × multi-period comparison.

    Args:
        panels: Market data panels from _generate_synthetic_panels.
        use_ic: If True, compute IC metrics.

    Returns:
        (results_dict, flattened_df) from compare_all().
    """
    from analysis_v2.ml.platform.components.strategy.comparison import (  # noqa: C0415
        compare_all,
        print_summary,
        results_to_dataframe,
    )
    from analysis_v2.ml.platform.components.strategy.strategy_registry import (  # noqa: C0415
        ALL_STRATEGIES,
        BT_PERIODS,
    )

    # Phase 1: Compute all factors
    factor_panels = compute_all_factors(panels)
    close = panels["close"]

    # Verify factor coverage across strategy groups
    _log_section("Step 3: Factor Coverage Analysis")
    from collections import defaultdict
    groups: dict[str, list[str]] = defaultdict(list)
    for sname, meta in ALL_STRATEGIES.items():
        groups[meta.group or "ungrouped"].append(sname)
    for group_name, strategy_names in sorted(groups.items()):
        all_needed: set[str] = set()
        for sname in strategy_names:
            meta = ALL_STRATEGIES.get(sname)
            if meta:
                all_needed.update(meta.weights.keys())
        available = all_needed & set(factor_panels.keys())
        missing = all_needed - set(factor_panels.keys())
        coverage = 100.0 * len(available) / max(len(all_needed), 1)
        logger.info(
            "  Group '%s' (%d strategies): %d/%d factors available (%.0f%%)",
            group_name,
            len(strategy_names),
            len(available),
            len(all_needed),
            coverage,
        )
        if missing:
            logger.info("    Missing: %s", sorted(missing))

    # Phase 2: Run comparison
    _log_section(
        "Step 4: Running compare_all "
        "(98 strategies x 4 periods x 3 rebalances)"
    )
    logger.info("  This may take a few minutes...")

    results = compare_all(
        close=close,
        factor_panels=factor_panels,
        strategies=ALL_STRATEGIES,
        periods=BT_PERIODS,
        rebalances=["5d", "10d", "20d"],
        top_k=TOP_K,
        cost_bp=COST_BP,
        include_ic=use_ic,
    )

    # Phase 3: Print summary
    _log_section("Step 5: Results Summary")
    print_summary(results, ALL_STRATEGIES, metric="total_return", rebalance="10d")
    print("")
    print_summary(results, ALL_STRATEGIES, metric="sharpe_ratio", rebalance="10d")

    _log_section("Step 6: Detailed Report Generation")
    df = results_to_dataframe(results)
    logger.info("  Results DataFrame: %d rows x %d columns", *df.shape)

    return results, df


# ════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════


def main() -> None:
    """Entry point — full JQ strategy comparison."""
    _log_section("JQ Strategy Comparison — All 98 Strategies")

    logger.info(
        "Generating synthetic market data (%d stocks x %d days)...",
        N_STOCKS,
        N_DATES,
    )
    panels = _generate_synthetic_panels()

    results, df = run_full_comparison(panels)

    # Save outputs
    _log_section("Saving Results")

    json_path = TEMP_REPORTS_DIR / "jqtest_comparison.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("  JSON: %s", json_path)

    md_path = TEMP_REPORTS_DIR / "jqtest_comparison.md"
    with open(md_path, "w") as f:
        f.write("# JQ Strategy Comparison Report\n\n")
        f.write(f"- Generated: {datetime.now().isoformat()}\n")
        f.write(f"- Strategies: 98 total (27 existing + 71 JQ)\n")
        f.write(f"- Stocks: {N_STOCKS}, Days: {N_DATES}\n")
        f.write(f"- Top-K: {TOP_K}, Cost: {COST_BP}bp\n\n")

        f.write("## Overall\n\n")
        f.write(df.to_markdown(index=False) + "\n\n")
    logger.info("  Markdown: %s", md_path)

    logger.info("Done!")


if __name__ == "__main__":
    main()
