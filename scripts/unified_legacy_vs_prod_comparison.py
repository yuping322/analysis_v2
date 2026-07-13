#!/usr/bin/env python3
"""Unified comparison: legacy (JQ top 9) vs production (22) strategies.

Maps legacy magic factor names to the closest real factors from the standard
factor cache. Skips S1 (ETF Premium) due to fund_nav data gap (2026+ only).

Usage::

    uv run python3 scripts/unified_legacy_vs_prod_comparison.py
"""

from __future__ import annotations

import json, logging, sys, time, warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_BACKTEST_DIR
from analysis_v2.strategies.comparison import compare_all, results_to_dataframe
from analysis_v2.strategies.registry import ALL_STRATEGIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("unified_cmp")
warnings.filterwarnings("ignore")

# Config
START = "2020-01-01"
END = "2025-12-31"
TOP_K = 30
REBALANCES = ["10d", "20d"]
COST_BP = 0.8

# Legacy strategy → real factor weights (best-approximation mapping)
LEGACY_WEIGHTS: dict[str, dict[str, float]] = {
    "Strat02_ETF_Momentum_EPO":   {"momentum": 1.0},
    "Strat03_RSRS_Timing":        {"momentum": 1.0},
    "Strat04_FScore_RSRS":        {"f_score": 0.7, "dim_quality": 0.3},
    "Strat05_Consistency_Risk":   {"market_cap": -1.0},
    "Strat06_MultiFactor_Quantile": {"roe_ttm": 0.5, "pb_ratio": -0.3, "market_cap": -0.2},
    "Strat07_PEG_Growth_RSRS":    {"yoy_eps_q": 0.6, "pe": -0.4},
    "Strat08_PB_POE_MA":          {"pb_roe": 1.0},
    "Strat09_HighGrowth_PEG":     {"yoy_np_q": 0.5, "yoy_or_q": 0.5},
    "Strat10_ThreeRound_Screen":  {"roe_ttm": 0.5, "pb_ratio": -0.3, "yoy_np_q": 0.2},
}


def main():
    t0 = time.time()

    # Collect production strategies
    prod_names = sorted(k for k, v in ALL_STRATEGIES.items() if getattr(v, "group", "") == "production")
    logger.info("Production strategies: %d", len(prod_names))

    # Build unified weight map
    weight_map: dict[str, dict[str, float]] = dict(LEGACY_WEIGHTS)
    for sname in prod_names:
        meta = ALL_STRATEGIES[sname]
        w = getattr(meta, "weights", {})
        if w:
            weight_map[sname] = dict(w)

    logger.info("Total strategies: %d", len(weight_map))

    # Collect all needed factors
    needed = sorted(set(f for w in weight_map.values() for f in w))
    logger.info("Factor names needed: %s", needed)

    # Load data
    cache = FactorCache()
    logger.info("Loading close panel %s..%s ...", START, END)
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    logger.info("Close: %s", str(close.shape))

    factor_panels: dict[str, pd.DataFrame] = {}
    for fname in needed:
        try:
            panel = cache.get(fname, START, END)
            factor_panels[fname] = panel
            logger.info("  Loaded %s: %s", fname, str(panel.shape))
        except Exception as e:
            logger.warning("  %s: NOT FOUND (%s)", fname, e)

    # Also try loading pe (needed by S7)
    if "pe" not in factor_panels:
        try:
            panel = cache.get("pe_ttm", START, END)
            factor_panels["pe"] = panel
            logger.info("  Loaded pe (from pe_ttm): %s", str(panel.shape))
        except Exception:
            pass

    logger.info("Loaded %d factor panels", len(factor_panels))

    # Periods
    periods = [
        ("2020-2025 Full",  "2020-01-01", "2025-12-31"),
        ("2020-2022 IS",    "2020-01-01", "2022-12-31"),
        ("2023-2025 OOS",   "2023-01-01", "2025-12-31"),
    ]

    # Run
    logger.info("Running compare_all...")
    results = compare_all(
        close=close, factor_panels=factor_panels, strategies=weight_map,
        periods=periods, rebalances=REBALANCES, top_k=TOP_K,
        cost_bp=COST_BP, min_coverage=0.25,
    )

    # Output
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = TEMP_BACKTEST_DIR / f"unified_legacy_vs_prod_{run_ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # result.json
    flat: dict = {}
    for sname, pdict in results.items():
        if sname.startswith("_"):
            continue
        for plabel, rdict in pdict.items():
            for reb, metrics in rdict.items():
                flat[f"{sname}|{plabel}|{reb}"] = metrics
    (out_dir / "result.json").write_text(json.dumps(flat, indent=2, default=str))

    # report.md
    df = results_to_dataframe(results)
    lines = [
        f"# Legacy vs Production 策略统一对比",
        f"",
        f"区间: {START} ~ {END} | Top-K: {TOP_K} | 手续费: {COST_BP}bp",
        f"",
    ]
    for period_label, ps, pe in periods:
        best = df[(df["period"] == period_label) & (df["rebalance"] == "10d")].copy()
        if best.empty:
            lines.append(f"## {period_label}\n*(no results)*\n")
            continue
        best = best.sort_values("sharpe_ratio", ascending=False)
        lines.append(f"## {period_label} (10d rebalance)")
        lines.append("")
        lines.append("| # | 策略 | 年化 | 夏普 | 最大回撤 | 胜率 | 分组 |")
        lines.append("|---|------|-----:|-----:|-------:|-----:|------|")
        for i, (_, row) in enumerate(best.iterrows(), 1):
            grp = "legacy" if row["strategy"] in LEGACY_WEIGHTS else "prod"
            lines.append(
                f"| {i} | {row['strategy']} | {row['annual_return']:.1%} | "
                f"{row['sharpe_ratio']:.2f} | {row['max_drawdown']:.1%} | "
                f"{row['win_rate']:.1%} | {grp} |"
            )
        lines.append("")

    skipped = results.get("_skipped", {})
    lines.append("## Skipped")
    if skipped:
        for s, info in skipped.items():
            lines.append(f"- **{s}**: {info['available']}/{info['needed']} factors, coverage {info['coverage']:.0%}")
    else:
        lines.append("*(none)*")
    lines.append("")
    lines.append("## Notes")
    lines.append("- **S1 (ETF Premium)**: 跳过 — fund_nav 仅 2026-04+")
    lines.append("- Legacy 策略使用代理因子映射，非原始 JQ 因子")
    (out_dir / "report.md").write_text("\n".join(lines))

    # manifest.json
    (out_dir / "manifest.json").write_text(json.dumps({
        "command": "scripts/unified_legacy_vs_prod_comparison.py",
        "start": START, "end": END, "n_strategies": len(weight_map),
        "n_factors": len(factor_panels), "n_skipped": len(skipped),
        "elapsed_s": time.time() - t0, "timestamp": run_ts,
    }, indent=2))

    elapsed = time.time() - t0
    logger.info("Done in %.1fs → %s", elapsed, out_dir)
    print(f"\nDone. {len(weight_map)} strategies in {elapsed:.0f}s.")
    print(f"Output: {out_dir}")
    print(f"See: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
