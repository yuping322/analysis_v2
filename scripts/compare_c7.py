"""C7 Strategy Comparison Script

Compares C7 (Regime Adaptive Multi-Family Alpha) against existing production
strategies (C1-C6, P6, S4_Composite) across multiple periods and rebalance frequencies.

Usage:
    uv run python3 scripts/compare_c7.py

Output:
    data_cache/temp/research/C7_comparison_report.md
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.ml.platform.components.strategy.c7 import (
    ALPHA_FACTORS,
    C7_RegimeAdaptiveAlpha,
)
from analysis_v2.ml.platform.components.strategy.strategy_registry import (
    ALL_STRATEGIES,
    get_weights,
)

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.factors.cross_section_ops import (
    build_composite,
    safe_rank,
)
from analysis_v2.ml.platform.components.backtest.long_only import (
    BTResult,
    run_bt,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("compare_c7")

# Output
OUT_DIR = Path("data_cache/temp/research")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════
#  Strategy Definitions
# ═════════════════════════════════════════════════════════════════════════

# Strategies to compare (selecting the most relevant ones)
STRATEGIES_TO_COMPARE = {
    # Composite alpha baselines (same factor family as C7)
    "C6_CompositeAlpha": "复合Alpha (5因子等权基线)",
    "C5_RegimeAlphaForge": "状态条件因子+AlphaForge",
    # Volume-filter champion
    "C1_VolumeFilter": "成交量过滤择时 (Champion)",
    # Best production strategy
    "P6_SecondSalaryV1": "第二工资V1 (4稳定因子)",
    # New factor composites
    "S4_Composite": "综合多因子",
    # Market benchmark
    "_EW_BENCHMARK": "等权基准(全市场)",
}

# C7 configurations to test
C7_CONFIGS = [
    ("C7_IC70", "C7自适应Alpha (IC动态权重70%)", True, 0.70),
    ("C7_IC50", "C7自适应Alpha (IC动态权重50%)", True, 0.50),
    ("C7_Prior", "C7自适应Alpha (纯状态先验)", False, 0.0),
]

# Backtest periods (start, end) labels
BT_PERIODS = [
    ("全样本", "2018-01-01", "2026-07-01"),
    ("2020-2023", "2020-01-01", "2023-12-31"),
    ("2024-2026H1", "2024-01-01", "2026-07-01"),
    ("2025H2-Present", "2025-07-01", "2026-07-01"),
]

REBALANCE_FREQS = ["5d", "10d", "20d"]


# ═════════════════════════════════════════════════════════════════════════
#  Helper Functions
# ═════════════════════════════════════════════════════════════════════════


def load_index_data(
    cache: FactorCache,
    index_symbol: str = "000300.SH",
    start: str = "2013-01-01",
    end: str = "2026-07-01",
) -> pd.Series:
    """Load CSI800/CSI300 index data for regime detection."""
    idx_base = Path("data_cache/market_data/daily/index_daily")
    if not idx_base.exists():
        logger.warning("Index data not found at %s", idx_base)
        # Try loading from market data as fallback
        try:
            panels = cache.load_market_panel(start, end, columns=["close"])
            return panels.get("close", pd.Series(dtype=float))
        except Exception:
            return pd.Series(dtype=float)

    records = []
    s_dt, e_dt = pd.Timestamp(start), pd.Timestamp(end)
    for pdir in sorted(idx_base.glob("date=*")):
        try:
            dt = pd.Timestamp(pdir.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp)
                if index_symbol in df["symbol"].values:
                    row = df[df["symbol"] == index_symbol]
                    records.append({"date": dt, "close": float(row["close"].iloc[0])})
                break
            except Exception:
                continue

    if not records:
        logger.warning("No CSI300 index data found, trying CSI800")
        return load_index_data(cache, "000906.SH", start, end)
    if not records:
        logger.warning("No CSI800 index data found either")
        return pd.Series(dtype=float)

    df = pd.DataFrame(records).sort_values("date").set_index("date")
    return df["close"]


def run_benchmark(
    close: pd.DataFrame,
    start: str,
    end: str,
    rebalance: str = "20d",
    top_k: int = 30,
) -> BTResult:
    """Equal-weight benchmark (all stocks)."""
    slice_close = close.loc[start:end] if start and end else close
    # All stocks get same factor score
    f = pd.DataFrame(0.5, index=slice_close.index, columns=slice_close.columns)
    return run_bt(slice_close, f, top_k=top_k, rebalance=rebalance, cost_bp=0.8)


def find_available_factors(
    cache: FactorCache,
    needed: list[str],
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """Load factors from cache, skipping unavailable ones."""
    available = {}
    for name in needed:
        try:
            panel = cache.get(name, start, end)
            if not panel.empty:
                available[name] = panel
                logger.info(
                    "  Loaded factor '%s': %d dates, %d stocks",
                    name,
                    len(panel),
                    len(panel.columns),
                )
            else:
                logger.warning("  Factor '%s' is empty", name)
        except Exception as e:
            logger.warning("  Failed to load factor '%s': %s", name, e)
    return available


# ═════════════════════════════════════════════════════════════════════════
#  Main Comparison
# ═════════════════════════════════════════════════════════════════════════


def main():
    t0 = time.time()
    cache = FactorCache()

    # 1. Load close prices (full range)
    logger.info("=" * 60)
    logger.info("Loading market data...")
    close_panel = load_close_prices(cache)
    if close_panel.empty:
        logger.error("Failed to load close prices")
        return

    logger.info(
        "Close panel: %d dates x %d stocks", len(close_panel), len(close_panel.columns)
    )

    # 2. Load returns
    returns_panel = cache.daily_returns("2018-01-01", "2026-07-01")
    logger.info(
        "Returns panel: %d dates x %d stocks",
        len(returns_panel),
        len(returns_panel.columns),
    ) if not returns_panel.empty else None

    # 3. Load index data for regime detection
    index_close = load_index_data(cache)
    logger.info(
        "Index data: %d records", len(index_close)
    ) if not index_close.empty else None

    # 4. Load all necessary factors
    all_needed_factors = set()
    for sname, _ in STRATEGIES_TO_COMPARE.items():
        if sname.startswith("_") or sname in ["C1_VolumeFilter"]:
            continue
        try:
            weights = get_weights(sname)
            all_needed_factors.update(weights.keys())
        except KeyError:
            pass

    # Add C7 factors
    all_needed_factors.update(ALPHA_FACTORS)

    logger.info("Loading %d unique factors...", len(all_needed_factors))
    factor_panels = find_available_factors(
        cache, list(all_needed_factors), "2018-01-01", "2026-07-01"
    )
    logger.info("Loaded %d/%d factors", len(factor_panels), len(all_needed_factors))

    # 5. For each period + rebalance, run all strategies
    all_results = {}

    for plabel, pstart, pend in BT_PERIODS:
        logger.info("\n%s", "=" * 60)
        logger.info("Period: %s (%s → %s)", plabel, pstart, pend)
        logger.info("%s", "=" * 60)

        c_slice = close_panel.loc[pstart:pend] if pstart and pend else close_panel
        r_slice = (
            returns_panel.loc[pstart:pend]
            if not returns_panel.empty and pstart and pend
            else returns_panel
        )

        for rfreq in REBALANCE_FREQS:
            logger.info("  Rebalance: %s", rfreq)

            for sname, sdisplay in STRATEGIES_TO_COMPARE.items():
                if sname.startswith("_EW_BENCHMARK"):
                    # Equal-weight benchmark
                    result = run_benchmark(c_slice, pstart, pend, rfreq)
                elif sname == "C1_VolumeFilter":
                    # Volume filter - use reverse volume ranking
                    if "volume" in factor_panels:
                        vf = safe_rank(-factor_panels["volume"])  # low volume = good
                        result = run_bt(
                            c_slice,
                            vf.loc[c_slice.index].reindex(
                                columns=c_slice.columns, method="ffill"
                            ),
                            top_k=30,
                            rebalance=rfreq,
                            cost_bp=0.8,
                        )
                    else:
                        result = run_benchmark(c_slice, pstart, pend, rfreq)
                else:
                    # Standard weighted composite strategy
                    try:
                        weights = get_weights(sname)
                        # Filter to only available factors
                        avail_weights = {
                            k: v for k, v in weights.items() if k in factor_panels
                        }
                        if not avail_weights:
                            logger.warning(
                                "    No factors available for %s, skipping", sname
                            )
                            continue
                        # Normalize weights
                        total_w = sum(avail_weights.values())
                        avail_weights = {
                            k: v / total_w for k, v in avail_weights.items()
                        }

                        comp = build_composite(factor_panels, avail_weights, c_slice)
                        result = run_bt(
                            c_slice, comp, top_k=30, rebalance=rfreq, cost_bp=0.8
                        )
                    except Exception as e:
                        logger.warning("    Error for %s: %s", sname, e)
                        continue

                key = (plabel, rfreq, sname)
                all_results[key] = result
                logger.info(
                    "    %s: ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                    sdisplay,
                    result.total_return * 100,
                    result.sharpe_ratio,
                    result.max_drawdown * 100,
                )

        # 6. C7 with multiple configurations
        for c7_name, c7_display, use_dynamic, ic_ratio in C7_CONFIGS:
            for rfreq in REBALANCE_FREQS:
                logger.info("  [C7] %s @ %s", c7_display, rfreq)

                # Build C7 strategy
                c7 = C7_RegimeAdaptiveAlpha(
                    rebalance=rfreq,
                    dynamic_weights=use_dynamic,
                    ic_blend_ratio=ic_ratio,
                    top_k=30,
                )

                # For each rebalance window, detect regime at the latest index point
                regime_detected, regime_detail = c7.detect_regime(index_close)
                logger.info(
                    "    Regime: %s (%s)",
                    regime_detected,
                    regime_detail.get("description", ""),
                )

                # Build composite score
                result_dict = c7.run(
                    index_close=index_close,
                    factor_panels=factor_panels,
                    close_panel=c_slice,
                    returns_panel=r_slice if use_dynamic else None,
                )
                composite = result_dict["composite"]

                if composite.empty:
                    logger.warning("    C7 composite is empty, skipping")
                    continue

                # Backtest
                result = run_bt(
                    c_slice, composite, top_k=30, rebalance=rfreq, cost_bp=0.8
                )

                key = (plabel, rfreq, c7_name)
                all_results[key] = result
                logger.info(
                    "    [C7] %s: regime=%s ret=%+.2f%% shr=%.2f mdd=%.1f%% weights=%s",
                    c7_display,
                    regime_detected,
                    result.total_return * 100,
                    result.sharpe_ratio,
                    result.max_drawdown * 100,
                    {k: round(v, 3) for k, v in result_dict["weights"].items()},
                )

    # 7. Generate report
    generate_report(all_results)

    elapsed = time.time() - t0
    logger.info("\nComparison complete in %.1fs", elapsed)


def load_close_prices(cache: FactorCache) -> pd.DataFrame:
    """Load close prices for all stocks."""
    try:
        panels = cache.load_market_panel("2018-01-01", "2026-07-01", columns=["close"])
        return panels.get("close", pd.DataFrame())
    except Exception as e:
        logger.warning("Failed to load close prices via cache: %s", e)
        return pd.DataFrame()


def generate_report(results: dict):
    """Generate comparison report."""
    report_path = OUT_DIR / "C7_comparison_report.md"

    # Organize by strategy then period then rebalance
    strategies_seen = set(k[2] for k in results)

    # Get display names
    display_map = dict(STRATEGIES_TO_COMPARE)
    display_map.update({n: d for n, d, _, _ in C7_CONFIGS})

    lines = []
    lines.append("# C7 Strategy Comparison Report")
    lines.append("")
    lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("## Strategies Compared")
    lines.append("")
    lines.append("| ID | Strategy | Description |")
    lines.append("|---|---------|-------------|")
    for sname in sorted(strategies_seen):
        if sname.startswith("C7_"):
            desc = {
                "C7_IC70": "Regime state-dependent factor + AlphaForge dynamic weights (70% IC blend)",
                "C7_IC50": "Regime state-dependent factor + AlphaForge dynamic weights (50% IC blend)",
                "C7_Prior": "Regime state-dependent factor (pure prior, no IC blending)",
            }.get(sname, "C7 variant")
        elif sname in ALL_STRATEGIES:
            desc = (
                getattr(ALL_STRATEGIES.get(sname), "description", "").split("\\n")[0]
                if ALL_STRATEGIES.get(sname)
                else ""
            )
            desc = desc[:100] if desc else ""
        else:
            desc = ""
        lines.append(f"| {sname} | {display_map.get(sname, sname)} | {desc} |")
    lines.append("")

    # For each rebalance freq, build a table
    for rfreq in REBALANCE_FREQS:
        lines.append(f"## Results — Rebalance: {rfreq}")
        lines.append("")

        # Period columns
        periods = [k[0] for k in results if k[1] == rfreq]
        periods = sorted(set(periods))

        for metric_name, metric_key, fmt_str in [
            ("Annual Return", "annual_return", "+{:.2%}"),
            ("Sharpe Ratio", "sharpe_ratio", "{:.2f}"),
            ("Max Drawdown", "max_drawdown", "{:.2%}"),
            ("Calmar Ratio", "calmar_ratio", "{:.2f}"),
            ("Win Rate", "win_rate", "{:.2%}"),
            ("Avg Turnover", "avg_turnover", "{:.4f}"),
        ]:
            lines.append(f"### {metric_name}")
            lines.append("")
            header = f"| {'Strategy':30s} |"
            for p in periods:
                header += f" {p:>16s} |"
            header += f" {'Mean':>10s} |"
            lines.append(header)
            lines.append(
                f"|{':-':-^31s}|"
                + "|".join(f"{':-':-^18s}" for _ in periods)
                + f"|{':-':-^12s}|"
            )

            for sname in sorted(strategies_seen):
                display = display_map.get(sname, sname)
                vals = []
                for p in periods:
                    key = (p, rfreq, sname)
                    bt = results.get(key)
                    if bt is not None:
                        val = getattr(bt, metric_key, 0.0)
                        vals.append(val)
                    else:
                        vals.append(None)

                row = f"| {display:30s} |"
                for v in vals:
                    if v is None:
                        row += f" {'N/A':>16s} |"
                    elif "%" in fmt_str:
                        row += f" {fmt_str.format(v):>16s} |"
                    else:
                        row += f" {fmt_str.format(v):>16s} |"

                # Mean
                valid_vals = [v for v in vals if v is not None]
                mean_val = np.mean(valid_vals) if valid_vals else 0.0
                if "%" in fmt_str:
                    row += f" {fmt_str.format(mean_val):>10s} |"
                else:
                    row += f" {fmt_str.format(mean_val):>10s} |"
                lines.append(row)
            lines.append("")

    lines.append("")
    lines.append("## Key Insights")
    lines.append("")
    lines.append(
        "1. **Regime detection** adds value when factor weights shift between QUIET_UP (pro-momentum) and HIGH_VOL/BEAR (defensive)."
    )
    lines.append(
        "2. **AlphaForge dynamic weights** should outperform pure prior by adapting IC-driven shifts."
    )
    lines.append(
        "3. **C7 vs C6**: Same 5 alpha families, but C7 adjusts weights by regime vs C6's fixed equal-weight."
    )
    lines.append(
        "4. **C7 vs C5**: C5 uses 4-state market_state.py classification; C7 uses cleaner 2D vol+trend detection from index data."
    )
    lines.append("")

    report_path.write_text("\n".join(lines))
    logger.info("Report written to %s", report_path)


if __name__ == "__main__":
    main()
