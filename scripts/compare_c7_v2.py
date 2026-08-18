"""C7 Strategy Comparison v2 — Regime Adaptive Multi-Family Alpha vs baselines.

Loads factors directly from parquet for efficiency, computes reversal from close,
runs C7 (3 configs) against equal-weight baseline and S4 composite.

Usage:
    uv run python3 scripts/compare_c7_v2.py

Output:
    data_cache/temp/research/C7_v2_comparison_report.md
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("compare_c7_v2")

from analysis_v2.ml.platform.components.strategy.c7 import (
    C7_RegimeAdaptiveAlpha,
    compute_reversal_from_close,
)

from analysis_v2.factors.cross_section_ops import build_composite
from analysis_v2.ml.platform.components.backtest.long_only import run_bt

# Paths
BASE = Path("data_cache")
FACTOR_DIR = BASE / "factors"
MARKET_DIR = BASE / "market_data" / "daily" / "stock_daily"
INDEX_DIR = BASE / "market_data" / "daily" / "index_daily"
OUT_DIR = BASE / "temp" / "research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -- Strategy Definitions ------------------------------------------------

# C7 uses its own engine. For the "equal-weight baseline" we build
# a composite with the same 5 families but equal weights.
BASELINE_5F_WEIGHTS = {
    "corr_c10_amt20": 0.20,
    "dim_quality": 0.20,
    "val_pb_amt_corr": 0.20,
    "xa_qvix500_mom10_amt_corr": 0.20,
    "c7_reversal": 0.20,
}

S4_WEIGHTS = {
    "corr_c10_amt20": 0.40,
    "val_pb_amt_corr": 0.35,
    "xa_qvix500_mom10_amt_corr": 0.20,
    "llr_low_corr_amt": 0.05,
}

# C7 configs to test
C7_CONFIGS = [
    ("C7_IC70", "C7自适应Alpha (IC动态权重70%)", True, 0.70),
    ("C7_Prior", "C7自适应Alpha (纯状态先验)", False, 0.0),
    ("C7_IC50", "C7自适应Alpha (IC动态权重50%)", True, 0.50),
]

STRATEGY_DISPLAY = {
    "EW_Benchmark": "等权基准",
    "Baseline_5F_Equal": "5因子等权(C6等效)",
    "S4_Composite": "S4多因子",
    "C7_IC70": "C7-IC70(动态70%)",
    "C7_Prior": "C7-纯先验",
    "C7_IC50": "C7-IC50(动态50%)",
}

PERIODS = [
    ("全样本(2024-2026)", "2024-01-02", "2026-06-30"),
    ("2024年", "2024-01-02", "2024-12-31"),
    ("2025年", "2025-01-02", "2025-12-31"),
    ("2026H1", "2026-01-05", "2026-06-30"),
]

REBALANCE_FREQS = ["5d", "10d", "20d"]


# === Data Loading =======================================================


def _scan_date_dirs(
    base_dir: Path, s_dt: pd.Timestamp, e_dt: pd.Timestamp
) -> list[Path]:
    """Scan date-partitioned directories."""
    dirs = []
    for yr in range(s_dt.year, e_dt.year + 1):
        yr_dir = base_dir / str(yr)
        if not yr_dir.is_dir():
            continue
        for subdir in sorted(yr_dir.iterdir()):
            if not subdir.is_dir():
                continue
            try:
                dt = pd.to_datetime(subdir.name)
                if s_dt <= dt <= e_dt:
                    dirs.append(subdir)
            except Exception:
                continue
    return dirs


def load_close_panel(start: str, end: str) -> pd.DataFrame:
    """Load close prices from market-data parquet files (hive partitions)."""
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    records = []
    for d in sorted(MARKET_DIR.iterdir()):
        if not d.is_dir() or not d.name.startswith("date="):
            continue
        try:
            dt = pd.to_datetime(d.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        parq = next(d.glob("*.parquet"), None)
        if parq is None:
            continue
        try:
            df = pd.read_parquet(parq, columns=["symbol", "close"])
            df["date"] = dt
            records.append(
                df.drop_duplicates(subset=["symbol"])[["date", "symbol", "close"]]
            )
        except Exception:
            continue
    if not records:
        logger.warning("No market data found for %s - %s", start, end)
        return pd.DataFrame()
    all_mkt = pd.concat(records, ignore_index=True)
    panel = all_mkt.pivot(index="date", columns="symbol", values="close")
    logger.info(
        "Loaded close panel: %d dates x %d stocks", len(panel), len(panel.columns)
    )
    return panel


def load_index_close(index_symbol: str = "000852.SH") -> pd.Series:
    """Load benchmark index (CSI800) close prices for regime detection."""
    records = []
    if not INDEX_DIR.is_dir():
        logger.warning("Index data not found at %s", INDEX_DIR)
        return pd.Series(dtype=float)
    for d in sorted(INDEX_DIR.iterdir()):
        if not d.is_dir() or not d.name.startswith("date="):
            continue
        for fp in d.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["index_code", "close"])
                mask = df["index_code"] == index_symbol
                if mask.any():
                    close_val = float(df.loc[mask, "close"].iloc[0])
                    records.append(
                        {
                            "date": pd.to_datetime(d.name.replace("date=", "")),
                            "close": close_val,
                        }
                    )
                break
            except Exception:
                continue
    if not records:
        logger.warning("No %s index data found", index_symbol)
        return pd.Series(dtype=float)
    result = pd.DataFrame(records).sort_values("date").set_index("date")["close"]
    logger.info("Loaded %s index: %d records", index_symbol, len(result))
    return result


def load_factors(needed: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load factors from date-partitioned parquet files.

    Scans date dirs once, reads only parquet files with needed columns.
    Returns {factor_name: wide_panel(date x symbol)}.
    """
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    factor_set = set(needed)
    date_dirs = _scan_date_dirs(FACTOR_DIR, s_dt, e_dt)
    logger.debug(
        "Scanning %d date dirs for %d factors", len(date_dirs), len(factor_set)
    )

    raw_dfs = []
    for dd in date_dirs:
        dt = pd.to_datetime(dd.name)
        for fp in sorted(dd.glob("factors_*.parquet")):
            try:
                schema = pq.read_schema(fp)
            except Exception:
                continue
            avail = factor_set & set(schema.names)
            if not avail:
                continue
            cols = ["symbol", *sorted(avail)]
            try:
                df = pd.read_parquet(fp, columns=cols)
            except Exception:
                continue
            df["symbol"] = df["symbol"].str.upper()
            melted = df.melt(
                id_vars=["symbol"],
                value_vars=list(avail),
                var_name="factor",
                value_name="value",
            )
            melted = melted.dropna(subset=["value"])
            melted["date"] = dt
            raw_dfs.append(melted)

    if not raw_dfs:
        logger.warning("No factor data found for %s - %s", start, end)
        return {}

    all_df = pd.concat(raw_dfs, ignore_index=True)
    panels: dict[str, pd.DataFrame] = {}
    for fname in needed:
        sub = all_df[all_df["factor"] == fname]
        if sub.empty:
            logger.warning("Factor '%s' has no data", fname)
            continue
        panel = sub.pivot(index="date", columns="symbol", values="value")
        panels[fname] = panel
        logger.debug(
            "Loaded '%s': %d dates x %d symbols", fname, len(panel), len(panel.columns)
        )

    logger.info("Loaded %d/%d factors", len(panels), len(needed))
    return panels


# === Main ===============================================================


def main():
    t0 = time.time()

    logger.info("=" * 60)
    logger.info("Loading market data...")
    close_all = load_close_panel("2024-01-01", "2026-07-01")
    if close_all.empty:
        logger.error("Failed to load close prices. Aborting.")
        return

    returns_all = close_all.pct_change(fill_method=None)

    logger.info("Loading CSI800 index for regime detection...")
    index_close = load_index_close()

    needed_factors = list(
        {
            "corr_c10_amt20",
            "dim_quality",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "llr_low_corr_amt",
        }
    )
    logger.info("Loading %d factors...", len(needed_factors))
    factor_panels = load_factors(needed_factors, "2024-01-01", "2026-07-01")

    reversal_panel = compute_reversal_from_close(close_all)
    logger.info(
        "Computed reversal factor: %d dates x %d stocks",
        len(reversal_panel),
        len(reversal_panel.columns),
    )

    if not factor_panels:
        logger.error("No factors loaded. Aborting.")
        return

    # Run backtests
    all_results: dict[tuple[str, str, str], object] = {}

    for plabel, pstart, pend in PERIODS:
        logger.info("\n%s", "=" * 60)
        logger.info("Period: %s (%s -> %s)", plabel, pstart, pend)
        logger.info("%s", "=" * 60)

        c_slice = close_all.loc[pstart:pend].copy()
        r_slice = returns_all.loc[pstart:pend].copy()
        rev_slice = reversal_panel.loc[pstart:pend].copy()

        factor_slice = {}
        for fname, panel in factor_panels.items():
            overlap = panel.index.intersection(c_slice.index)
            if not overlap.empty:
                factor_slice[fname] = panel.loc[overlap]

        if c_slice.empty:
            logger.warning("No close data for %s, skipping", plabel)
            continue

        for rfreq in REBALANCE_FREQS:
            logger.info("  -- Rebalance: %s --", rfreq)

            # EW benchmark
            ew_factor = pd.DataFrame(0.5, index=c_slice.index, columns=c_slice.columns)
            bt_ew = run_bt(c_slice, ew_factor, rebalance=rfreq)
            all_results[(plabel, rfreq, "EW_Benchmark")] = bt_ew
            logger.info(
                "  EW:  ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                bt_ew.annual_return * 100,
                bt_ew.sharpe_ratio,
                bt_ew.max_drawdown * 100,
            )

            # 5F Equal (C6 equivalent - same 5 families)
            five_factors = dict(factor_slice)
            five_factors["c7_reversal"] = rev_slice
            avail_w = {
                k: v for k, v in BASELINE_5F_WEIGHTS.items() if k in five_factors
            }
            comp_5f = (
                build_composite(five_factors, avail_w, c_slice)
                if avail_w
                else pd.DataFrame(0.5, index=c_slice.index, columns=c_slice.columns)
            )
            bt_5f = run_bt(c_slice, comp_5f, rebalance=rfreq)
            all_results[(plabel, rfreq, "Baseline_5F_Equal")] = bt_5f
            logger.info(
                "  5F:  ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                bt_5f.annual_return * 100,
                bt_5f.sharpe_ratio,
                bt_5f.max_drawdown * 100,
            )

            # S4 Composite
            s4_w = {k: v for k, v in S4_WEIGHTS.items() if k in factor_slice}
            if s4_w:
                comp_s4 = build_composite(factor_slice, s4_w, c_slice)
            else:
                comp_s4 = pd.DataFrame(
                    0.5, index=c_slice.index, columns=c_slice.columns
                )
            bt_s4 = run_bt(c_slice, comp_s4, rebalance=rfreq)
            all_results[(plabel, rfreq, "S4_Composite")] = bt_s4
            logger.info(
                "  S4:  ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                bt_s4.annual_return * 100,
                bt_s4.sharpe_ratio,
                bt_s4.max_drawdown * 100,
            )

            # C7 variants
            for c7_name, c7_display, use_dynamic, ic_ratio in C7_CONFIGS:
                c7 = C7_RegimeAdaptiveAlpha(
                    rebalance=rfreq,
                    top_k=30,
                    dynamic_weights=use_dynamic,
                    ic_blend_ratio=ic_ratio,
                )
                result = c7.run(
                    index_close=index_close,
                    factor_panels=factor_slice,
                    close_panel=c_slice,
                    returns_panel=r_slice if use_dynamic else None,
                    reversal_panel=rev_slice,
                )
                composite = result["composite"]
                if composite.empty:
                    logger.warning("  C7 %s: composite empty, skipping", c7_name)
                    continue
                bt_c7 = run_bt(c_slice, composite, rebalance=rfreq)
                all_results[(plabel, rfreq, c7_name)] = bt_c7
                logger.info(
                    "  %s: regime=%s ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                    c7_display,
                    result.get("regime", "?"),
                    bt_c7.annual_return * 100,
                    bt_c7.sharpe_ratio,
                    bt_c7.max_drawdown * 100,
                )

    # Generate report
    generate_report(all_results)

    elapsed = time.time() - t0
    logger.info("\nComparison complete in %.1fs", elapsed)
    logger.info("Report: %s", OUT_DIR / "C7_v2_comparison_report.md")


def generate_report(results: dict[tuple[str, str, str], object]):
    report_path = OUT_DIR / "C7_v2_comparison_report.md"
    strategies_seen = sorted(set(k[2] for k in results))
    periods = sorted(set(k[0] for k in results))

    lines = []
    lines.append("# C7 Strategy Comparison Report v2")
    lines.append("")
    lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("## Strategy Description")
    lines.append("")
    lines.append("| ID | Description |")
    lines.append("|---|-------------|")
    lines.append(
        "| C7-IC70 | Regime状态检测 + AlphaForge动态权重(70% trailing IC + 30% priors) |"
    )
    lines.append("| C7-Prior | 纯Regime先验权重, 无IC动态加权 |")
    lines.append("| C7-IC50 | Regime + AlphaForge(50% IC + 50% priors) |")
    lines.append("| 5F等权 | 相同5 alpha家族等权组合, 验证Regime权重是否增值 |")
    lines.append("| S4 | Corr(40%)+Val(35%)+Xa(20%)+LLR(5%) |")
    lines.append("| EW | 全市场等权持仓 |")
    lines.append("")
    lines.append("### 5 Alpha Families")
    lines.append("")
    lines.append("1. **Low-Vol/Stability**: corr_c10_amt20")
    lines.append("2. **Quality**: dim_quality")
    lines.append("3. **Value**: val_pb_amt_corr")
    lines.append("4. **Momentum**: xa_qvix500_mom10_amt_corr")
    lines.append("5. **Reversal**: c7_reversal (computed: -1 x 5d return)")
    lines.append("")
    lines.append("---")
    lines.append("")

    for rfreq in REBALANCE_FREQS:
        lines.append(f"## Rebalance: {rfreq}")
        lines.append("")

        for mname, mkey, mfmt in [
            ("Annual Return", "annual_return", "+{:.2%}"),
            ("Sharpe Ratio", "sharpe_ratio", "{:.2f}"),
            ("Max Drawdown", "max_drawdown", "{:.2%}"),
            ("Calmar Ratio", "calmar_ratio", "{:.2f}"),
            ("Win Rate", "win_rate", "{:.2%}"),
        ]:
            lines.append(f"### {mname}")
            lines.append("")
            header = f"| {'Strategy':25s} |"
            for p in periods:
                header += f" {p:^12s} |"
            header += f" {'Mean':>8s} |"
            lines.append(header)
            sep = (
                f"|{':-':-^26s}|"
                + "|".join(f"{':-':-^14s}" for _ in periods)
                + f"|{':-':-^10s}|"
            )
            lines.append(sep)

            for sname in strategies_seen:
                display = STRATEGY_DISPLAY.get(sname, sname)
                vals = [
                    getattr(results.get((p, rfreq, sname)), mkey, None) for p in periods
                ]
                row = f"| {display:25s} |"
                for v in vals:
                    if v is None:
                        row += f" {'N/A':>12s} |"
                    elif "%" in mfmt:
                        row += f" {mfmt.format(v):>12s} |"
                    else:
                        row += f" {mfmt.format(v):>12s} |"
                valid = [v for v in vals if v is not None]
                mean_v = np.mean(valid) if valid else 0.0
                if "%" in mfmt:
                    row += f" {mfmt.format(mean_v):>8s} |"
                else:
                    row += f" {mean_v:>8.2f} |"
                lines.append(row)
            lines.append("")

    lines.append("")
    lines.append("## Key Insights")
    lines.append("")
    lines.append(
        "1. **C7 vs 5F等权**: Direct test of regime-aware weighting vs equal-weight for same 5 families."
    )
    lines.append(
        "2. **C7-IC70 vs C7-Prior**: Tests dynamic IC blending vs pure prior weights."
    )
    lines.append(
        "3. **Academic foundation**: All 5 families have 30+ year history across 30+ global markets."
    )
    lines.append(
        "4. **Reversal factor computed**: Short-term reversal from close prices (no look-ahead)."
    )
    lines.append(
        "5. **Data period**: 2024-01 to 2026-06 (factors available for all 5 families)."
    )
    lines.append("")

    report_path.write_text("\n".join(lines))
    logger.info("Report written to %s", report_path)


if __name__ == "__main__":
    main()
