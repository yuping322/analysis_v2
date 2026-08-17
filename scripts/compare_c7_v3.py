"""C7 v3 — Regime-Adaptive C7 Comparison with per-date regime detection and AlphaForge IC.

Uses CSI300 index for regime detection.
Compares 6 strategies:
  - EW: Equal-weight market benchmark
  - 5F_Equal: 5 alpha families equal-weight (C6 equivalent)
  - S4: S4 composite (corr+val+xa+llr)
  - C7_Adaptive: Per-date regime detection using build_adaptive_composite_from_panels()
  - C7_Adaptive_IC: Per-date regime + AlphaForge IC dynamic weights (70% blend)
  - C7_Adaptive_IC_50: Per-date regime + AlphaForge IC dynamic weights (50% blend)

Usage:
    uv run python3 scripts/compare_c7_v3.py

Output:
    data_cache/temp/research/C7_v3_comparison_report.md
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("compare_c7_v3")

from analysis_v2.ml.platform.components.strategy.c7 import (
    ALPHA_FACTORS,
    build_adaptive_composite_alphaforge,
    build_adaptive_composite_from_panels,
    compute_regime_series,
)

from analysis_v2.factors.cross_section_ops import build_composite
from analysis_v2.ml.platform.components.backtest.long_only import run_bt

# ── Paths ────────────────────────────────────────────────────────────────
BASE = Path("data_cache")
FACTOR_DIR = BASE / "factors"
MARKET_DIR = BASE / "market_data" / "daily" / "stock_daily"
INDEX_DIR = BASE / "market_data" / "daily" / "index_daily"
OUT_DIR = BASE / "temp" / "research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ────────────────────────────────────────────────────────────
FACTOR_NAMES = [
    "corr_c10_amt20",
    "dim_quality",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
]

# ── Strategy Definitions ─────────────────────────────────────────────────
BASELINE_5F = {
    "corr_c10_amt20": 0.25,
    "dim_quality": 0.25,
    "val_pb_amt_corr": 0.25,
    "xa_qvix500_mom10_amt_corr": 0.25,
}

S4_WEIGHTS = {
    "corr_c10_amt20": 0.40,
    "val_pb_amt_corr": 0.35,
    "xa_qvix500_mom10_amt_corr": 0.20,
    "llr_low_corr_amt": 0.05,
}

STRATEGIES = {
    "EW": "等权基准(EW)",
    "5F_Equal": "5因子等权",
    "S4": "S4多因子",
    "C7_Adaptive": "C7自适应(逐日regime)",
    "C7_Adaptive_IC": "C7自适应+IC动态权重(70%)",
    "C7_Adaptive_IC_50": "C7自适应+IC动态权重(50%)",
}

PERIODS = [
    ("全样本(2024-2026)", "2024-01-02", "2026-06-30"),
    ("2024H1 震荡", "2024-01-02", "2024-06-28"),
    ("2024H2 牛市启动", "2024-07-01", "2024-12-31"),
    ("2025 震荡分化", "2025-01-02", "2025-12-31"),
    ("2026H1 下跌", "2026-01-05", "2026-06-30"),
]

REBALANCE_FREQS = ["5d", "10d", "20d"]

# ── Data Loading ─────────────────────────────────────────────────────────


def load_close_panel(start: str, end: str) -> pd.DataFrame:
    """Load close prices from market-data parquet files (date=YYYY-MM-DD partitions)."""
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    records = []
    for d in sorted(MARKET_DIR.iterdir()):
        if not d.is_dir():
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
                df[["date", "symbol", "close"]].drop_duplicates(subset=["symbol"])
            )
        except Exception:
            continue
    if not records:
        logger.warning("No market data found for %s - %s", start, end)
        return pd.DataFrame()

    panel = pd.concat(records, ignore_index=True).pivot(
        index="date", columns="symbol", values="close"
    )
    panel.index = pd.to_datetime(panel.index)
    panel = panel.sort_index().ffill()
    panel = panel.dropna(how="all", axis=1)
    logger.info(
        "Close panel: %d dates x %d stocks (%s to %s)",
        len(panel),
        panel.shape[1],
        panel.index[0].date(),
        panel.index[-1].date(),
    )
    return panel


def load_index_close(index_symbol: str = "000300.SH") -> pd.Series:
    """Load benchmark index close prices for regime detection."""
    records = []
    for d in sorted(INDEX_DIR.iterdir()):
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.parquet")):
            try:
                df = pd.read_parquet(fp, columns=["index_code", "close"])
                row = df[df["index_code"] == index_symbol]
                if not row.empty:
                    dt = pd.to_datetime(d.name.replace("date=", ""))
                    records.append({"date": dt, "close": float(row["close"].iloc[0])})
                break
            except Exception:
                continue
    if not records:
        logger.warning("No %s data found", index_symbol)
        return pd.Series(dtype=float)
    s = pd.DataFrame(records).sort_values("date").set_index("date")["close"]
    logger.info(
        "Index %s: %d records (%s to %s)",
        index_symbol,
        len(s),
        s.index[0].date(),
        s.index[-1].date(),
    )
    return s


def load_factors(needed: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load factors from date-partitioned parquet files.

    Returns {factor_name: wide_panel(date x symbol)}.
    """
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    factor_set = set(needed)

    # Scan date dirs
    date_dirs = []
    for yr in range(s_dt.year, e_dt.year + 1):
        yr_dir = FACTOR_DIR / str(yr)
        if not yr_dir.is_dir():
            continue
        for d in sorted(yr_dir.iterdir()):
            if not d.is_dir():
                continue
            try:
                dt = pd.to_datetime(d.name)
                if s_dt <= dt <= e_dt:
                    date_dirs.append(d)
            except Exception:
                continue
    logger.info(
        "Scanning %d date dirs for %d factors...", len(date_dirs), len(factor_set)
    )

    rows = []
    for dd in date_dirs:
        dt = pd.to_datetime(dd.name)
        for fp in sorted(dd.glob("factors_strategy_a*.parquet")):
            try:
                import pyarrow.parquet as pq

                schema = pq.read_schema(fp)
            except Exception:
                continue
            avail = factor_set & set(schema.names)
            if not avail:
                continue
            cols = ["symbol", *list(avail)]
            try:
                df = pd.read_parquet(fp, columns=cols)
            except Exception:
                continue
            df["symbol"] = df["symbol"].astype(str).str.upper()
            for fname in avail:
                col = df[["symbol", fname]].dropna()
                for _, r in col.iterrows():
                    rows.append(
                        {
                            "date": dt,
                            "symbol": r["symbol"],
                            "factor": fname,
                            "value": r[fname],
                        }
                    )

    if not rows:
        logger.warning("No factors found for %s - %s", start, end)
        return {}

    all_df = pd.DataFrame(rows)
    panels = {}
    for fname in needed:
        sub = all_df[all_df["factor"] == fname]
        if sub.empty:
            logger.warning("  %s: no data", fname)
            continue
        p = sub.pivot(index="date", columns="symbol", values="value").sort_index()
        p.index = pd.to_datetime(p.index)
        panels[fname] = p
        logger.debug("  %s: %d dates x %d symbols", fname, len(p), p.shape[1])

    logger.info(
        "Loaded %d/%d factors: %s", len(panels), len(needed), list(panels.keys())
    )
    return panels


def compute_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Compute forward returns (T+1 returns for rank IC)."""
    ret = close.pct_change().shift(-1)
    return ret.iloc[:-1]


# ── Strategy Builders ───────────────────────────────────────────────────


def build_ew_score(panel: pd.DataFrame) -> pd.DataFrame:
    """Equal weight benchmark: flat 0.5 score for all stocks."""
    return pd.DataFrame(0.5, index=panel.index, columns=panel.columns)


def build_5f_equal_composite(factor_panels: dict, close: pd.DataFrame) -> pd.DataFrame:
    """5 alpha families equal-weight."""
    avail = {k: v for k, v in factor_panels.items() if k in BASELINE_5F}
    if not avail:
        return pd.DataFrame()
    weights = {k: 1.0 / len(avail) for k in avail}
    return build_composite(avail, weights, close)


def build_s4_composite(factor_panels: dict, close: pd.DataFrame) -> pd.DataFrame:
    """S4 multi-factor with llr_low_corr_amt."""
    avail = {k: v for k, v in factor_panels.items() if k in S4_WEIGHTS}
    if not avail:
        return pd.DataFrame()
    total = sum(S4_WEIGHTS[k] for k in avail)
    weights = {k: S4_WEIGHTS[k] / total for k in avail}
    return build_composite(avail, weights, close)


def build_c7_adaptive_composite(
    regime_series: pd.Series,
    factor_panels: dict,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """C7 adaptive: per-date regime detection + build_adaptive_composite_from_panels."""
    c7_factors = {
        k: v
        for k, v in factor_panels.items()
        if k in ALPHA_FACTORS and k != "c7_reversal"
    }
    if len(c7_factors) < 3:
        logger.warning(
            "C7_Adaptive: only %d factors available, skipping", len(c7_factors)
        )
        return pd.DataFrame()
    return build_adaptive_composite_from_panels(
        regime_series=regime_series,
        factor_panels=c7_factors,
        close_panel=close,
    )


def build_c7_ic_composite(
    regime_series: pd.Series,
    factor_panels: dict,
    returns: pd.DataFrame,
    close: pd.DataFrame,
    ic_blend: float = 0.70,
) -> pd.DataFrame:
    """C7 adaptive with AlphaForge IC dynamic weights."""
    c7_factors = {
        k: v
        for k, v in factor_panels.items()
        if k in ALPHA_FACTORS and k != "c7_reversal"
    }
    if len(c7_factors) < 3:
        logger.warning(
            "C7_Adaptive_IC: only %d factors available, skipping", len(c7_factors)
        )
        return pd.DataFrame()
    return build_adaptive_composite_alphaforge(
        regime_series=regime_series,
        factor_panels=c7_factors,
        returns_panel=returns,
        close_panel=close,
        ic_blend_ratio=ic_blend,
    )


# ── Main Comparison ─────────────────────────────────────────────────────


def main():
    t0 = time.time()

    # ── 1. Load data ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Loading data...")

    close = load_close_panel("2023-10-01", "2026-06-30")
    if close.empty:
        logger.error("Failed to load close panel")
        return

    index_close = load_index_close()
    if index_close.empty:
        logger.error("Failed to load index data")
        return

    # Cache the full index close globally for report generation
    global _cached_index
    _cached_index = index_close

    all_start = min(s for _, s, _ in PERIODS)
    all_end = max(e for _, _, e in PERIODS)

    logger.info("Loading factors: %s", FACTOR_NAMES)
    factor_panels = load_factors(FACTOR_NAMES, all_start, all_end)
    if not factor_panels:
        logger.error("Failed to load any factors")
        return

    # Compute returns for IC calculation
    returns = compute_returns(close)
    logger.info(
        "Returns computed: %d dates x %d stocks", len(returns), returns.shape[1]
    )

    logger.info("Data loading complete in %.1fs", time.time() - t0)

    # ── 2. Run all strategies ────────────────────────────────────────
    all_results: dict = {}

    for plabel, pstart, pend in PERIODS:
        logger.info("\n%s", "=" * 60)
        logger.info("Period: %s (%s → %s)", plabel, pstart, pend)
        logger.info("%s", "=" * 60)

        c_slice = close.loc[pstart:pend].copy()
        c_slice = c_slice.dropna(how="all", axis=1).dropna(how="all", axis=0)
        if c_slice.empty or len(c_slice) < 5:
            logger.warning("  No close data for %s, skipping", plabel)
            continue

        r_slice = (
            returns.loc[pstart:pend]
            if not returns.empty and pstart in returns.index and pend in returns.index
            else returns.loc[pstart:pend]
            if not returns.empty
            else pd.DataFrame()
        )

        # Compute per-date regime series
        regime_dates = c_slice.index
        rs = compute_regime_series(index_close, regime_dates)
        regime_counts = rs.value_counts()
        logger.info("  Regime: %s", {k: int(v) for k, v in regime_counts.items()})

        # Build C7 composites once per period
        c7_adaptive = build_c7_adaptive_composite(rs, factor_panels, c_slice)
        c7_adaptive_ic = build_c7_ic_composite(
            rs, factor_panels, r_slice, c_slice, 0.70
        )
        c7_adaptive_ic_50 = build_c7_ic_composite(
            rs, factor_panels, r_slice, c_slice, 0.50
        )

        for rfreq in REBALANCE_FREQS:
            logger.info("  Rebalance: %s", rfreq)

            # EW benchmark
            ew_score = build_ew_score(c_slice)
            result = run_bt(c_slice, ew_score, top_k=30, rebalance=rfreq, cost_bp=0.8)
            all_results[(plabel, rfreq, "EW")] = result
            logger.info(
                "    EW: ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                result.total_return * 100,
                result.sharpe_ratio,
                result.max_drawdown * 100,
            )

            # 5F Equal
            f5 = build_5f_equal_composite(factor_panels, c_slice)
            if not f5.empty:
                result = run_bt(c_slice, f5, top_k=30, rebalance=rfreq, cost_bp=0.8)
                all_results[(plabel, rfreq, "5F_Equal")] = result
                logger.info(
                    "    5F_Equal: ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                    result.total_return * 100,
                    result.sharpe_ratio,
                    result.max_drawdown * 100,
                )

            # S4
            s4 = build_s4_composite(factor_panels, c_slice)
            if not s4.empty:
                result = run_bt(c_slice, s4, top_k=30, rebalance=rfreq, cost_bp=0.8)
                all_results[(plabel, rfreq, "S4")] = result
                logger.info(
                    "    S4: ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                    result.total_return * 100,
                    result.sharpe_ratio,
                    result.max_drawdown * 100,
                )

            # C7_Adaptive
            if not c7_adaptive.empty:
                result = run_bt(
                    c_slice, c7_adaptive, top_k=30, rebalance=rfreq, cost_bp=0.8
                )
                all_results[(plabel, rfreq, "C7_Adaptive")] = result
                logger.info(
                    "    C7_Adaptive: ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                    result.total_return * 100,
                    result.sharpe_ratio,
                    result.max_drawdown * 100,
                )

            # C7_Adaptive_IC
            if not c7_adaptive_ic.empty:
                result = run_bt(
                    c_slice, c7_adaptive_ic, top_k=30, rebalance=rfreq, cost_bp=0.8
                )
                all_results[(plabel, rfreq, "C7_Adaptive_IC")] = result
                logger.info(
                    "    C7_Adaptive_IC(70%%): ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                    result.total_return * 100,
                    result.sharpe_ratio,
                    result.max_drawdown * 100,
                )

            # C7_Adaptive_IC_50
            if not c7_adaptive_ic_50.empty:
                result = run_bt(
                    c_slice, c7_adaptive_ic_50, top_k=30, rebalance=rfreq, cost_bp=0.8
                )
                all_results[(plabel, rfreq, "C7_Adaptive_IC_50")] = result
                logger.info(
                    "    C7_Adaptive_IC(50%%): ret=%+.2f%% shr=%.2f mdd=%.1f%%",
                    result.total_return * 100,
                    result.sharpe_ratio,
                    result.max_drawdown * 100,
                )

    # ── 3. Generate report ───────────────────────────────────────────
    generate_report(all_results)

    elapsed = time.time() - t0
    logger.info("\nComparison complete in %.1fs", elapsed)


# Cache for report
_cached_index = None


def _regime_dist_for(plabel: str, pstart: str, pend: str) -> dict:
    """Compute regime distribution for a period (used in report)."""
    global _cached_index
    if _cached_index is None or _cached_index.empty:
        return {}
    regime_dates = pd.bdate_range(pstart, pend)
    regime_dates = regime_dates[regime_dates <= _cached_index.index[-1]]
    if len(regime_dates) == 0:
        return {}
    rs = compute_regime_series(_cached_index, regime_dates)
    return {k: int(v) for k, v in rs.value_counts().items()}


# ── Report Generation ───────────────────────────────────────────────────


def generate_report(results: dict):
    """Generate Markdown comparison report."""
    report_path = OUT_DIR / "C7_v3_comparison_report.md"

    strategies_seen = sorted(set(k[2] for k in results))

    lines = []
    lines.append("# C7 v3 — Regime-Adaptive Comparison Report")
    lines.append("")
    lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append(
        f"Backtest: top-k=30, cost_bp=0.8, rebalance frequencies: {', '.join(REBALANCE_FREQS)}"
    )
    lines.append("")
    lines.append("## Strategies Compared")
    lines.append("")
    lines.append("| Strategy | Description |")
    lines.append("|----------|-------------|")
    for sname in strategies_seen:
        desc = STRATEGIES.get(sname, "")
        lines.append(f"| {sname} | {desc} |")
    lines.append("")
    lines.append("| Period | Date Range |")
    lines.append("|--------|------------|")
    for plabel, pstart, pend in PERIODS:
        lines.append(f"| {plabel} | {pstart} → {pend} |")
    lines.append("")

    # ── Regime distribution ──
    lines.append("## Regime Distribution per Period")
    lines.append("")
    lines.append("| Period | QUIET_NORMAL | QUIET_UP | HIGH_VOL | BEAR |")
    lines.append("|--------|-------------|----------|----------|------|")
    for plabel, pstart, pend in PERIODS:
        rd = _regime_dist_for(plabel, pstart, pend)
        lines.append(
            f"| {plabel} | {rd.get('QUIET_NORMAL', 0):>5d} | {rd.get('QUIET_UP', 0):>5d} | {rd.get('HIGH_VOL', 0):>5d} | {rd.get('BEAR', 0):>5d} |"
        )
    lines.append("")

    # ── Results per rebalance frequency ──
    for rfreq in REBALANCE_FREQS:
        lines.append(f"## Rebalance: {rfreq}")
        lines.append("")

        periods = sorted(set(k[0] for k in results if k[1] == rfreq))

        for mlabel, mkey, mfmt in [
            ("Annual Return", "annual_return", "+{:.2%}"),
            ("Sharpe Ratio", "sharpe_ratio", "{:.2f}"),
            ("Max Drawdown", "max_drawdown", "{:.2%}"),
            ("Calmar Ratio", "calmar_ratio", "{:.2f}"),
        ]:
            lines.append(f"### {mlabel}")
            lines.append("")

            width = 18
            hdr = f"| {'Strategy':<30s} |"
            for p in periods:
                hdr += f" {p:>{width}s} |"
            hdr += f" {'Mean':>10s} |"
            lines.append(hdr)
            sep = (
                "|"
                + "-" * 31
                + "|"
                + "|".join("-" * (width + 2) for _ in periods)
                + "|"
                + "-" * 12
                + "|"
            )
            lines.append(sep)

            for sname in strategies_seen:
                vals = []
                for p in periods:
                    bt = results.get((p, rfreq, sname))
                    vals.append(getattr(bt, mkey, None) if bt is not None else None)

                row = f"| {STRATEGIES.get(sname, sname):<30s} |"
                for v in vals:
                    if v is None:
                        row += f" {'N/A':>{width}s} |"
                    else:
                        row += f" {mfmt.format(v):>{width}s} |"

                num_vals = [v for v in vals if v is not None]
                if num_vals:
                    if "%" in mfmt:
                        row += f" {mfmt.format(np.mean(num_vals)):>10s} |"
                    else:
                        row += f" {mfmt.format(np.mean(num_vals)):>10s} |"
                else:
                    row += f" {'N/A':>10s} |"
                lines.append(row)
            lines.append("")

    # ── Best per (period, rebalance) ──
    lines.append("## Best Strategy per (Period, Rebalance)")
    lines.append("")
    for rfreq in REBALANCE_FREQS:
        periods = sorted(set(k[0] for k in results if k[1] == rfreq))
        lines.append(f"### Rebalance: {rfreq}")
        lines.append("")
        lines.append("| Period | Best Strategy | Sharpe | Return | MDD |")
        lines.append("|--------|---------------|--------|--------|-----|")
        for p in periods:
            best_name, best_sharpe = None, -999
            best_ret, best_mdd = None, None
            for sname in strategies_seen:
                bt = results.get((p, rfreq, sname))
                if bt is not None and bt.sharpe_ratio > best_sharpe:
                    best_name = sname
                    best_sharpe = bt.sharpe_ratio
                    best_ret = bt.total_return
                    best_mdd = bt.max_drawdown
            if best_name:
                lines.append(
                    f"| {p} | {STRATEGIES.get(best_name, best_name)} | {best_sharpe:.2f} | {best_ret * 100:+.2f}% | {best_mdd * 100:.1f}% |"
                )
        lines.append("")

    # ── IC blend comparison ──
    lines.append("## AlphaForge IC Blend Comparison")
    lines.append("")
    lines.append(
        "Compares C7_Adaptive (no IC), C7_Adaptive_IC (70% blend), and C7_Adaptive_IC_50 (50% blend)."
    )
    lines.append("")
    for rfreq in REBALANCE_FREQS:
        periods = sorted(set(k[0] for k in results if k[1] == rfreq))
        lines.append(f"### Rebalance: {rfreq} — Sharpe Comparison")
        lines.append("")
        lines.append(
            "| Period | C7_Adaptive | C7_Adaptive_IC(70%) | C7_Adaptive_IC_50(50%) | Best |"
        )
        lines.append(
            "|--------|-------------|---------------------|------------------------|------|"
        )
        for p in periods:
            s_none = results.get((p, rfreq, "C7_Adaptive"))
            s_ic70 = results.get((p, rfreq, "C7_Adaptive_IC"))
            s_ic50 = results.get((p, rfreq, "C7_Adaptive_IC_50"))
            v_none = f"{s_none.sharpe_ratio:.2f}" if s_none else "N/A"
            v_ic70 = f"{s_ic70.sharpe_ratio:.2f}" if s_ic70 else "N/A"
            v_ic50 = f"{s_ic50.sharpe_ratio:.2f}" if s_ic50 else "N/A"
            # Determine best
            vals = (
                [(v, "C7_Adaptive") for v in [s_none] if v]
                + [(v, "IC(70%)") for v in [s_ic70] if v]
                + [(v, "IC(50%)") for v in [s_ic50] if v]
            )
            if vals:
                best = max(vals, key=lambda x: x[0].sharpe_ratio)[1]
            else:
                best = "—"
            lines.append(f"| {p} | {v_none} | {v_ic70} | {v_ic50} | {best} |")
        lines.append("")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Report saved: %s", report_path.resolve())


if __name__ == "__main__":
    main()
