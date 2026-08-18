#!/usr/bin/env python3
"""
eval_news_sentiment.py - News sentiment factor IC evaluation.

Self-contained evaluation script that:
  1. Fetches scrd_* sentiment data from akshare for hs300 stocks
  2. Builds date x symbol sentiment panel using SentimentScorer
  3. Loads close prices from merged parquet for forward returns
  4. Runs cross-sectional IC evaluation (Spearman rank)
  5. Outputs report to docs/research/news_sentiment_ic_report.md

Three factors evaluated:
  - daily_sentiment: composite sentiment score
  - sentiment_5d_ma: 5-day moving average of daily_sentiment
  - sentiment_5d_change: 5d MA minus 20d MA trend

IS: earliest 70% of available sentiment dates
OOS: latest 30% of available sentiment dates
Horizons: 5d, 20d
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.data_pipeline import (
    DATA_DIR,
    fetch_all_sentiment,
    load_pool_codes,
    qg_to_bare,
)
from analysis_v2.sentiment_scorer import SentimentScorer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval_news")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PANEL_CACHE = (
    PROJECT_ROOT / "data_cache" / "sentiment" / "hs300_sentiment_panel.parquet"
)
MERGED_PARQUET = DATA_DIR / "tushare_merged" / "hs300_merged.parquet"


# ── Step 1: Build sentiment panel ──


def build_sentiment_panel_from_scratch(cache: bool = True) -> pd.DataFrame:
    """Build date x symbol sentiment panel from akshare scrd data.

    Caches the result to data_cache/sentiment/ for reuse.
    """
    if cache and PANEL_CACHE.exists():
        logger.info(f"Loading cached panel from {PANEL_CACHE}")
        panel = pd.read_parquet(PANEL_CACHE)
        panel["trade_date"] = pd.to_datetime(panel["trade_date"])
        return panel.set_index(["trade_date", "stock_code"]).sort_index()

    # Check raw sentiment cache to skip re-fetch
    raw_cache = PANEL_CACHE.parent / "hs300_sentiment_raw.parquet"
    sentiment_df = None
    if raw_cache.exists():
        logger.info(f"Loading cached raw sentiment from {raw_cache}")
        sentiment_df = pd.read_parquet(raw_cache)
        sentiment_df["trade_date"] = pd.to_datetime(sentiment_df["trade_date"])

    if sentiment_df is None or sentiment_df.empty:
        logger.info("Fetching scrd data for hs300 stocks...")
        codes = load_pool_codes("hs300")
        bare_codes = [qg_to_bare(c) for c in codes]

        sentiment_df = fetch_all_sentiment(bare_codes)
        if sentiment_df.empty:
            msg = "No sentiment data fetched"
            raise RuntimeError(msg)

    logger.info(
        f"Fetched {len(sentiment_df):,} rows, {sentiment_df['stock_code'].nunique()} stocks, "
        f"{sentiment_df['trade_date'].nunique()} dates"
    )

    # Cache raw sentiment data for faster re-runs
    raw_cache = PANEL_CACHE.parent / "hs300_sentiment_raw.parquet"
    if cache:
        sentiment_df.to_parquet(raw_cache, index=False)

    # Build panel using SentimentScorer
    scorer = SentimentScorer()
    df = sentiment_df.set_index(["stock_code", "trade_date"]).sort_index()
    # Swap to (trade_date, stock_code) for SentimentScorer
    df = df.reset_index().set_index(["trade_date", "stock_code"]).sort_index()

    # Compute daily_sentiment (composite z-score)
    daily_sent = scorer.compute(df)

    panel = pd.DataFrame(index=daily_sent.index)
    panel["daily_sentiment"] = daily_sent

    # Compute derived signals: 5d MA and 5d change (per stock)
    panel = panel.reset_index()  # columns: trade_date, stock_code, daily_sentiment
    panel = panel.sort_values(["stock_code", "trade_date"])

    # 5d MA per stock
    panel["sentiment_5d_ma"] = (
        panel.groupby("stock_code")["daily_sentiment"]
        .rolling(5, min_periods=2)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # 5d change per stock
    panel["sentiment_5d_change"] = (
        panel.groupby("stock_code")["daily_sentiment"].diff(5).fillna(0.0)
    )

    # Fill remaining NaN
    panel["sentiment_5d_ma"] = panel["sentiment_5d_ma"].fillna(0.0)
    panel["sentiment_5d_change"] = panel["sentiment_5d_change"].fillna(0.0)

    panel = panel.set_index(["trade_date", "stock_code"]).sort_index()

    if cache:
        PANEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
        panel_save = panel.reset_index()
        panel_save.to_parquet(PANEL_CACHE, index=False)
        logger.info(f"Cached panel to {PANEL_CACHE}")

    logger.info(
        f"Panel built: {panel.shape[0]:,} rows, "
        f"{panel.index.get_level_values('trade_date').nunique()} dates, "
        f"{panel.index.get_level_values('stock_code').nunique()} stocks"
    )
    return panel


# ── Step 2: Load forward returns ──


def build_return_panel(horizons: list[int] = [5, 20]) -> pd.DataFrame:
    """Build date x symbol forward return panel from merged parquet.

    For each stock, computes forward returns at specified horizons.
    """
    if not MERGED_PARQUET.exists():
        raise FileNotFoundError(f"Merged parquet not found: {MERGED_PARQUET}")

    logger.info(f"Loading returns from {MERGED_PARQUET}...")
    df = pd.read_parquet(MERGED_PARQUET, columns=["stock_code", "trade_date", "close"])
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.dropna(subset=["close"])

    # Drop duplicate (stock_code, trade_date) rows (merged parquet can accumulate
    # duplicates from repeated pipeline runs).
    dup_count = df.duplicated(subset=["stock_code", "trade_date"]).sum()
    if dup_count > 0:
        logger.warning(
            f"Dropping {dup_count:,} duplicate (stock_code, trade_date) rows from merged parquet"
        )
        df = df.drop_duplicates(subset=["stock_code", "trade_date"])

    df = df.set_index(["stock_code", "trade_date"]).sort_index()

    # Defensive: remove any remaining duplicate index entries
    if df.index.duplicated().any():
        df = df[~df.index.duplicated(keep="first")]

    # Compute forward returns per stock
    result = df[["close"]].copy()
    for h in horizons:
        fwd_col = f"fwd_ret_{h}d"
        result[fwd_col] = df.groupby("stock_code")["close"].pct_change(h).shift(-h)

    result = (
        result.drop(columns=["close"])
        .reset_index()
        .set_index(["trade_date", "stock_code"])
        .sort_index()
    )

    logger.info(f"Return panel: {result.shape[0]:,} rows")
    return result


# ── Step 3: Cross-sectional IC ──


def cross_sectional_ic(
    factor_values: pd.Series,
    forward_returns: pd.Series,
) -> dict:
    """Compute cross-sectional Spearman IC for a single date.

    Returns dict with ic, n_stocks, date.
    """
    # Align by intersection of indices
    common_stocks = factor_values.index.intersection(forward_returns.index)
    if len(common_stocks) < 10:
        return {"ic": np.nan, "p_value": np.nan, "n": len(common_stocks)}

    # Defensive: remove duplicate index entries from both series before aligning
    fv = factor_values[~factor_values.index.duplicated(keep="first")]
    fr = forward_returns[~forward_returns.index.duplicated(keep="first")]

    # Recompute intersection with de-duped indices
    common_stocks = fv.index.intersection(fr.index)
    if len(common_stocks) < 10:
        return {"ic": np.nan, "p_value": np.nan, "n": len(common_stocks)}

    x = fv.loc[common_stocks].astype(float).values
    y = fr.loc[common_stocks].astype(float).values

    # Remove NaN
    valid = ~(np.isnan(x) | np.isnan(y))
    if valid.sum() < 10:
        return {"ic": np.nan, "n": int(valid.sum())}

    x = x[valid]
    y = y[valid]

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"ic": np.nan, "n": len(x)}

    rho, pval = stats.spearmanr(x, y, nan_policy="omit")
    return {"ic": rho, "p_value": pval, "n": len(x)}


def compute_all_ic(
    panel: pd.DataFrame,
    returns: pd.DataFrame,
    factor_col: str,
    horizon_col: str,
) -> pd.DataFrame:
    """Compute cross-sectional IC for every date in the panel.

    Returns DataFrame with columns: date, ic, n_stocks
    """
    trade_date_level = panel.index.names[0]
    trade_dates_panel = set(panel.index.get_level_values(trade_date_level))
    trade_dates_ret = set(returns.index.get_level_values(returns.index.names[0]))

    ic_records = []
    dates = sorted(trade_dates_panel & trade_dates_ret)

    for dt in dates:
        try:
            fv = panel.xs(dt, level=trade_date_level)[factor_col]
        except KeyError:
            continue
        try:
            fr = returns.xs(dt, level=returns.index.names[0])[horizon_col]
        except KeyError:
            continue

        if not isinstance(fv, pd.Series) or not isinstance(fr, pd.Series):
            continue
        if len(fv) < 10 or len(fr) < 10:
            continue

        # Ensure both are 1-D Series indexed only by stock_code
        fv = fv.squeeze()
        fr = fr.squeeze()

        ic_result = cross_sectional_ic(fv, fr)
        ic_result["date"] = dt
        ic_records.append(ic_result)

    return pd.DataFrame(ic_records).set_index("date")


# ── Step 4: Evaluation ──


def evaluate_one_factor(
    panel: pd.DataFrame,
    returns: pd.DataFrame,
    factor_col: str,
    horizon_cols: list[str],
    is_pct: float = 0.70,
) -> dict:
    """Evaluate one factor across all horizons.

    Args:
        panel: sentiment panel with factor columns
        returns: forward return panel
        factor_col: column name in panel (e.g., 'daily_sentiment')
        horizon_cols: return columns in returns (e.g., ['fwd_ret_5d', 'fwd_ret_20d'])
        is_pct: fraction of dates to use as IS (in-sample)

    Returns:
        dict with IS/OOS stats per horizon
    """
    result: dict[str, Any] = {"factor": factor_col, "horizons": {}}

    for hcol in horizon_cols:
        h = int(hcol.replace("fwd_ret_", "").replace("d", ""))
        ic_df = compute_all_ic(panel, returns, factor_col, hcol)
        ic_df = ic_df.dropna(subset=["ic"])

        if len(ic_df) < 5:
            result["horizons"][h] = {
                "n_dates": len(ic_df),
                "is": {"mean_ic": np.nan, "ic_ir": np.nan, "win_rate": np.nan, "n": 0},
                "oos": {"mean_ic": np.nan, "ic_ir": np.nan, "win_rate": np.nan, "n": 0},
                "full": {
                    "mean_ic": np.nan,
                    "ic_ir": np.nan,
                    "win_rate": np.nan,
                    "n": 0,
                },
            }
            continue

        # Split IS / OOS
        split_idx = int(len(ic_df) * is_pct)
        is_df = ic_df.iloc[:split_idx]
        oos_df = ic_df.iloc[split_idx:]

        def _stats(s: pd.Series) -> dict:
            mean_ic = s.mean()
            ic_std = s.std()
            ic_ir = mean_ic / ic_std if ic_std > 1e-12 else 0.0
            win_rate = (s > 0).mean()
            return {
                "mean_ic": round(float(mean_ic), 6),
                "ic_ir": round(float(ic_ir), 4),
                "win_rate": round(float(win_rate), 4),
                "n": len(s),
            }

        result["horizons"][h] = {
            "n_dates": len(ic_df),
            "is": _stats(is_df["ic"]),
            "oos": _stats(oos_df["ic"]) if len(oos_df) > 0 else {},
            "full": _stats(ic_df["ic"]),
        }

    return result


def evaluate_all_factors(
    panel: pd.DataFrame | None = None,
    returns: pd.DataFrame | None = None,
    factor_cols: list[str] | None = None,
    horizon_cols: list[str] | None = None,
    is_pct: float = 0.70,
) -> list[dict]:
    """Run full evaluation for all news sentiment factors."""
    if panel is None:
        panel = build_sentiment_panel_from_scratch()
    if returns is None:
        returns = build_return_panel()
    if factor_cols is None:
        factor_cols = ["daily_sentiment", "sentiment_5d_ma", "sentiment_5d_change"]
    if horizon_cols is None:
        horizon_cols = ["fwd_ret_5d", "fwd_ret_20d"]

    results = []
    for fc in factor_cols:
        if fc not in panel.columns:
            logger.warning(f"Factor column {fc} not in panel, skipping")
            continue
        logger.info(f"Evaluating {fc}...")
        res = evaluate_one_factor(panel, returns, fc, horizon_cols, is_pct)
        results.append(res)
        _print_factor_result(res)

    return results


def _print_factor_result(res: dict) -> None:
    """Pretty-print factor evaluation result."""
    print(f"\n  {'=' * 50}")
    print(f"  Factor: {res['factor']}")
    print(f"  {'=' * 50}")
    for h, hr in res["horizons"].items():
        print(f"\n  Horizon: {h}d ({hr['n_dates']} dates)")
        for period in ["is", "oos", "full"]:
            s = hr.get(period, {})
            if not s:
                continue
            label = {"is": "IS ", "oos": "OOS", "full": "ALL"}[period]
            print(
                f"    {label}: IC={s['mean_ic']:.4f}  IR={s['ic_ir']:.3f}  "
                f"Win={s['win_rate']:.2%}  n={s['n']}"
            )


# ── Step 5: Report generation ──


def generate_report(
    results: list[dict],
    panel: pd.DataFrame,
    coverage_info: dict,
    output_path: str | Path = "docs/research/news_sentiment_ic_report.md",
) -> None:
    """Generate Markdown report for the IC evaluation."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# News Sentiment Factor IC Evaluation Report")
    lines.append("")
    lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")

    # Coverage section
    lines.append("## Data Coverage")
    lines.append("")
    lines.append(
        f"- **Pool**: hs300 ({panel.index.get_level_values('stock_code').nunique()} stocks)"
    )
    lines.append(
        f"- **Date range**: {panel.index.get_level_values('trade_date').min().date()} ~ "
        f"{panel.index.get_level_values('trade_date').max().date()}"
    )
    lines.append(
        f"- **Total dates with sentiment data**: {panel.index.get_level_values('trade_date').nunique()}"
    )
    lines.append(f"- **Total rows**: {panel.shape[0]:,}")
    lines.append("")
    lines.append("### scrd_* Column Coverage (merged parquet)")
    lines.append("")
    lines.append("| Column | Non-null Rows | Pct | Dates w/ Data | Date Pct |")
    lines.append("|---|---:|---:|---:|---:|")
    for col, info in sorted(coverage_info.items()):
        if isinstance(info, dict):
            lines.append(
                f"| {col} | {info.get('non_null_rows', 'N/A'):,} | "
                f"{info.get('non_null_pct', 0):.1f}% | "
                f"{info.get('dates_with_data', 'N/A'):,} | "
                f"{info.get('date_coverage_pct', 0):.1f}% |"
            )
    lines.append("")
    lines.append(
        "**Note**: The akshare East Money community APIs provide only the most recent ~30-60 trading days "
    )
    lines.append(
        "of sentiment data. Historical backtesting requires accumulating data over time (daily/weekly pipeline "
    )
    lines.append("runs) or using alternative data sources.")
    lines.append("")

    # IC Results section
    lines.append("## Cross-Sectional IC Results")
    lines.append("")
    lines.append(
        "Methodology: For each date, compute Spearman rank correlation between "
    )
    lines.append("factor values and forward returns across all hs300 stocks. ")
    lines.append("IS period: first 70% of available dates. OOS period: last 30%.")
    lines.append("")

    for res in results:
        lines.append(f"### {res['factor']}")
        lines.append("")
        lines.append("| Horizon | Period | Mean IC | IC IR | Win Rate | N Dates |")
        lines.append("|---|---:|---:|---:|---:|")
        for h, hr in res["horizons"].items():
            for period in ["is", "oos", "full"]:
                s = hr.get(period, {})
                if not s:
                    continue
                label = {"is": "IS", "oos": "OOS", "full": "Full"}[period]
                lines.append(
                    f"| {h}d | {label} | {s['mean_ic']:.4f} | {s['ic_ir']:.3f} | "
                    f"{s['win_rate']:.1%} | {s['n']} |"
                )
        lines.append("")

    # Summary table
    lines.append("## Summary")
    lines.append("")
    lines.append("| Factor | 5d IC | 5d IR | 5d Win | 20d IC | 20d IR | 20d Win |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for res in results:
        fc = res["factor"]
        h5 = res["horizons"].get(5, {}).get("full", {})
        h20 = res["horizons"].get(20, {}).get("full", {})
        lines.append(
            f"| {fc} | {h5.get('mean_ic', 0):.4f} | {h5.get('ic_ir', 0):.3f} | "
            f"{h5.get('win_rate', 0):.1%} | {h20.get('mean_ic', 0):.4f} | "
            f"{h20.get('ic_ir', 0):.3f} | {h20.get('win_rate', 0):.1%} |"
        )
    lines.append("")

    # Factor Registry integration
    lines.append("## Factor Registry Integration")
    lines.append("")
    lines.append(
        "The following three factors are registered in the `FactorRegistry` under the `news_sentiment` group:"
    )
    lines.append("")
    lines.append("- `daily_sentiment` — Composite sentiment score")
    lines.append("- `sentiment_5d_ma` — 5-day moving average")
    lines.append("- `sentiment_5d_change` — 5d trend (daily_sentiment change)")
    lines.append("")
    lines.append(
        "See `analysis_v2/evaluation/eval_news_sentiment.py` for the evaluation code and "
    )
    lines.append(
        "`analysis_v2/analysis_v2/factors/news_sentiment_registry.py` for the FactorRegistry registration."
    )
    lines.append("")

    # Data pipeline reference
    lines.append("## Data Pipeline")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "python -m analysis_v2.data_pipeline --pool hs300 --start 2024-01-01 --end 2026-06-30"
    )
    lines.append("```")
    lines.append("")

    report = "\n".join(lines)
    output_path.write_text(report)
    logger.info(f"Report written to {output_path}")


# ── CLI ──


def main():
    import argparse

    ap = argparse.ArgumentParser(description="News sentiment factor IC evaluation")
    ap.add_argument(
        "--no-fetch", action="store_true", help="Use cached panel if available"
    )
    ap.add_argument(
        "--output",
        type=str,
        default="docs/research/news_sentiment_ic_report.md",
        help="Output report path",
    )
    ap.add_argument("--json", type=str, default=None, help="Output JSON results path")
    args = ap.parse_args()

    t0 = time.time()

    # Build sentiment panel
    panel = build_sentiment_panel_from_scratch(cache=True)

    # Build return panel
    returns = build_return_panel()

    # Run IC evaluation
    factor_cols = ["daily_sentiment", "sentiment_5d_ma", "sentiment_5d_change"]
    horizon_cols = ["fwd_ret_5d", "fwd_ret_20d"]
    results = evaluate_all_factors(panel, returns, factor_cols, horizon_cols)

    # Coverage info for report
    coverage_info = {
        "panel_dates": panel.index.get_level_values("trade_date").nunique(),
        "panel_stocks": panel.index.get_level_values("stock_code").nunique(),
    }

    # Generate report
    generate_report(results, panel, coverage_info, args.output)
    logger.info(f"Report saved to {args.output}")

    if args.json:
        # Clean results for JSON (remove non-serializable)
        clean = []
        for r in results:
            cr = {"factor": r["factor"], "horizons": r["horizons"]}
            clean.append(cr)
        with open(args.json, "w") as f:
            json.dump(clean, f, indent=2, default=str)
        logger.info(f"JSON results saved to {args.json}")

    elapsed = time.time() - t0
    logger.info(f"Total evaluation time: {elapsed:.0f}s")


if __name__ == "__main__":
    main()
