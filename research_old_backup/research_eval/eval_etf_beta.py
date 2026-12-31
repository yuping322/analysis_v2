#!/usr/bin/env python3
"""ETF Beta Layer 因子 IC 评估

4 个因子:
  - E1_baseline (etf_vol_rank):    波动率排序 (lower vol = higher rank)
  - etf_trend_r2:                   趋势R²排序 (higher fit = higher rank)
  - etf_beta_score (etf_composite): vol(50%) + trend-R²(50%) 综合评分
  - etf_alpha_layer:                R²动量 × momentum_weight + (1-vol) × vol_weight

数据源: QuantGPT data/stocks/*.parquet (close, volume)
IC: cross-sectional Spearman rank, IS/OOS split
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve().parents[2] / "scripts" / "research_eval" / Path(__file__).name
_ANALYSIS_V2 = _THIS.parents[1]
_PROJECT = _ANALYSIS_V2.parent
sys.path.insert(0, str(_ANALYSIS_V2))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("eval_etf_beta")

STOCKS_DIR = _PROJECT / "data" / "stocks"
IS_START, IS_END = "2024-01-01", "2025-12-31"
OOS_START, OOS_END = "2026-01-01", "2026-06-30"
FORWARD_HORIZONS = [5, 20, 60]

REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ── Data ──────────────────────────────────────────────────────────────


def _load_all_stocks(start: str, end: str) -> pd.DataFrame | None:
    paths = sorted(STOCKS_DIR.glob("sh_*.parquet")) + sorted(
        STOCKS_DIR.glob("sz_*.parquet")
    )
    dfs = []
    for p in paths:
        try:
            df = pd.read_parquet(
                p, columns=["trade_date", "stock_code", "close", "volume"]
            )
        except Exception:
            continue
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        if df.empty:
            continue
        dfs.append(df)
    if not dfs:
        return None
    all_df = pd.concat(dfs, ignore_index=True)
    logger.info(
        "Loaded %d stocks, %d rows", all_df["stock_code"].nunique(), len(all_df)
    )
    return all_df


# ── Factor computation ────────────────────────────────────────────────


def _to_wide_pivot(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Pivot long df to wide date × stock_code."""
    wide = df.pivot_table(
        index="trade_date", columns="stock_code", values=col, aggfunc="last"
    )
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def _r2_momentum(arr: np.ndarray) -> float:
    if len(arr) < 5:
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    if not np.all(np.isfinite(y)):
        return np.nan
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        ss_res = np.sum((y - p) ** 2)
        ss_tot = max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        r2 = 1 - ss_res / ss_tot
        return (np.exp(s * 250) - 1) * r2
    except np.linalg.LinAlgError:
        return np.nan


def compute_etf_factors(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute all 4 ETF beta factors from long-format df.

    Returns dict: factor_name → wide DataFrame (date × symbol).
    """
    close_wide = _to_wide_pivot(df, "close")
    logger.info(
        "Close panel: %d dates x %d stocks", close_wide.shape[0], close_wide.shape[1]
    )

    # E1_baseline: volatility rank (lower vol = higher rank)
    log_ret = np.log(close_wide / close_wide.shift(1))
    vol_20d = log_ret.rolling(20).std() * np.sqrt(250)
    e1_baseline = vol_20d.rank(axis=1, pct=True, ascending=False).fillna(0.5)

    # etf_trend_r2: linear fit R² rank
    window = 20
    n = len(close_wide)
    x_idx = np.arange(n, dtype=float)
    trend_r2 = pd.DataFrame(np.nan, index=close_wide.index, columns=close_wide.columns)
    for col in close_wide.columns:
        vals = close_wide[col].values
        for i in range(window, n):
            y = vals[i - window : i]
            mask = np.isfinite(y)
            if mask.sum() < 5:
                continue
            yc = y[mask] - y[mask].mean()
            xc = x_idx[i - window : i][mask] - x_idx[i - window : i][mask].mean()
            denom = np.sum(xc**2) * np.sum(yc**2)
            if denom < 1e-12:
                continue
            trend_r2.iloc[i, close_wide.columns.get_loc(col)] = (
                np.sum(xc * yc) ** 2
            ) / denom
    trend_r2_rank = trend_r2.fillna(0).rank(axis=1, pct=True).fillna(0.5)

    # etf_beta_score = composite: vol(50%) + trend-R²(50%)
    composite = e1_baseline * 0.5 + trend_r2_rank * 0.5
    composite_rank = composite.rank(axis=1, pct=True).fillna(0.5)

    # etf_alpha_layer: R² momentum per stock (close.rolling(20).apply(r2_momentum))
    alpha_scores = pd.DataFrame(
        np.nan, index=close_wide.index, columns=close_wide.columns
    )
    for col in close_wide.columns:
        s = close_wide[col]
        alpha_vals = []
        for i in range(len(s)):
            start_i = max(0, i - 20 + 1)
            alpha_vals.append(_r2_momentum(s.iloc[start_i : i + 1].values))
        alpha_scores[col] = alpha_vals

    return {
        "E1_baseline": e1_baseline,
        "etf_trend_r2": trend_r2_rank,
        "etf_beta_score": composite_rank,
        "etf_alpha_layer": alpha_scores,
    }


# ── Forward returns & IC ──────────────────────────────────────────────


def _compute_forward_returns(
    close_wide: pd.DataFrame, horizons: list[int]
) -> pd.DataFrame:
    log_ret = np.log(close_wide / close_wide.shift(1))
    all_fwd = []
    for h in horizons:
        fwd = log_ret.rolling(h).sum().shift(-h)
        s = fwd.stack().reset_index()
        s.columns = ["date", "symbol", "forward_return"]
        s["horizon"] = h
        all_fwd.append(s)
    return pd.concat(all_fwd, ignore_index=True)


def _compute_ic(
    factor_df: pd.DataFrame,
    fwd_returns: pd.DataFrame,
    horizon: int,
    factor_name: str = "",
) -> dict:
    factor_stack = factor_df.stack().reset_index()
    factor_stack.columns = ["date", "symbol", "fv"]
    factor_stack["date"] = pd.to_datetime(factor_stack["date"])

    fwd = fwd_returns[fwd_returns["horizon"] == horizon].copy()
    fwd["date"] = pd.to_datetime(fwd["date"])

    merged = factor_stack.merge(fwd, on=["date", "symbol"], how="inner")
    if merged.empty:
        return {
            "factor": factor_name,
            "horizon": horizon,
            "mean_ic": np.nan,
            "ic_ir": np.nan,
            "win_rate": np.nan,
            "n_dates": 0,
        }

    ics = []
    for _, grp in merged.groupby("date"):
        if len(grp) < 10:
            continue
        ic = grp["fv"].corr(grp["forward_return"], method="spearman")
        ics.append(ic if not np.isnan(ic) else 0.0)

    ics_arr = np.array(ics)
    mean_ic = float(np.nanmean(ics_arr)) if len(ics_arr) > 0 else np.nan
    ic_std = float(np.nanstd(ics_arr)) if len(ics_arr) > 0 else np.nan
    ic_ir = mean_ic / ic_std if ic_std and ic_std > 0 else np.nan
    win_rate = float(np.mean(ics_arr > 0)) if len(ics_arr) > 0 else np.nan

    return {
        "factor": factor_name,
        "horizon": horizon,
        "mean_ic": mean_ic,
        "ic_ir": ic_ir,
        "win_rate": win_rate,
        "n_dates": len(ics_arr),
    }


# ── Main ──────────────────────────────────────────────────────────────


def run_period(df_all: pd.DataFrame, label: str, start: str, end: str) -> list[dict]:
    period_df = df_all[
        (df_all["trade_date"] >= start) & (df_all["trade_date"] <= end)
    ].copy()
    if period_df.empty:
        return []

    factors = compute_etf_factors(period_df)
    close_wide = _to_wide_pivot(period_df, "close")
    fwd_returns = _compute_forward_returns(close_wide, FORWARD_HORIZONS)

    results = []
    for name, df_fv in factors.items():
        if df_fv.empty:
            continue
        for h in FORWARD_HORIZONS:
            ic = _compute_ic(df_fv, fwd_returns, h, f"{name}_{label}")
            results.append(ic)
    return results


def main():
    print("=" * 80)
    print("  ETF Beta Layer Factor IC Evaluation")
    print(f"  IS: {IS_START} → {IS_END}   |   OOS: {OOS_START} → {OOS_END}")
    print("=" * 80)

    df_all = _load_all_stocks("2024-01-01", "2026-06-30")
    if df_all is None:
        logger.error("Failed to load data")
        sys.exit(1)

    is_results = run_period(df_all, "IS", IS_START, IS_END)
    oos_results = run_period(df_all, "OOS", OOS_START, OOS_END)

    all_results = is_results + oos_results
    if not all_results:
        logger.error("No results")
        sys.exit(1)

    df_r = pd.DataFrame(all_results)
    df_r["period"] = df_r["factor"].str.extract(r"_(IS|OOS)$")
    df_r["factor_base"] = df_r["factor"].str.replace(r"_(IS|OOS)$", "", regex=True)

    print("\n" + "=" * 90)
    print("  RESULTS: ETF Beta Layer — Cross-sectional Spearman Rank IC")
    print("=" * 90)

    header = f"{'Factor':<22s} {'P':<4s} {'5d IC':>8s} {'5d IR':>7s} {'5d W':>7s} {'20d IC':>8s} {'20d IR':>7s} {'20d W':>7s} {'60d IC':>8s} {'60d IR':>7s} {'60d W':>7s} {'N':>5s}"
    print(header)
    print("-" * len(header))

    report_md_lines = [
        "# ETF Beta Layer — IC Evaluation Report",
        "",
        f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Periods**: IS={IS_START}→{IS_END}, OOS={OOS_START}→{OOS_END}",
        f"**Horizons**: {FORWARD_HORIZONS}-day forward returns",
        "",
        "## Summary",
        "",
        "| Factor | Period | 5d IC | 5d IR | 5d Win | 20d IC | 20d IR | 20d Win | 60d IC | 60d IR | 60d Win | N |",
        "|--------|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|",
    ]

    for fb in sorted(df_r["factor_base"].unique()):
        sub = df_r[df_r["factor_base"] == fb]
        for period in ["IS", "OOS"]:
            row = sub[sub["period"] == period]
            ic5 = row[row["horizon"] == 5]
            ic20 = row[row["horizon"] == 20]
            ic60 = row[row["horizon"] == 60]

            def _f(col, r):
                if len(r) == 0 or np.isnan(r[col].values[0]):
                    return float("nan")
                return r[col].values[0]

            def _s(col, r, fmt):
                v = _f(col, r)
                if np.isnan(v):
                    return "-"
                if fmt == "ic":
                    return f"{v:+.4f}"
                if fmt == "ir":
                    return f"{v:+.3f}"
                if fmt == "wr":
                    return f"{v:.2%}"
                if fmt == "n":
                    return f"{int(v)}"
                return str(v)

            vals = {
                "ic5": _s("mean_ic", ic5, "ic"),
                "ir5": _s("ic_ir", ic5, "ir"),
                "wr5": _s("win_rate", ic5, "wr"),
                "ic20": _s("mean_ic", ic20, "ic"),
                "ir20": _s("ic_ir", ic20, "ir"),
                "wr20": _s("win_rate", ic20, "wr"),
                "ic60": _s("mean_ic", ic60, "ic"),
                "ir60": _s("ic_ir", ic60, "ir"),
                "wr60": _s("win_rate", ic60, "wr"),
                "n": _s("n_dates", ic5, "n"),
            }
            print(
                f"{fb:<22s} {period:<4s} {vals['ic5']:>8s} {vals['ir5']:>7s} {vals['wr5']:>7s} "
                f"{vals['ic20']:>8s} {vals['ir20']:>7s} {vals['wr20']:>7s} "
                f"{vals['ic60']:>8s} {vals['ir60']:>7s} {vals['wr60']:>7s} {vals['n']:>5s}"
            )
            report_md_lines.append(
                f"| {fb} | {period} | {vals['ic5']} | {vals['ir5']} | {vals['wr5']} | "
                f"{vals['ic20']} | {vals['ir20']} | {vals['wr20']} | "
                f"{vals['ic60']} | {vals['ir60']} | {vals['wr60']} | {vals['n']} |"
            )

    report_path = REPORT_DIR / "etf_beta_ic.md"
    report_path.write_text("\n".join(report_md_lines))
    print(f"\nReport saved to {report_path}")
    df_r.to_csv(REPORT_DIR / "etf_beta_ic.csv", index=False)


if __name__ == "__main__":
    main()
