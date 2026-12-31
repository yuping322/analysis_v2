#!/usr/bin/env python3
"""CGO (Capital Gain Overhang) 处置效应因子 IC 评估 — SIMPLIFIED

Turnover-weighted CGO (cgo_120, cgo_250) BLOCKED: QG data/stocks/ lacks turnover_rate
for IS period (only 1 data point on 2026-06-22).

This script evaluates the TWAP/simple variants only:
  - cgo_twap_120: close / mean(close, 120) - 1
  - cgo_twap_250: close / mean(close, 250) - 1

Data: QG data/stocks/*.parquet (close)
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
logger = logging.getLogger("eval_cgo")

STOCKS_DIR = _PROJECT / "data" / "stocks"
IS_START, IS_END = "2024-01-01", "2025-12-31"
OOS_START, OOS_END = "2026-01-01", "2026-06-30"
FORWARD_HORIZONS = [5, 20, 60]
MAX_STOCKS = 500

REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _load_all_stocks(start: str, end: str) -> pd.DataFrame | None:
    paths = (
        sorted(STOCKS_DIR.glob("sh_*.parquet"))[: MAX_STOCKS // 2]
        + sorted(STOCKS_DIR.glob("sz_*.parquet"))[: MAX_STOCKS // 2]
    )
    dfs = []
    for p in paths:
        try:
            df = pd.read_parquet(p, columns=["trade_date", "stock_code", "close"])
        except Exception:
            continue
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        if df.empty:
            continue
        # Normalize stock_code
        df["stock_code"] = df["stock_code"].apply(lambda s: str(s).replace(".", "_"))
        dfs.append(df)
    if not dfs:
        return None
    all_df = pd.concat(dfs, ignore_index=True)
    logger.info(
        "Loaded %d stocks, %d rows", all_df["stock_code"].nunique(), len(all_df)
    )
    return all_df


def compute_cgo_twap(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Compute CGO TWAP: close / rolling_mean(close, window) - 1. Returns wide date×symbol."""
    close_wide = df.pivot_table(
        index="trade_date", columns="stock_code", values="close", aggfunc="last"
    )
    close_wide.index = pd.to_datetime(close_wide.index)
    close_wide = close_wide.sort_index()

    # Rolling mean of close
    rolling_mean = close_wide.rolling(window, min_periods=min(window // 2, 60)).mean()
    cgo = close_wide / rolling_mean - 1.0

    # Remove stocks with too few rows
    valid_mask = close_wide.notna().sum() >= max(window // 2, 60)
    cgo = cgo.loc[:, valid_mask]

    cgo.index.name = "date"
    return cgo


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


FACTOR_SPECS = [
    ("cgo_twap_120", 120, "CGO TWAP 120d (close/sma120 - 1)"),
    ("cgo_twap_250", 250, "CGO TWAP 250d (close/sma250 - 1)"),
]


def run_period(df_all: pd.DataFrame, label: str, start: str, end: str) -> list[dict]:
    period_df = df_all[
        (df_all["trade_date"] >= start) & (df_all["trade_date"] <= end)
    ].copy()
    if period_df.empty:
        return []

    close_wide = period_df.pivot_table(
        index="trade_date", columns="stock_code", values="close", aggfunc="last"
    )
    close_wide.index = pd.to_datetime(close_wide.index)
    close_wide = close_wide.sort_index()
    fwd_returns = _compute_forward_returns(close_wide, FORWARD_HORIZONS)

    results = []
    for name, window, _desc in FACTOR_SPECS:
        if close_wide.shape[0] < window:
            logger.warning(
                "%s: not enough rows (%d < %d)", name, close_wide.shape[0], window
            )
            continue
        logger.info("%s (%d-day) for %s...", name, window, label)
        factor_wide = compute_cgo_twap(period_df, window)
        if factor_wide.empty:
            logger.warning("  %s: empty", name)
            continue

        for h in FORWARD_HORIZONS:
            ic = _compute_ic(factor_wide, fwd_returns, h, f"{name}_{label}")
            results.append(ic)
    return results


def main():
    print("=" * 80)
    print("  CGO Disposition Effect Factor IC Evaluation (TWAP/Simplified)")
    print(f"  IS: {IS_START} → {IS_END}   |   OOS: {OOS_START} → {OOS_END}")
    print("  NOTE: turnover-weighted CGO (cgo_120, cgo_250) blocked — no turnover data")
    print("=" * 80)

    df_all = _load_all_stocks("2024-01-01", "2026-06-30")
    if df_all is None:
        logger.error("No data")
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
    print("  RESULTS: CGO TWAP Factors — Cross-sectional Spearman Rank IC")
    print("=" * 90)
    header = f"{'Factor':<18s} {'P':<4s} {'5d IC':>8s} {'5d IR':>7s} {'5d W':>7s} {'20d IC':>8s} {'20d IR':>7s} {'20d W':>7s} {'60d IC':>8s} {'60d IR':>7s} {'60d W':>7s} {'N':>5s}"
    print(header)
    print("-" * len(header))

    report_md_lines = [
        "# CGO Disposition Effect — IC Evaluation Report (TWAP)",
        "",
        f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Periods**: IS={IS_START}→{IS_END}, OOS={OOS_START}→{OOS_END}",
        f"**Horizons**: {FORWARD_HORIZONS}-day forward returns",
        f"**Stocks**: up to {MAX_STOCKS}",
        "",
        "> **Blocked**: turnover-weighted CGO (cgo_120, cgo_250) cannot be evaluated — ",
        "> QG `data/stocks/` lacks `turnover_rate` column for the IS period. ",
        "> Only `close`-based TWAP variants are available.",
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

            def _s(col, r, fmt):
                if len(r) == 0:
                    return "-"
                v = r[col].values[0]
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
                k: _s(k, ic5, "ic")
                if "ic" in k
                else _s(k, ic5, "ir")
                if "ir" in k
                else _s(k, ic5, "wr")
                if "wr" in k
                else _s(k, ic5, "n")
                for k in ["mean_ic", "ic_ir", "win_rate", "n_dates"]
            }
            # Reformat
            v = {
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
                f"{fb:<18s} {period:<4s} {v['ic5']:>8s} {v['ir5']:>7s} {v['wr5']:>7s} "
                f"{v['ic20']:>8s} {v['ir20']:>7s} {v['wr20']:>7s} "
                f"{v['ic60']:>8s} {v['ir60']:>7s} {v['wr60']:>7s} {v['n']:>5s}"
            )
            report_md_lines.append(
                f"| {fb} | {period} | {v['ic5']} | {v['ir5']} | {v['wr5']} | "
                f"{v['ic20']} | {v['ir20']} | {v['wr20']} | "
                f"{v['ic60']} | {v['ir60']} | {v['wr60']} | {v['n']} |"
            )

    report_path = REPORT_DIR / "cgo_disposition_ic.md"
    report_path.write_text("\n".join(report_md_lines))
    print(f"\nReport saved to {report_path}")
    df_r.to_csv(REPORT_DIR / "cgo_disposition_ic.csv", index=False)


if __name__ == "__main__":
    main()
