#!/usr/bin/env python3
"""分析师修订因子 — Price-Proxy 版 IC 评估

共识快照数据 (consensus_snapshots) 为空，用价格/成交量作为代理。

7 个 proxy 因子:
  - analyst_rev_count:      rank(ts_sum(sign(ts_delta(close,5)), 60))
  - analyst_rev_magnitude:  rank(ts_delta(close,60) / ts_std(returns,60))
  - analyst_rev_dispersion: rank(-ts_std(returns,20) / ts_mean(volume,20))
  - consensus_upgrade_ratio: rank(ts_sum(sign(returns),20) / 20)
  - consensus_momentum:     rank(ts_delta(ts_delta(close,20), 60))
  - consensus_surprise:     rank(returns - ts_mean(returns,60))
  - consensus_composite:    equal-weight rank average of above 3 consensus factors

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
logger = logging.getLogger("eval_analyst")

STOCKS_DIR = _PROJECT / "data" / "stocks"
IS_START, IS_END = "2024-01-01", "2025-12-31"
OOS_START, OOS_END = "2026-01-01", "2026-06-30"
FORWARD_HORIZONS = [5, 20, 60]

REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ── Data loading ──────────────────────────────────────────────────────


def _load_all_stocks(start: str, end: str) -> pd.DataFrame | None:
    paths = (
        sorted(STOCKS_DIR.glob("sh_*.parquet"))[:800]
        + sorted(STOCKS_DIR.glob("sz_*.parquet"))[:800]
    )
    dfs = []
    for p in paths:
        try:
            df = pd.read_parquet(
                p, columns=["trade_date", "stock_code", "close", "volume", "amount"]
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


def _rank_cross_df(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank (0-1), NaN-safe."""
    return df.rank(axis=1, pct=True, method="average")


def _rank_cross_arr(arr: np.ndarray, index, columns) -> pd.DataFrame:
    """Cross-sectional percentile rank of ndarray."""
    df = pd.DataFrame(arr, index=index, columns=columns)
    return df.rank(axis=1, pct=True, method="average")


def _ts_delta(arr: np.ndarray, lag: int) -> np.ndarray:
    out = np.full_like(arr, np.nan)
    out[lag:] = arr[lag:] - arr[:-lag]
    return out


def _ts_sum(arr: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(arr).rolling(window).sum().values


def _ts_mean(arr: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(arr).rolling(window).mean().values


def _ts_std(arr: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(arr).rolling(window).std().values


def compute_analyst_proxy_factors(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute 7 analyst revision proxy factors. Returns dict: name → wide date×symbol."""

    # Build wide panels
    close_wide = pd.pivot_table(
        df, index="trade_date", columns="stock_code", values="close", aggfunc="last"
    )
    close_wide.index = pd.to_datetime(close_wide.index)
    close_wide = close_wide.sort_index()

    volume_wide = pd.pivot_table(
        df, index="trade_date", columns="stock_code", values="volume", aggfunc="last"
    )
    volume_wide.index = pd.to_datetime(volume_wide.index)
    volume_wide = volume_wide.sort_index()

    logger.info("Close: %d dates x %d stocks", close_wide.shape[0], close_wide.shape[1])

    # Align close and volume on common columns
    common_cols = close_wide.columns.intersection(volume_wide.columns)
    close_wide = close_wide[common_cols]
    volume_wide = volume_wide[common_cols]

    C = close_wide.values  # T × N
    V = volume_wide.values

    returns = np.full(C.shape, np.nan)
    returns[1:] = C[1:] / C[:-1] - 1.0

    results = {}

    # === analyst_rev_count = rank(ts_sum(sign(ts_delta(close,5)), 60)) ===
    delta5 = np.full(C.shape, np.nan)
    delta5[5:] = C[5:] - C[:-5]
    signs = np.sign(delta5)
    sum60 = _rank_cross_arr(
        pd.DataFrame(signs).rolling(60).sum().values,
        close_wide.index,
        close_wide.columns,
    )
    results["analyst_rev_count"] = pd.DataFrame(
        sum60, index=close_wide.index, columns=close_wide.columns
    )

    # === analyst_rev_magnitude = rank(ts_delta(close,60) / ts_std(returns,60)) ===
    delta60 = np.full(C.shape, np.nan)
    delta60[60:] = C[60:] - C[:-60]
    std60 = pd.DataFrame(returns).rolling(60).std().values
    std60[std60 < 1e-10] = np.nan
    mag = delta60 / std60
    results["analyst_rev_magnitude"] = _rank_cross_arr(
        mag, close_wide.index, close_wide.columns
    )

    # === analyst_rev_dispersion = rank(-ts_std(returns,20) / ts_mean(volume,20)) ===
    std20 = pd.DataFrame(returns).rolling(20).std().values
    mean_vol20 = pd.DataFrame(V).rolling(20).mean().values
    mean_vol20[mean_vol20 < 1] = np.nan
    disp = -std20 / mean_vol20
    results["analyst_rev_dispersion"] = _rank_cross_arr(
        disp, close_wide.index, close_wide.columns
    )

    # === consensus_upgrade_ratio = rank(ts_sum(sign(returns),20) / 20) ===
    up_ratio = pd.DataFrame(np.sign(returns)).rolling(20).sum().values / 20.0
    results["consensus_upgrade_ratio"] = _rank_cross_arr(
        up_ratio, close_wide.index, close_wide.columns
    )

    # === consensus_momentum = rank(ts_delta(ts_delta(close,20), 60)) ===
    d20 = np.full(C.shape, np.nan)
    d20[20:] = C[20:] - C[:-20]
    d60of20 = np.full(C.shape, np.nan)
    d60of20[60:] = d20[60:] - d20[:-60]
    results["consensus_momentum"] = _rank_cross_arr(
        d60of20, close_wide.index, close_wide.columns
    )

    # === consensus_surprise = rank(returns - ts_mean(returns,60)) ===
    mean_ret60 = pd.DataFrame(returns).rolling(60).mean().values
    surprise = returns - mean_ret60
    results["consensus_surprise"] = _rank_cross_arr(
        surprise, close_wide.index, close_wide.columns
    )

    # === consensus_composite = equal-weight rank avg of upgrade_ratio + momentum + surprise ===
    comp = (
        results["consensus_upgrade_ratio"].values
        + results["consensus_momentum"].values
        + results["consensus_surprise"].values
    ) / 3.0
    results["consensus_composite"] = pd.DataFrame(
        comp, index=close_wide.index, columns=close_wide.columns
    )

    return results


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

    factors = compute_analyst_proxy_factors(period_df)
    close_wide = pd.pivot_table(
        period_df,
        index="trade_date",
        columns="stock_code",
        values="close",
        aggfunc="last",
    )
    close_wide.index = pd.to_datetime(close_wide.index)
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
    print("  Analyst Revision Price-Proxy Factor IC Evaluation")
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
    print(
        "  RESULTS: Analyst Revision (Price-Proxy) — Cross-sectional Spearman Rank IC"
    )
    print("=" * 90)

    header = f"{'Factor':<26s} {'P':<4s} {'5d IC':>8s} {'5d IR':>7s} {'5d W':>7s} {'20d IC':>8s} {'20d IR':>7s} {'20d W':>7s} {'60d IC':>8s} {'60d IR':>7s} {'60d W':>7s} {'N':>5s}"
    print(header)
    print("-" * len(header))

    report_md_lines = [
        "# Analyst Revision (Price-Proxy) — IC Evaluation Report",
        "",
        f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Periods**: IS={IS_START}→{IS_END}, OOS={OOS_START}→{OOS_END}",
        f"**Horizons**: {FORWARD_HORIZONS}-day forward returns",
        "**Note**: Consensus snapshots empty — all factors use close/volume price proxies.",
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
                f"{fb:<26s} {period:<4s} {vals['ic5']:>8s} {vals['ir5']:>7s} {vals['wr5']:>7s} "
                f"{vals['ic20']:>8s} {vals['ir20']:>7s} {vals['wr20']:>7s} "
                f"{vals['ic60']:>8s} {vals['ir60']:>7s} {vals['wr60']:>7s} {vals['n']:>5s}"
            )
            report_md_lines.append(
                f"| {fb} | {period} | {vals['ic5']} | {vals['ir5']} | {vals['wr5']} | "
                f"{vals['ic20']} | {vals['ir20']} | {vals['wr20']} | "
                f"{vals['ic60']} | {vals['ir60']} | {vals['wr60']} | {vals['n']} |"
            )

    report_path = REPORT_DIR / "analyst_revision_proxy_ic.md"
    report_path.write_text("\n".join(report_md_lines))
    print(f"\nReport saved to {report_path}")
    df_r.to_csv(REPORT_DIR / "analyst_revision_proxy_ic.csv", index=False)


if __name__ == "__main__":
    main()
