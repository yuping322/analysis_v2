#!/usr/bin/env python3
"""Smart Money Factor IC Evaluation — Independent Script

Computes the "smart money" Q factors (天风证券 聪明钱因子 2.0):
  S = abs(pct_change) / ln(volume + 1)
  Within a rolling window, sort S descending, take top 20% of days,
  compute VWAP_smart / VWAP_all - 1 for three window sizes (5d, 10d, 20d).

Data: QG data/stocks/*.parquet (close, volume, pct_change)
IC: cross-sectional Spearman rank IC, IS/OOS split by pool
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve().parents[2] / "scripts" / "research_eval" / Path(__file__).name
_PROJECT = _THIS.parents[2]  # QuantGPT/
STOCKS_DIR = _PROJECT / "data" / "stocks"
REPORT_DIR = _THIS.parent / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("eval_smart_money")

# ── Configuration ──────────────────────────────────────────────────────────

IS_START, IS_END = "2024-01-01", "2025-12-31"
OOS_START, OOS_END = "2026-01-01", "2026-06-30"
FULL_START, FULL_END = "2024-01-01", "2026-06-30"
FORWARD_HORIZONS = [5, 20, 60]
WINDOWS = {"Q_5d": 5, "Q_10d": 10, "Q_20d": 20}
TOP_FRAC = 0.20
MAX_STOCKS = 500

# ── Data loading ────────────────────────────────────────────────────────────


def _load_all_stocks(start: str, end: str) -> pd.DataFrame | None:
    """Load close, volume, pct_change from parquet files. Max MAX_STOCKS stocks."""
    sh_paths = sorted(STOCKS_DIR.glob("sh_*.parquet"))[: MAX_STOCKS // 2]
    sz_paths = sorted(STOCKS_DIR.glob("sz_*.parquet"))[: MAX_STOCKS // 2]
    paths = sh_paths + sz_paths

    logger.info("Loading %d parquet files...", len(paths))
    dfs = []
    for p in paths:
        try:
            df = pd.read_parquet(
                p, columns=["trade_date", "stock_code", "close", "volume", "pct_change"]
            )
        except Exception:
            continue
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        if df.empty:
            continue
        # Normalize: "sh.600000" / "sh_600000" → "sh_600000"
        df["stock_code"] = (
            df["stock_code"].astype(str).str.replace(".", "_", regex=False)
        )
        dfs.append(df)

    if not dfs:
        return None

    all_df = pd.concat(dfs, ignore_index=True)
    # Deduplicate: if a stock has both "." and "_" entries, keep last
    all_df = all_df.drop_duplicates(subset=["trade_date", "stock_code"], keep="last")
    logger.info(
        "Loaded %d stocks, %d rows (%s → %s)",
        all_df["stock_code"].nunique(),
        len(all_df),
        all_df["trade_date"].min().strftime("%Y-%m-%d"),
        all_df["trade_date"].max().strftime("%Y-%m-%d"),
    )
    return all_df


# ── Factor computation ──────────────────────────────────────────────────────


def _compute_q_factor(
    close_wide: pd.DataFrame,
    vol_wide: pd.DataFrame,
    s_wide: pd.DataFrame,
    window: int,
    top_frac: float = TOP_FRAC,
) -> pd.DataFrame:
    """Compute Q = VWAP_smart / VWAP_all - 1 for each stock, with given rolling window.

    Uses numpy-based per-stock computation — the inner loops are tight and
    vectorized, so 500 stocks x 3 windows takes ~10-15 seconds total.
    """
    dates = close_wide.index
    stocks = close_wide.columns
    q_data = np.full((len(dates), len(stocks)), np.nan)
    n_dates = len(dates)

    for j, stock in enumerate(stocks):
        c = close_wide[stock].values
        v = vol_wide[stock].values
        s = s_wide[stock].values

        for t in range(window - 1, n_dates):
            wc = c[t - window + 1 : t + 1]
            wv = v[t - window + 1 : t + 1]
            ws = s[t - window + 1 : t + 1]

            valid = ~np.isnan(ws) & ~np.isnan(wc) & ~np.isnan(wv) & (wv > 0)
            n_valid = valid.sum()
            if n_valid < 3:
                continue

            # Indices into the window array
            vs = ws[valid]
            vc = wc[valid]
            vv = wv[valid]

            # Top `top_frac` by S (highest S = "smart" days)
            sorted_idx = np.argsort(vs)
            n_smart = max(1, int(np.ceil(n_valid * top_frac)))
            smart_idx = sorted_idx[-n_smart:]  # largest S

            w_smart = np.average(vc[smart_idx], weights=vv[smart_idx])
            w_all = np.average(vc, weights=vv)
            q_data[t, j] = w_smart / w_all - 1.0

    q = pd.DataFrame(q_data, index=dates, columns=stocks)
    q.index.name = "date"
    return q


def compute_all_q_factors(
    df_long: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Compute Q factors for all window sizes. Returns ({name: date x stock DataFrame}, close_wide)."""
    logger.info("Pivoting to wide format (date x stock)...")
    close_wide = df_long.pivot_table(
        index="trade_date", columns="stock_code", values="close", aggfunc="last"
    )
    close_wide.index = pd.to_datetime(close_wide.index)
    close_wide = close_wide.sort_index()

    vol_wide = df_long.pivot_table(
        index="trade_date", columns="stock_code", values="volume", aggfunc="last"
    )
    vol_wide.index = pd.to_datetime(vol_wide.index)
    vol_wide = vol_wide.sort_index()
    # Align columns
    common_cols = close_wide.columns.intersection(vol_wide.columns)
    close_wide = close_wide[common_cols]
    vol_wide = vol_wide[common_cols]

    logger.info(
        "Wide shape: %d dates x %d stocks", close_wide.shape[0], close_wide.shape[1]
    )

    # S = abs(pct_change) / ln(volume + 1)
    logger.info("Computing S = abs(pct_change) / ln(volume + 1)...")
    ret = close_wide.pct_change(fill_method=None)
    s_wide = ret.abs() / np.log(vol_wide + 1.0)
    s_wide = s_wide.replace([np.inf, -np.inf], np.nan)

    results = {}
    for name, win in WINDOWS.items():
        logger.info("Computing %s (window=%d)...", name, win)
        t0 = time.time()
        q = _compute_q_factor(close_wide, vol_wide, s_wide, window=win)
        elapsed = time.time() - t0
        logger.info(
            "  %s done in %.1fs, %d dates x %d stocks",
            name,
            elapsed,
            q.shape[0],
            q.shape[1],
        )
        results[name] = q

    return results, close_wide


# ── Forward returns ─────────────────────────────────────────────────────────


def _compute_forward_returns(
    close_wide: pd.DataFrame, horizons: list[int]
) -> pd.DataFrame:
    """Compute log forward returns: ln(close_{t+h} / close_t).

    Returns long DataFrame with columns [date, symbol, forward_return, horizon].
    """
    log_ret = np.log(close_wide / close_wide.shift(1))
    all_fwd = []
    for h in horizons:
        # Sum log returns over h days, shifted backward so fwd[t] = ret[t+1:t+h]
        fwd = log_ret.rolling(h, min_periods=max(2, h // 2)).sum().shift(-h)
        stacked = fwd.stack().reset_index()
        stacked.columns = ["date", "symbol", "forward_return"]
        stacked["horizon"] = h
        all_fwd.append(stacked)
    return pd.concat(all_fwd, ignore_index=True)


# ── IC computation ──────────────────────────────────────────────────────────


def _compute_ic(
    factor_wide: pd.DataFrame,
    fwd_returns: pd.DataFrame,
    horizon: int,
    factor_name: str,
) -> dict:
    """Cross-sectional Spearman rank IC per date, aggregate to mean/IR/win_rate."""
    factor_stack = factor_wide.stack().reset_index()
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
        valid = grp.dropna(subset=["fv", "forward_return"])
        if len(valid) < 10:
            continue
        ic = valid["fv"].corr(valid["forward_return"], method="spearman")
        ics.append(ic if not np.isnan(ic) else 0.0)

    ics_arr = np.array(ics)
    mean_ic = float(np.nanmean(ics_arr)) if len(ics_arr) > 0 else np.nan
    ic_std = float(np.nanstd(ics_arr, ddof=1)) if len(ics_arr) > 1 else np.nan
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


# ── Pool utilities ──────────────────────────────────────────────────────────

# Placeholder pools: currently pool="all" is used since hs300/csi500 component
# lists are not available. To add pools, populate STOCK_POOLS with lists of
# stock_code strings in "sh_XXXXXX" / "sz_XXXXXX" format.
STOCK_POOLS: dict[str, list[str]] = {}


def _get_pool_stocks(all_stocks: pd.Index, pool_name: str) -> pd.Index:
    """Filter stock index by pool membership."""
    if pool_name == "all" or pool_name not in STOCK_POOLS:
        return all_stocks
    pool_set = set(STOCK_POOLS[pool_name])
    return all_stocks[all_stocks.isin(pool_set)]


# ── Main logic ──────────────────────────────────────────────────────────────


def run_period(
    close_wide: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    label: str,
    start: str,
    end: str,
    pools: list[str],
) -> list[dict]:
    """Evaluate factors over a single period for specified pools."""
    # Subset close_wide to period
    period_mask = (close_wide.index >= start) & (close_wide.index <= end)
    cw = close_wide.loc[period_mask]
    if cw.shape[0] < 10:
        logger.warning("%s: too few dates in period", label)
        return []

    fwd_returns = _compute_forward_returns(cw, FORWARD_HORIZONS)
    results = []

    for pool in pools:
        pool_stocks = _get_pool_stocks(cw.columns, pool)
        if len(pool_stocks) < 5:
            logger.warning(
                "  %s/%s: too few stocks (%d)", label, pool, len(pool_stocks)
            )
            continue

        fwd_pool = fwd_returns[fwd_returns["symbol"].isin(pool_stocks)]

        for fname, fw in factors.items():
            # Subset factor wide to period dates and pool stocks
            fw_period = fw.loc[period_mask, fw.columns.intersection(pool_stocks)]
            fw_period = fw_period.dropna(how="all")
            if fw_period.shape[1] < 5:
                continue

            for h in FORWARD_HORIZONS:
                key = f"{fname}_{pool}_{label}"
                ic = _compute_ic(fw_period, fwd_pool, h, key)
                results.append(ic)

    return results


def main():
    t_start = time.time()
    print("=" * 90)
    print("  Smart Money Factor IC Evaluation")
    print(f"  IS: {IS_START} -> {IS_END}   |   OOS: {OOS_START} -> {OOS_END}")
    print(f"  Factors: Q_5d, Q_10d, Q_20d  |  Horizons: {FORWARD_HORIZONS}d")
    print("  Pools: all (hs300/csi500 — pending component lists)")
    print("=" * 90)

    # 1. Load data
    df_all = _load_all_stocks(FULL_START, FULL_END)
    if df_all is None:
        logger.error("No data loaded")
        sys.exit(1)

    # 2. Compute factors
    factors, close_wide = compute_all_q_factors(df_all)

    # 3. Evaluate IS & OOS
    pools = ["all"]  # expand with "hs300", "csi500" when component lists available
    is_results = run_period(close_wide, factors, "IS", IS_START, IS_END, pools)
    oos_results = run_period(close_wide, factors, "OOS", OOS_START, OOS_END, pools)

    all_results = is_results + oos_results
    if not all_results:
        logger.error("No results computed")
        sys.exit(1)

    df_r = pd.DataFrame(all_results)
    # Parse factor name, pool, period from composite key
    df_r["period"] = df_r["factor"].str.extract(r"_(IS|OOS)$")
    df_r["factor_pool"] = df_r["factor"].str.replace(r"_(IS|OOS)$", "", regex=True)
    df_r[["factor_name", "pool"]] = df_r["factor_pool"].str.extract(
        r"^(.+?)_(all|hs300|csi500)$"
    )

    # ── Terminal output ──────────────────────────────────────────────────
    print("\n" + "=" * 100)
    print("  RESULTS: Smart Money Q Factors — Cross-sectional Spearman Rank IC")
    print("=" * 100)
    header = (
        f"{'Factor':<10s} {'Pool':<7s} {'P':<4s} "
        f"{'5d IC':>8s} {'5d IR':>7s} {'5d Win':>7s} "
        f"{'20d IC':>8s} {'20d IR':>7s} {'20d Win':>7s} "
        f"{'60d IC':>8s} {'60d IR':>7s} {'60d Win':>7s} {'N':>5s}"
    )
    print(header)
    print("-" * len(header))

    report_md_lines = [
        "# Smart Money Factor — IC Evaluation Report",
        "",
        f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        "**Method**: S = |pct_change| / ln(volume+1); Q = VWAP_smart/VWAP_all − 1 (top 20% S within window)",
        f"**IS**: {IS_START} -> {IS_END}",
        f"**OOS**: {OOS_START} -> {OOS_END}",
        f"**Horizons**: {FORWARD_HORIZONS}-day log forward returns",
        f"**Stocks**: up to {MAX_STOCKS}",
        f"**Pools**: {', '.join(pools)}",
        "",
        "## Summary",
        "",
        "| Factor | Pool | Period | 5d IC | 5d IR | 5d Win | 20d IC | 20d IR | 20d Win | 60d IC | 60d IR | 60d Win | N |",
        "|--------|------|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|",
    ]

    for fname in sorted(df_r["factor_name"].dropna().unique()):
        for pool in sorted(df_r["pool"].dropna().unique()):
            for period in ["IS", "OOS"]:
                sub = df_r[
                    (df_r["factor_name"] == fname)
                    & (df_r["pool"] == pool)
                    & (df_r["period"] == period)
                ]

                def _v(h):
                    row = sub[sub["horizon"] == h]
                    if len(row) == 0:
                        return {"ic": "-", "ir": "-", "wr": "-", "n": "-"}
                    r = row.iloc[0]
                    ic_val = r["mean_ic"]
                    return {
                        "ic": f"{ic_val:+.4f}" if not np.isnan(ic_val) else "-",
                        "ir": f"{r['ic_ir']:+.3f}" if not np.isnan(r["ic_ir"]) else "-",
                        "wr": f"{r['win_rate']:.1%}"
                        if not np.isnan(r["win_rate"])
                        else "-",
                        "n": str(r["n_dates"]) if r["n_dates"] > 0 else "-",
                    }

                v5, v20, v60 = _v(5), _v(20), _v(60)

                print(
                    f"{fname:<10s} {pool:<7s} {period:<4s} "
                    f"{v5['ic']:>8s} {v5['ir']:>7s} {v5['wr']:>7s} "
                    f"{v20['ic']:>8s} {v20['ir']:>7s} {v20['wr']:>7s} "
                    f"{v60['ic']:>8s} {v60['ir']:>7s} {v60['wr']:>7s} "
                    f"{v5['n']:>5s}"
                )
                report_md_lines.append(
                    f"| {fname} | {pool} | {period} | "
                    f"{v5['ic']} | {v5['ir']} | {v5['wr']} | "
                    f"{v20['ic']} | {v20['ir']} | {v20['wr']} | "
                    f"{v60['ic']} | {v60['ir']} | {v60['wr']} | "
                    f"{v5['n']} |"
                )

    # ── Save reports ─────────────────────────────────────────────────────
    csv_path = REPORT_DIR / "smart_money_ic.csv"
    md_path = REPORT_DIR / "smart_money_ic.md"

    df_r.to_csv(csv_path, index=False)
    md_path.write_text("\n".join(report_md_lines))

    total_elapsed = time.time() - t_start
    print(f"\nReports saved to {csv_path}")
    print(f"               {md_path}")
    print(f"Total time: {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()
