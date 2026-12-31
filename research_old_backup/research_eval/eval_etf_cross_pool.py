#!/usr/bin/env python3
"""ETF Trend R² 跨池验证 (csi500, csi1000)

对 csi500 和 csi1000 两个股票池分别评估 etf_trend_r2 和 E1_baseline 的 IC，
并与已有的 hs300 基准对比。

因子:
  - E1_baseline: 波动率排序 (低波 = 高 rank)
  - etf_trend_r2: 滚动 20d 趋势 R² 排序 (高拟合 = 高 rank)

数据: QuantGPT data/stocks/*.parquet
Pool: data/universe/{pool}_*.txt (latest)

IS: 2024-01 → 2025-12 | OOS: 2026-01 → 2026-06
Horizons: 5, 20, 60
IC: cross-sectional Spearman rank per pool x date
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_THIS = Path(__file__).resolve().parents[2] / "scripts" / "research_eval" / Path(__file__).name
_ANALYSIS_V2 = _THIS.parents[2]  # .../analysis_v2
_PROJECT = Path("/Users/fengzhi/Downloads/git2/QuantGPT")

sys.path.insert(0, str(_ANALYSIS_V2))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("eval_etf_cross_pool")

# ── Paths ──────────────────────────────────────────────────────────────
STOCKS_DIR = _PROJECT / "data" / "stocks"
UNIVERSE_DIR = _PROJECT / "data" / "universe"
REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ── Config ─────────────────────────────────────────────────────────────
POOLS = ["csi500", "csi1000"]
HORIZONS = [5, 20, 60]
WINDOW = 20
IS_START, IS_END = "2024-01-01", "2025-12-31"
OOS_START, OOS_END = "2026-01-01", "2026-06-30"
DATA_START = "2023-06-01"
DATA_END = "2026-06-30"

# ── Helpers ────────────────────────────────────────────────────────────


def _load_pool_members(pool: str) -> list[str]:
    patterns = list(UNIVERSE_DIR.glob(f"{pool}_*.txt")) + list(
        UNIVERSE_DIR.glob(f"{pool}_*-*.txt")
    )
    if not patterns:
        logger.warning("No universe files for %s", pool)
        return []
    latest = sorted(patterns, reverse=True)[0]
    with open(latest) as f:
        codes = [line.strip() for line in f if line.strip()]
    logger.info("Pool %s: %d members from %s", pool, len(codes), latest.name)
    return codes


def _load_pool_data(pool: str) -> pd.DataFrame | None:
    codes = _load_pool_members(pool)
    if not codes:
        return None
    code_set = set(codes)
    dfs = []
    start_ts, end_ts = pd.Timestamp(DATA_START), pd.Timestamp(DATA_END)
    for pp in sorted(STOCKS_DIR.glob("*.parquet")):
        fname = pp.stem
        if fname not in code_set:
            continue
        try:
            df = pd.read_parquet(pp, columns=["trade_date", "stock_code", "close"])
        except Exception:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[(df["trade_date"] >= start_ts) & (df["trade_date"] <= end_ts)]
        if df.empty:
            continue
        df["stock_code"] = fname
        dfs.append(df)
    if not dfs:
        return None
    all_df = pd.concat(dfs, ignore_index=True)
    logger.info(
        "Loaded %s: %d stocks, %d rows",
        pool,
        all_df["stock_code"].nunique(),
        len(all_df),
    )
    return all_df


def _to_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    wide = df.pivot_table(
        index="trade_date", columns="stock_code", values=col, aggfunc="last"
    )
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


# ── Factor computation ─────────────────────────────────────────────────


def _trend_r2_wide(close_wide: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    n_stocks = close_wide.shape[1]
    n_dates = close_wide.shape[0]
    results = pd.DataFrame(np.nan, index=close_wide.index, columns=close_wide.columns)

    x_idx = np.arange(window, dtype=float)
    x_mean = x_idx.mean()
    close_arr = close_wide.values

    for j in range(n_stocks):
        col_vals = close_arr[:, j]
        for i in range(window, n_dates):
            y = col_vals[i - window : i]
            mask = np.isfinite(y)
            nf = mask.sum()
            if nf < 5:
                continue
            yc = y[mask] - y[mask].mean()
            xc = x_idx[mask] - x_idx[mask].mean()
            ssx = np.dot(xc, xc)
            ssy = np.dot(yc, yc)
            if ssx < 1e-12 or ssy < 1e-12:
                continue
            num = np.dot(xc, yc)
            results.iloc[i, j] = (num * num) / (ssx * ssy)
    return results


def compute_factors(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cw = _to_wide(df, "close")
    logger.info("Close panel: %d dates x %d stocks", cw.shape[0], cw.shape[1])

    # E1_baseline
    log_ret = np.log(cw / cw.shift(1))
    vol_20d = log_ret.rolling(WINDOW).std() * np.sqrt(250)
    e1 = vol_20d.rank(axis=1, pct=True, ascending=False).fillna(0.5)

    # etf_trend_r2
    r2 = _trend_r2_wide(cw, WINDOW)
    r2_rank = r2.fillna(0).rank(axis=1, pct=True).fillna(0.5)

    return {"E1_baseline": e1, "etf_trend_r2": r2_rank}


# ── IC computation ─────────────────────────────────────────────────────


def _fwd_returns(close_wide: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    lr = np.log(close_wide / close_wide.shift(1))
    parts = []
    for h in horizons:
        fwd = lr.rolling(h).sum().shift(-h)
        s = fwd.stack().reset_index()
        s.columns = ["date", "symbol", "forward_return"]
        s["horizon"] = h
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def _compute_ic(
    factor_df: pd.DataFrame, fwd_returns: pd.DataFrame, horizon: int, factor_name: str
) -> dict:
    fs = factor_df.stack().reset_index()
    fs.columns = ["date", "symbol", "fv"]
    fs["date"] = pd.to_datetime(fs["date"])

    fwd = fwd_returns[fwd_returns["horizon"] == horizon].copy()
    fwd["date"] = pd.to_datetime(fwd["date"])

    mg = fs.merge(fwd, on=["date", "symbol"], how="inner")
    if mg.empty:
        return {
            "factor": factor_name,
            "horizon": horizon,
            "mean_ic": np.nan,
            "ic_ir": np.nan,
            "win_rate": np.nan,
            "n_dates": 0,
        }

    ics = []
    for _, g in mg.groupby("date"):
        if len(g) < 10:
            continue
        c, _ = spearmanr(g["fv"].values, g["forward_return"].values)
        ics.append(c if not np.isnan(c) else 0.0)

    a = np.array(ics)
    mean_ic = float(np.nanmean(a)) if len(a) > 0 else np.nan
    ic_std = float(np.nanstd(a)) if len(a) > 0 else np.nan
    ic_ir = mean_ic / ic_std if ic_std and ic_std > 0 else np.nan
    win_rate = float(np.mean(a > 0)) if len(a) > 0 else np.nan

    return {
        "factor": factor_name,
        "horizon": horizon,
        "mean_ic": mean_ic,
        "ic_ir": ic_ir,
        "win_rate": win_rate,
        "n_dates": len(a),
    }


# ── Main ───────────────────────────────────────────────────────────────


def _val(r, col, default=np.nan):
    if len(r) == 0:
        return default
    return r[col].values[0]


def _fmt(v, fmt):
    if not np.isfinite(v):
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


def main():
    print("=" * 90)
    print("  ETF Trend R² Cross-Pool Validation: csi500 & csi1000")
    print(f"  IS: {IS_START} -> {IS_END}   |   OOS: {OOS_START} -> {OOS_END}")
    print("=" * 90)

    all_results = []

    for pool in POOLS:
        print(f"\n-- Pool: {pool} --")
        df_data = _load_pool_data(pool)
        if df_data is None:
            logger.error("Failed to load data for %s", pool)
            continue
        for label, s, e in [("IS", IS_START, IS_END), ("OOS", OOS_START, OOS_END)]:
            pdf = df_data[
                (df_data["trade_date"] >= s) & (df_data["trade_date"] <= e)
            ].copy()
            if pdf.empty:
                continue
            factors = compute_factors(pdf)
            cw = _to_wide(pdf, "close")
            fwd = _fwd_returns(cw, HORIZONS)
            for name, df_fv in factors.items():
                for h in HORIZONS:
                    r = _compute_ic(df_fv, fwd, h, f"{name}_{label}")
                    r["pool"] = pool
                    all_results.append(r)

    if not all_results:
        logger.error("No results generated")
        sys.exit(1)

    df_r = pd.DataFrame(all_results)
    df_r["period"] = df_r["factor"].str.extract(r"_(IS|OOS)$")
    df_r["factor_base"] = df_r["factor"].str.replace(r"_(IS|OOS)$", "", regex=True)

    print("\n" + "=" * 110)
    print("  CROSS-POOL RESULTS")
    print("=" * 110)
    hdr = (
        f"{'Pool':<10s} {'Factor':<20s} {'P':<4s} "
        f"{'5d IC':>8s} {'5d IR':>7s} {'5d W':>7s} "
        f"{'20d IC':>8s} {'20d IR':>7s} {'20d W':>7s} "
        f"{'60d IC':>8s} {'60d IR':>7s} {'60d W':>7s} {'N':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))

    md = [
        "# ETF Trend R² — Cross-Pool Validation (csi500, csi1000)",
        "",
        f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Periods**: IS={IS_START}->{IS_END}, OOS={OOS_START}->{OOS_END}",
        "**Horizons**: 5d, 20d, 60d",
        "",
        "## Results",
        "",
        "| Pool | Factor | Period | 5d IC | 5d IR | 5d Win | 20d IC | 20d IR | 20d Win | 60d IC | 60d IR | 60d Win | N |",
        "|------|--------|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|",
    ]

    for pool in sorted(df_r["pool"].unique()):
        sp = df_r[df_r["pool"] == pool]
        for fb in sorted(sp["factor_base"].unique()):
            sub = sp[sp["factor_base"] == fb]
            for period in ["IS", "OOS"]:
                row = sub[sub["period"] == period]
                ic5, ic20, ic60 = (
                    row[row["horizon"] == 5],
                    row[row["horizon"] == 20],
                    row[row["horizon"] == 60],
                )
                vs = {
                    "ic5": _fmt(_val(ic5, "mean_ic"), "ic"),
                    "ir5": _fmt(_val(ic5, "ic_ir"), "ir"),
                    "wr5": _fmt(_val(ic5, "win_rate"), "wr"),
                    "ic20": _fmt(_val(ic20, "mean_ic"), "ic"),
                    "ir20": _fmt(_val(ic20, "ic_ir"), "ir"),
                    "wr20": _fmt(_val(ic20, "win_rate"), "wr"),
                    "ic60": _fmt(_val(ic60, "mean_ic"), "ic"),
                    "ir60": _fmt(_val(ic60, "ic_ir"), "ir"),
                    "wr60": _fmt(_val(ic60, "win_rate"), "wr"),
                    "n": _fmt(_val(ic5, "n_dates"), "n"),
                }
                print(
                    f"{pool:<10s} {fb:<20s} {period:<4s} "
                    f"{vs['ic5']:>8s} {vs['ir5']:>7s} {vs['wr5']:>7s} "
                    f"{vs['ic20']:>8s} {vs['ir20']:>7s} {vs['wr20']:>7s} "
                    f"{vs['ic60']:>8s} {vs['ir60']:>7s} {vs['wr60']:>7s} {vs['n']:>5s}"
                )
                md.append(
                    f"| {pool} | {fb} | {period} | {vs['ic5']} | {vs['ir5']} | {vs['wr5']} | "
                    f"{vs['ic20']} | {vs['ir20']} | {vs['wr20']} | {vs['ic60']} | {vs['ir60']} | {vs['wr60']} | {vs['n']} |"
                )

    # HS300 baseline
    bp = _ANALYSIS_V2 / "evaluation" / "reports" / "etf_beta_ic.csv"
    if bp.exists():
        bl = pd.read_csv(bp)
        bl["pool"], bl["period"], bl["factor_base"] = (
            "hs300",
            bl["factor"].str.extract(r"_(IS|OOS)$"),
            bl["factor"].str.replace(r"_(IS|OOS)$", "", regex=True),
        )
        md.append("")
        md.append("## HS300 Baseline (from eval_etf_beta.py)")
        md.append("")
        md.append(
            "| Pool | Factor | Period | 5d IC | 5d IR | 5d Win | 20d IC | 20d IR | 20d Win | 60d IC | 60d IR | 60d Win | N |"
        )
        md.append(
            "|------|--------|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|"
        )
        for fb in sorted(bl["factor_base"].unique()):
            sub = bl[bl["factor_base"] == fb]
            for period in ["IS", "OOS"]:
                row = sub[sub["period"] == period]
                ic5, ic20, ic60 = (
                    row[row["horizon"] == 5],
                    row[row["horizon"] == 20],
                    row[row["horizon"] == 60],
                )
                vsb = {
                    "ic5": _fmt(_val(ic5, "mean_ic"), "ic"),
                    "ir5": _fmt(_val(ic5, "ic_ir"), "ir"),
                    "wr5": _fmt(_val(ic5, "win_rate"), "wr"),
                    "ic20": _fmt(_val(ic20, "mean_ic"), "ic"),
                    "ir20": _fmt(_val(ic20, "ic_ir"), "ir"),
                    "wr20": _fmt(_val(ic20, "win_rate"), "wr"),
                    "ic60": _fmt(_val(ic60, "mean_ic"), "ic"),
                    "ir60": _fmt(_val(ic60, "ic_ir"), "ir"),
                    "wr60": _fmt(_val(ic60, "win_rate"), "wr"),
                    "n": _fmt(_val(ic5, "n_dates"), "n"),
                }
                md.append(
                    f"| hs300 | {fb} | {period} | {vsb['ic5']} | {vsb['ir5']} | {vsb['wr5']} | "
                    f"{vsb['ic20']} | {vsb['ir20']} | {vsb['wr20']} | {vsb['ic60']} | {vsb['ir60']} | {vsb['wr60']} | {vsb['n']} |"
                )

    # Cross-pool comparison table
    md.append("")
    md.append("## Cross-Pool Comparison (20d OOS IC)")
    md.append("")
    md.append("| Pool | E1_baseline 20d OOS | etf_trend_r2 20d OOS |")
    md.append("|------|---------------------|----------------------|")
    comb = pd.concat([df_r, bl], ignore_index=True) if bp.exists() else df_r
    for pn in ["hs300", "csi500", "csi1000"]:
        sp2 = comb[
            (comb["pool"] == pn)
            & (comb["factor"].str.contains("OOS"))
            & (comb["horizon"] == 20)
        ]
        e1v = "-"
        r2v = "-"
        if not sp2.empty:
            e1r = sp2[sp2["factor"].str.contains("E1")]
            r2r = sp2[sp2["factor"].str.contains("trend")]
            if len(e1r):
                e1v = f"{e1r['mean_ic'].values[0]:+.4f}"
            if len(r2r):
                r2v = f"{r2r['mean_ic'].values[0]:+.4f}"
        md.append(f"| {pn} | {e1v} | {r2v} |")

    csv_path = REPORT_DIR / "etf_cross_pool_ic.csv"
    md_path = REPORT_DIR / "etf_cross_pool_ic.md"
    df_r.to_csv(csv_path, index=False)
    md_path.write_text("\n".join(md))
    print(f"\nCSV -> {csv_path}")
    print(f"MD  -> {md_path}")


if __name__ == "__main__":
    main()
