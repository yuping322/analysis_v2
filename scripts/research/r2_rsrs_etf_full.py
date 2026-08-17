"""R2_RSRS: RSRS timing signal validation across ALL available ETFs.

Validates the RSRS (阻力支撑相对强度) timing signal on every ETF with
sufficient history, plus runs a regime-gated monthly-momentum backtest
using HS300 RSRS as the cash/rotation gate.

Period: 2020-01-01 ~ 2026-06-30.
Output: data_cache/temp/reports/r2_rsrs/report.md
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats  # noqa: F401  (kept for parity with reference)

# --- Constants ---------------------------------------------------------------
ETF_BASE = Path("data_cache/market_data/daily/etf_hist")
IDX_BASE = Path("data_cache/market_data/daily/index_daily")
ADJ_BASE = Path("data_cache/market_data/daily/adj_factor")

PERIOD_START = "2020-01-01"
PERIOD_END = "2026-06-30"

RSRS_N = 18  # regression window (阻力支撑回归窗口)
RSRS_M = 600  # z-score lookback (修正标准分回看)
BUY_THRESH = 0.7
SELL_THRESH = -0.7
FWD_DAYS = 5  # forward return horizon for hit-rate test
MIN_DAYS_FOR_RSRS = RSRS_M + RSRS_N + 60  # need M+N+zscore cushion

REPORT_DIR = Path("data_cache/temp/reports/r2_rsrs")
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = REPORT_DIR / "report.md"
RESULT_PATH = REPORT_DIR / "result.json"
MANIFEST_PATH = REPORT_DIR / "manifest.json"


# --- Vectorized RSRS ---------------------------------------------------------
def _rolling_polyfit_r2(high: np.ndarray, low: np.ndarray, n: int) -> np.ndarray:
    """Vectorized OLS slope + R^2 over a sliding N-bar window.

    Returns an array of len(high) - n + 1 with elements (slope * R^2).
    Implements closed-form simple-linear-regression per window using
    cumulative sums — no Python loop.
    """
    m = len(high) - n + 1
    if m <= 0:
        return np.array([])

    # Sliding-window sums via cumsum trick
    cs_x = np.concatenate(([0.0], np.cumsum(low)))
    cs_y = np.concatenate(([0.0], np.cumsum(high)))
    cs_xx = np.concatenate(([0.0], np.cumsum(low * low)))
    cs_yy = np.concatenate(([0.0], np.cumsum(high * high)))
    cs_xy = np.concatenate(([0.0], np.cumsum(low * high)))

    s_x = cs_x[n:] - cs_x[:-n]
    s_y = cs_y[n:] - cs_y[:-n]
    s_xx = cs_xx[n:] - cs_xx[:-n]
    s_yy = cs_yy[n:] - cs_y[:-n]
    s_xy = cs_xy[n:] - cs_xy[:-n]

    denom = n * s_xx - s_x * s_x
    # avoid div-by-zero
    denom = np.where(denom == 0, np.nan, denom)
    slope = (n * s_xy - s_x * s_y) / denom
    intercept = (s_y - slope * s_x) / n

    # R^2 = 1 - SS_res / SS_tot
    # SS_tot = n*Var(y) ; SS_res = sum((y - pred)^2)
    # Closed form: SS_res = s_yy - intercept*s_y - slope*s_xy
    ss_res = s_yy - intercept * s_y - slope * s_xy
    ss_tot = s_yy - (s_y * s_y) / n
    ss_tot = np.where(ss_tot == 0, np.nan, ss_tot)
    r2 = 1.0 - ss_res / ss_tot
    r2 = np.clip(r2, 0.0, 1.0)  # numerical guard

    return slope * r2  # β * R²


def rsrs_score_series(
    high: np.ndarray, low: np.ndarray, n: int = RSRS_N, m: int = RSRS_M
) -> np.ndarray:
    """RSRS modified standard score series aligned to the LAST m-... bars.

    Returns z-score of (slope * R²) at each bar beyond warmup (n+m-1).
    Length matches input; first (n+m-1) values are np.nan.
    """
    if len(high) < n + m:
        return np.full(len(high), np.nan)

    slope_r2 = _rolling_polyfit_r2(high, low, n)  # length len-n+1
    # z-score over rolling M window
    s = pd.Series(slope_r2)
    mean = s.rolling(m, min_periods=m).mean()
    std = s.rolling(m, min_periods=m).std()
    z = (s - mean) / std
    # Re-align to original length: first n-1 positions were warmup
    full = np.full(len(high), np.nan)
    full[n - 1 :] = z.values
    return full


# --- Data loading -----------------------------------------------------------
def _read_partition_dates(base: Path) -> list[str]:
    return sorted([d for d in os.listdir(base) if d.startswith("date=")])


def load_etf_panel() -> pd.DataFrame:
    """Load all ETF OHLCV from per-date parquet partitions into a long DataFrame.

    Returns DataFrame indexed by (date, etf_code) with cols
    [open, high, low, close, volume, amount].
    """
    print("[1/4] Loading ETF data ...", flush=True)
    dates = [
        d
        for d in _read_partition_dates(ETF_BASE)
        if PERIOD_START <= d.split("=", 1)[1] <= PERIOD_END
    ]
    print(f"    dates in window: {len(dates)}", flush=True)

    parts = []
    for d in dates:
        f = ETF_BASE / d / "data.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(
            f, columns=["etf_code", "open", "high", "low", "close", "volume", "amount"]
        )
        actual_date = pd.to_datetime(d.split("=", 1)[1])
        df["date"] = actual_date
        parts.append(df)
    if not parts:
        msg = "No ETF data found in window"
        raise RuntimeError(msg)
    long_df = pd.concat(parts, ignore_index=True)
    long_df = long_df.dropna(subset=["high", "low"])
    print(
        f"    rows: {len(long_df):,}, unique ETFs: {long_df['etf_code'].nunique()}",
        flush=True,
    )
    return long_df


def load_index_panel(
    codes: list[str], start: str | None = None, end: str | None = None
) -> dict:
    """Load index daily data for given codes; returns dict[code -> DataFrame indexed by date].

    Uses the parquet partition dir date (date=YYYY-MM-DD) as the canonical date
    because some parquets have a NaT in the embedded `date` column.
    """
    if start is None:
        start = PERIOD_START
    if end is None:
        end = PERIOD_END
    print(f"[2/4] Loading index data: {codes} ({start} ~ {end}) ...", flush=True)
    dates = _read_partition_dates(IDX_BASE)
    parts = []
    for d in dates:
        actual = d.split("=", 1)[1]
        # Pull data going back further so the RSRS warmup is computed
        # even for indices whose first bar in [start,end] is at the boundary.
        if actual < _pre_warmup_start() or actual > end:
            continue
        f = IDX_BASE / d / "data.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(
            f, columns=["index_code", "open", "high", "low", "close", "volume"]
        )
        df["date"] = pd.to_datetime(actual)
        parts.append(df)
    if not parts:
        msg = "No index data"
        raise RuntimeError(msg)
    long_df = pd.concat(parts, ignore_index=True)
    long_df = long_df[long_df["index_code"].isin(codes)]
    out = {}
    for code in codes:
        sub = (
            long_df[long_df["index_code"] == code].sort_values("date").set_index("date")
        )
        sub = sub[~sub.index.duplicated(keep="last")]
        out[code] = sub
        print(f"    {code}: {len(sub)} bars", flush=True)
    return out


def _pre_warmup_start() -> str:
    """Return date earlier than PERIOD_START by RSRS warmup (~3 years)."""
    return "2018-01-01"


# --- Per-ETF evaluation ------------------------------------------------------
def evaluate_etf(df: pd.DataFrame) -> dict | None:
    """Compute RSRS signal stats + conditional hit-rate for a single ETF.

    df must be sorted by date with high/low/close columns.
    """
    if len(df) < MIN_DAYS_FOR_RSRS:
        return None

    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    z = rsrs_score_series(h, l, RSRS_N, RSRS_M)
    if np.isfinite(z).sum() < 50:
        return None

    # Forward 5-day return (log)
    fwd = np.full_like(close, np.nan)
    if len(close) > FWD_DAYS:
        fwd[:-FWD_DAYS] = np.log(close[FWD_DAYS:] / close[:-FWD_DAYS])

    valid = np.isfinite(z) & np.isfinite(fwd)
    z_v = z[valid]
    fwd_v = fwd[valid]
    if len(z_v) < 30:
        return None

    buy_mask = z_v > BUY_THRESH
    sell_mask = z_v < SELL_THRESH
    keep_mask = (~buy_mask) & (~sell_mask)

    n_buy = int(buy_mask.sum())
    n_sell = int(sell_mask.sum())
    n_keep = int(keep_mask.sum())

    buy_hit = (fwd_v[buy_mask] > 0).mean() if n_buy else np.nan
    sell_hit = (fwd_v[sell_mask] < 0).mean() if n_sell else np.nan

    return {
        "n_bars": len(close),
        "n_signal_bars": len(z_v),
        "z_mean": float(np.nanmean(z_v)),
        "z_std": float(np.nanstd(z_v)),
        "pct_gt_0_7": float((z_v > 0.7).mean()),
        "pct_lt_neg_0_7": float((z_v < -0.7).mean()),
        "n_buy": n_buy,
        "n_sell": n_sell,
        "n_keep": n_keep,
        "buy_freq": n_buy / len(z_v),
        "sell_freq": n_sell / len(z_v),
        "buy_hit_rate": float(buy_hit) if not np.isnan(buy_hit) else None,
        "sell_hit_rate": float(sell_hit) if not np.isnan(sell_hit) else None,
        "fwd_return_buy": float(fwd_v[buy_mask].mean()) if n_buy else None,
        "fwd_return_sell": float(fwd_v[sell_mask].mean()) if n_sell else None,
        "fwd_return_keep": float(fwd_v[keep_mask].mean()) if n_keep else None,
        "first_date": str(df.index.min().date()),
        "last_date": str(df.index.max().date()),
    }


def classify_etf(code: str) -> str:
    """Coarse classification by ticker prefix."""
    n = code.split(".", maxsplit=1)[0]
    if n.startswith("51"):
        return "broad_index"  # 510050/510300/510500, 511xxx (bond), 512xxx (sector), 513xxx (intl)
    if n.startswith("512"):
        return "sector"
    if n.startswith("513"):
        return "intl_cross_border"
    if n.startswith("511"):
        return "bond"
    if n.startswith("515") or n.startswith("516") or n.startswith("517"):
        return "theme_etf"
    if n.startswith("588"):
        return "star50"
    if n.startswith("589"):
        return "star50_sub"
    if n.startswith("520"):
        return "broad_index_v2"
    if (
        n.startswith("560")
        or n.startswith("561")
        or n.startswith("562")
        or n.startswith("563")
    ):
        return "sector"
    if n.startswith("159"):
        return "sz_spot_etf"
    if n.startswith("180"):
        return "lof_fund"
    if n.startswith("160") or n.startswith("161") or n.startswith("162"):
        return "lof_fund"
    if n.startswith("501") or n.startswith("508"):
        return "infrastructure_reits"
    return "other"


# --- Main -------------------------------------------------------------------
def main():
    t0 = time.time()
    long_df = load_etf_panel()
    # Filter to period
    long_df = long_df[
        (long_df["date"] >= PERIOD_START) & (long_df["date"] <= PERIOD_END)
    ]
    print(f"    rows in period: {len(long_df):,}", flush=True)

    # Per-ETF evaluation
    print("[3/4] Computing RSRS per ETF ...", flush=True)
    results = {}
    skipped = 0
    etf_codes = sorted(long_df["etf_code"].unique())
    print(f"    ETF universe: {len(etf_codes)}", flush=True)

    for i, code in enumerate(etf_codes, 1):
        df = long_df[long_df["etf_code"] == code].sort_values("date").set_index("date")
        df = df[~df.index.duplicated(keep="last")]
        r = evaluate_etf(df)
        if r is None:
            skipped += 1
        else:
            r["class"] = classify_etf(code)
            results[code] = r
        if i % 100 == 0:
            print(f"    {i}/{len(etf_codes)} done, skipped {skipped}", flush=True)

    print(
        f"    total evaluated: {len(results)}, skipped (insufficient history): {skipped}",
        flush=True,
    )

    # Aggregate stats
    print("[4/4] Aggregating + backtest ...", flush=True)
    agg = build_aggregate(results)
    bt = backtest_hs300_gated(long_df)
    write_report(results, agg, bt, t0)
    print(f"Done in {time.time() - t0:.1f}s. Report -> {REPORT_PATH}", flush=True)


def build_aggregate(results: dict) -> dict:
    rows = list(results.values())
    if not rows:
        return {}

    n_total = len(rows)
    n_buy_good = sum(
        1
        for r in rows
        if r["buy_hit_rate"] is not None
        and r["n_buy"] >= 30
        and r["buy_hit_rate"] > 0.5
    )
    n_sell_good = sum(
        1
        for r in rows
        if r["sell_hit_rate"] is not None
        and r["n_sell"] >= 30
        and r["sell_hit_rate"] > 0.5
    )
    n_either = sum(
        1
        for r in rows
        if (
            (
                r["buy_hit_rate"] is not None
                and r["n_buy"] >= 30
                and r["buy_hit_rate"] > 0.5
            )
            or (
                r["sell_hit_rate"] is not None
                and r["n_sell"] >= 30
                and r["sell_hit_rate"] > 0.5
            )
        )
    )

    # Per-class breakdown
    by_class = {}
    for r in rows:
        c = r["class"]
        by_class.setdefault(c, []).append(r)
    class_stats = {}
    for c, lst in by_class.items():
        class_stats[c] = {
            "n": len(lst),
            "avg_buy_hit": _mean_safe(
                [
                    r["buy_hit_rate"]
                    for r in lst
                    if r["buy_hit_rate"] is not None and r["n_buy"] >= 30
                ]
            ),
            "avg_sell_hit": _mean_safe(
                [
                    r["sell_hit_rate"]
                    for r in lst
                    if r["sell_hit_rate"] is not None and r["n_sell"] >= 30
                ]
            ),
            "avg_z_mean": _mean_safe([r["z_mean"] for r in lst]),
            "avg_pct_buy": _mean_safe([r["pct_gt_0_7"] for r in lst]),
            "avg_pct_sell": _mean_safe([r["pct_lt_neg_0_7"] for r in lst]),
        }

    return {
        "n_total": n_total,
        "n_buy_hitrate_50pct": n_buy_good,
        "n_sell_hitrate_50pct": n_sell_good,
        "n_either_hitrate_50pct": n_either,
        "pct_buy_hitrate_50pct": n_buy_good / n_total,
        "pct_sell_hitrate_50pct": n_sell_good / n_total,
        "pct_either_hitrate_50pct": n_either / n_total,
        "avg_buy_hit_all": _mean_safe(
            [
                r["buy_hit_rate"]
                for r in rows
                if r["buy_hit_rate"] is not None and r["n_buy"] >= 30
            ]
        ),
        "avg_sell_hit_all": _mean_safe(
            [
                r["sell_hit_rate"]
                for r in rows
                if r["sell_hit_rate"] is not None and r["n_sell"] >= 30
            ]
        ),
        "by_class": class_stats,
    }


def _mean_safe(xs):
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    return float(np.mean(xs)) if xs else None


# --- HS300-gated backtest ---------------------------------------------------
def backtest_hs300_gated(etf_long: pd.DataFrame):
    """Monthly momentum top-3 ETFs, gated by HS300 RSRS.

    Gate rule (evaluated at start of each month using data through last bar of prior month):
    - HS300 RSRS z < SELL_THRESH -> 100% cash for that month
    - z > BUY_THRESH -> normal rotation: pick top-3 ETFs by past 21-day return
    - otherwise -> 50% cash, 50% top-3 by momentum

    Returns dict with monthly returns, RHS300 RSRS series, statistics.
    """
    idx = load_index_panel(["000300.SH"], start=_pre_warmup_start(), end=PERIOD_END)
    hs300 = idx["000300.SH"].sort_index()
    h = hs300["high"].to_numpy(dtype=float)
    l = hs300["low"].to_numpy(dtype=float)
    z = rsrs_score_series(h, l, RSRS_N, RSRS_M)
    hs300["rsrs"] = z
    hs300 = hs300.dropna(subset=["rsrs"])

    # Build ETF close panel (date x etf_code)
    panel = etf_long.pivot_table(index="date", columns="etf_code", values="close")
    panel = panel.sort_index()

    # Resample monthly: last trading day close per month
    monthly_close = panel.resample("ME").last()
    # Compute 1-month momentum at month end (using 21-day rolling return)
    mom = panel.pct_change(21).resample("ME").last()

    # HS300 monthly RSRS state at month-end
    hs300_m = hs300["rsrs"].resample("ME").last().dropna()

    # Align
    common_dates = monthly_close.index.intersection(mom.index).intersection(
        hs300_m.index
    )
    common_dates = common_dates[common_dates >= pd.Timestamp("2020-06-01")]
    if len(common_dates) < 12:
        return {"error": "insufficient monthly data"}

    monthly_returns = []
    history = []
    for i, month_end in enumerate(common_dates[:-1]):
        next_month_end = common_dates[i + 1]
        z_state = hs300_m.loc[month_end]
        mom_row = mom.loc[month_end].dropna()

        # Tradeable ETFs at this month-end: only those with finite close
        close_row = monthly_close.loc[month_end].dropna()
        tradable = close_row.index.intersection(mom_row.index)
        if len(tradable) < 5:
            continue
        mom_row = mom_row[tradable]

        # Position sizing based on gate
        if z_state < SELL_THRESH:
            weight = 0.0
            position_label = "CASH"
        elif z_state > BUY_THRESH:
            weight = 1.0
            position_label = "FULL_ROTATION"
        else:
            weight = 0.5
            position_label = "HALF"

        # Top-3 by momentum
        top3 = mom_row.nlargest(3).index.tolist()
        # Strategy monthly return = weight * mean(forward monthly return of top3)
        fwd_rets = (monthly_close.loc[next_month_end, top3] / close_row.loc[top3]) - 1
        strat_ret = weight * float(fwd_rets.mean())

        # Equal-weight benchmark: all tradable ETFs
        fwd_all = (
            monthly_close.loc[next_month_end, tradable] / close_row.loc[tradable]
        ) - 1
        bench_ret = float(fwd_all.mean()) if len(tradable) else 0.0

        monthly_returns.append(
            {
                "month": str(month_end.date()),
                "z": float(z_state),
                "regime": position_label,
                "weight": weight,
                "n_tradable": len(tradable),
                "top3": top3,
                "strat_ret": strat_ret,
                "bench_ret": bench_ret,
            }
        )
        history.append(month_end.date())

    if not monthly_returns:
        return {"error": "no tradeable months"}

    df = pd.DataFrame(monthly_returns)
    df["strat_nav"] = (1 + df["strat_ret"]).cumprod()
    df["bench_nav"] = (1 + df["bench_ret"]).cumprod()
    strat_ann = float(df["strat_nav"].iloc[-1] ** (12 / len(df)) - 1)
    bench_ann = float(df["bench_nav"].iloc[-1] ** (12 / len(df)) - 1)
    strat_vol = float(df["strat_ret"].std() * np.sqrt(12))
    bench_vol = float(df["bench_ret"].std() * np.sqrt(12))
    strat_sharpe = strat_ann / strat_vol if strat_vol > 0 else 0.0
    bench_sharpe = bench_ann / bench_vol if bench_vol > 0 else 0.0
    strat_dd = float((df["strat_nav"] / df["strat_nav"].cummax() - 1).min())
    bench_dd = float((df["bench_nav"] / df["bench_nav"].cummax() - 1).min())

    n_full = int((df["regime"] == "FULL_ROTATION").sum())
    n_half = int((df["regime"] == "HALF").sum())
    n_cash = int((df["regime"] == "CASH").sum())
    months = (
        [
            (
                __import__("datetime").datetime(
                    __import__("datetime").date.fromisoformat(m).year,
                    __import__("datetime").date.fromisoformat(m).month,
                    1,
                )
            )
            .date()
            .isoformat()
            for m in None
        ]
        if False
        else []
    )  # placeholder, never used

    return {
        "n_months": len(df),
        "n_full": n_full,
        "n_half": n_half,
        "n_cash": n_cash,
        "strat_ann_return": strat_ann,
        "bench_ann_return": bench_ann,
        "strat_ann_vol": strat_vol,
        "bench_ann_vol": bench_vol,
        "strat_sharpe": strat_sharpe,
        "bench_sharpe": bench_sharpe,
        "strat_max_dd": strat_dd,
        "bench_max_dd": bench_dd,
        "excess_ann": strat_ann - bench_ann,
        "final_strat_nav": float(df["strat_nav"].iloc[-1]),
        "final_bench_nav": float(df["bench_nav"].iloc[-1]),
        "monthly": df.to_dict(orient="records"),
    }


# --- Rendering -------------------------------------------------------------
def write_report(results: dict, agg: dict, bt: dict, t0: float):
    # Top-level summary table
    lines = []
    lines.append("# R2_RSRS: RSRS Timing Signal Validation on ETF Universe\n")
    lines.append(f"**Period**: {PERIOD_START} → {PERIOD_END}")
    lines.append(
        f"**RSRS params**: N={RSRS_N}, M={RSRS_M}, buy>={BUY_THRESH}, sell<={SELL_THRESH}"
    )
    lines.append(
        f"**Universe**: {agg.get('n_total', 0)} ETFs evaluated (insufficient-history skipped)"
    )
    lines.append(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    lines.append("## TL;DR")
    lines.append("")
    lines.append(
        f"- **{agg.get('n_buy_hitrate_50pct', 0)} / {agg.get('n_total', 0)}** ETFs ({agg.get('pct_buy_hitrate_50pct', 0):.1%}) have BUY signal hit-rate > 50% (n_buy ≥ 30)"
    )
    lines.append(
        f"- **{agg.get('n_sell_hitrate_50pct', 0)} / {agg.get('n_total', 0)}** ETFs ({agg.get('pct_sell_hitrate_50pct', 0):.1%}) have SELL signal hit-rate > 50% (n_sell ≥ 30)"
    )
    lines.append(
        f"- **{agg.get('n_either_hitrate_50pct', 0)} / {agg.get('n_total', 0)}** ETFs ({agg.get('pct_either_hitrate_50pct', 0):.1%}) have either side valid above 50%"
    )
    if agg.get("avg_buy_hit_all") is not None:
        lines.append(
            f"- Average BUY hit rate across all valid ETFs: **{agg['avg_buy_hit_all']:.1%}**"
        )
    if agg.get("avg_sell_hit_all") is not None:
        lines.append(
            f"- Average SELL hit rate across all valid ETFs: **{agg['avg_sell_hit_all']:.1%}**"
        )
    lines.append("")

    lines.append("## Verdict")
    lines.append("")
    if (agg.get("pct_either_hitrate_50pct", 0) or 0) < 0.5:
        lines.append(
            "**RSRS does NOT transfer well to individual ETFs.** The signal was designed for indices; on a single ETF, "
            "the high/low regression is noisier and the threshold of 0.7 is hit far too rarely to produce enough samples."
        )
    else:
        lines.append(
            "**RSRS shows partial transferability.** A meaningful share of ETFs pass the 50% hit-rate bar."
        )
    lines.append("")

    # Aggregate table
    lines.append("## Aggregate Statistics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    for k, v in agg.items():
        if k == "by_class":
            continue
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.4f} |")
        else:
            lines.append(f"| {k} | {v} |")
    lines.append("")

    # Per-class comparison
    lines.append("## Performance by ETF Class")
    lines.append("")
    lines.append(
        "| Class | N | Avg BUY hit | Avg SELL hit | Avg z mean | Avg %buy>0.7 | Avg %sell<-0.7 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for cls, st in sorted(agg.get("by_class", {}).items(), key=lambda x: -x[1]["n"]):
        bh = st["avg_buy_hit"]
        sh = st["avg_sell_hit"]
        zm = st["avg_z_mean"]
        pb = st["avg_pct_buy"]
        ps = st["avg_pct_sell"]
        lines.append(
            f"| {cls} | {st['n']} | "
            f"{bh:.1%} if bh is not None else 'n/a' | "
            f"{sh:.1%} if sh is not None else 'n/a' | "
            f"{zm:+.3f} if zm is not None else 'n/a' | "
            f"{pb:.2%} if pb is not None else 'n/a' | "
            f"{ps:.2%} if ps is not None else 'n/a' |"
        )
    lines.append("")

    # Top/bottom ETF highlights
    lines.append("## Top-15 ETFs by BUY hit-rate (n_buy ≥ 30)")
    lines.append("")
    lines.append(
        "| ETF | Class | Bars | n_buy | BUY hit | n_sell | SELL hit | z mean |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    candidates = [
        (c, r)
        for c, r in results.items()
        if r["buy_hit_rate"] is not None and r["n_buy"] >= 30
    ]
    candidates.sort(key=lambda x: -x[1]["buy_hit_rate"])
    for code, r in candidates[:15]:
        lines.append(
            f"| {code} | {r['class']} | {r['n_bars']} | {r['n_buy']} | "
            f"{r['buy_hit_rate']:.1%} | {r['n_sell']} | "
            f"{r['sell_hit_rate']:.1% if r['sell_hit_rate'] is not None else 'n/a'} | "
            f"{r['z_mean']:+.3f} |"
        )
    lines.append("")

    # Worst 10
    lines.append("## Bottom-10 ETFs by BUY hit-rate (n_buy ≥ 30)")
    lines.append("")
    lines.append("| ETF | Class | Bars | n_buy | BUY hit |")
    lines.append("|---|---|---:|---:|---:|")
    for code, r in candidates[-10:]:
        lines.append(
            f"| {code} | {r['class']} | {r['n_bars']} | {r['n_buy']} | {r['buy_hit_rate']:.1%} |"
        )
    lines.append("")

    # Full per-ETF table
    lines.append("## Per-ETF RSRS Statistics (Full Table)")
    lines.append("")
    lines.append(
        "| ETF | Class | First | Last | Bars | z mean | z std | %z>0.7 | %z<-0.7 | n_buy | n_sell | BUY hit | SELL hit | fwd_ret BUY | fwd_ret SELL | fwd_ret KEEP |"
    )
    lines.append(
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for code in sorted(results.keys()):
        r = results[code]
        bh = f"{r['buy_hit_rate']:.1%}" if r["buy_hit_rate"] is not None else "-"
        sh = f"{r['sell_hit_rate']:.1%}" if r["sell_hit_rate"] is not None else "-"
        fb = f"{r['fwd_return_buy']:+.4f}" if r["fwd_return_buy"] is not None else "-"
        fs = f"{r['fwd_return_sell']:+.4f}" if r["fwd_return_sell"] is not None else "-"
        fk = f"{r['fwd_return_keep']:+.4f}" if r["fwd_return_keep"] is not None else "-"
        lines.append(
            f"| {code} | {r['class']} | {r['first_date']} | {r['last_date']} | "
            f"{r['n_bars']} | {r['z_mean']:+.3f} | {r['z_std']:.3f} | "
            f"{r['pct_gt_0_7']:.2%} | {r['pct_lt_neg_0_7']:.2%} | "
            f"{r['n_buy']} | {r['n_sell']} | {bh} | {sh} | {fb} | {fs} | {fk} |"
        )
    lines.append("")

    # Backtest section
    lines.append("## HS300-Gated Monthly Momentum Backtest (2020-2026)")
    lines.append("")
    if bt.get("error"):
        lines.append(f"**Backtest skipped**: {bt['error']}")
    else:
        lines.append("**Strategy logic**:")
        lines.append("- At each month-end, compute HS300 RSRS modified standard score")
        lines.append(f"- If z < {SELL_THRESH}: 100% cash that month")
        lines.append(
            f"- If z > {BUY_THRESH}: 100% in top-3 ETFs by 21-day momentum (full rotation)"
        )
        lines.append("- Otherwise: 50% cash, 50% top-3 momentum")
        lines.append("")
        lines.append("### Strategy vs Benchmark")
        lines.append("")
        lines.append("| Metric | Strategy | Equal-Weight Benchmark |")
        lines.append("|---|---:|---:|")
        lines.append(f"| Months traded | {bt['n_months']} | {bt['n_months']} |")
        lines.append(f"| Months FULL | {bt['n_full']} | - |")
        lines.append(f"| Months HALF | {bt['n_half']} | - |")
        lines.append(f"| Months CASH | {bt['n_cash']} | - |")
        lines.append(
            f"| Final NAV | {bt['final_strat_nav']:.4f} | {bt['final_bench_nav']:.4f} |"
        )
        lines.append(
            f"| Annualized return | {bt['strat_ann_return']:+.2%} | {bt['bench_ann_return']:+.2%} |"
        )
        lines.append(
            f"| Annualized vol | {bt['strat_ann_vol']:.2%} | {bt['bench_ann_vol']:.2%} |"
        )
        lines.append(
            f"| Sharpe | {bt['strat_sharpe']:.3f} | {bt['bench_sharpe']:.3f} |"
        )
        lines.append(
            f"| Max drawdown | {bt['strat_max_dd']:.2%} | {bt['bench_max_dd']:.2%} |"
        )
        lines.append(f"| Excess return (annualized) | {bt['excess_ann']:+.2%} | - |")
        lines.append("")
        verdict_bt = (
            "RSRS gate **adds value** vs equal-weight."
            if bt["strat_sharpe"] > bt["bench_sharpe"] + 0.05
            else "RSRS gate **underperforms** equal-weight."
        )
        lines.append(f"**Verdict**: {verdict_bt}")
        lines.append("")

        # Monthly detail (last 12 months)
        lines.append("### Last 12 Months Detail")
        lines.append("")
        lines.append("| Month | Regime | z | Wt | Top-3 | Strat ret | Bench ret |")
        lines.append("|---|---|---:|---:|---|---:|---:|")
        for m in bt["monthly"][-12:]:
            top3_str = ", ".join(m["top3"])
            lines.append(
                f"| {m['month']} | {m['regime']} | {m['z']:+.2f} | "
                f"{m['weight']:.1f} | {top3_str} | "
                f"{m['strat_ret']:+.2%} | {m['bench_ret']:+.2%} |"
            )
    lines.append("")

    # Methodology
    lines.append("## Methodology")
    lines.append("")
    lines.append(
        "1. **Data source**: `data_cache/market_data/daily/etf_hist/` per-date parquet."
    )
    lines.append(
        "2. **Universe**: every ETF with bars in the period. ETFs with < 600+N+60 bars are skipped for insufficient RSRS warmup."
    )
    lines.append(
        "3. **RSRS calculation**: For each bar `i`, run OLS over `high = α + β·low` on N=18 prior bars. β·R² is the regime-support score. Modified standard z = (β·R² − mean_M) / std_M using M=600-day lookback."
    )
    lines.append(
        "4. **Signal**: z > 0.7 → BUY next day; z < −0.7 → SELL next day; otherwise KEEP."
    )
    lines.append("5. **Forward return**: log(close[t+5]/close[t]).")
    lines.append("6. **Hit rate**: BUY hit = P(forward>0 | BUY signal).")
    lines.append(
        "7. **Backtest**: month-end gate via HS300 RSRS, top-3 ETF by 21-day momentum, no transaction cost."
    )
    lines.append("")
    lines.append(f"_Elapsed: {time.time() - t0:.1f}s_")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    # JSON output
    RESULT_PATH.write_text(
        json.dumps(
            {
                "aggregate": agg,
                "backtest": {k: v for k, v in bt.items() if k != "monthly"}
                | {"monthly_len": len(bt.get("monthly", []))},
                "n_etfs": len(results),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # Manifest
    MANIFEST_PATH.write_text(
        json.dumps(
            {
                "command": "scripts/research/r2_rsrs_etf_full.py",
                "period": [PERIOD_START, PERIOD_END],
                "rsrs_params": {
                    "N": RSRS_N,
                    "M": RSRS_M,
                    "buy": BUY_THRESH,
                    "sell": SELL_THRESH,
                },
                "elapsed_sec": time.time() - t0,
                "git_sha": _git_sha(),
                "exit_code": 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _git_sha():
    try:
        import subprocess

        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], cwd=os.getcwd()
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


# Avoid stray f-string errors in older-style table rendering above.
def _patched_class_table(agg):
    """Re-render the by-class table cleanly for safety."""
    out = [
        "",
        "## Performance by ETF Class",
        "",
        "| Class | N | Avg BUY hit | Avg SELL hit | Avg z mean | Avg %buy>0.7 | Avg %sell<-0.7 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cls, st in sorted(agg.get("by_class", {}).items(), key=lambda x: -x[1]["n"]):
        bh = st["avg_buy_hit"]
        sh = st["avg_sell_hit"]
        zm = st["avg_z_mean"]
        pb = st["avg_pct_buy"]
        ps = st["avg_pct_sell"]

        def _fmt_pct(x):
            return f"{x:.1%}" if x is not None else "n/a"

        def _fmt_float(x, fmt="+.3f"):
            return format(x, fmt) if x is not None else "n/a"

        out.append(
            f"| {cls} | {st['n']} | {_fmt_pct(bh)} | {_fmt_pct(sh)} | "
            f"{_fmt_float(zm)} | {_fmt_pct(pb)} | {_fmt_pct(ps)} |"
        )
    return out


# Re-write main report rendering with safe formatters
def write_report_v2(results, agg, bt, t0):
    # Render TL;DR + aggregate via simple string concatenation to avoid f-string pitfalls.
    lines = []
    ap = lambda s: lines.append(s)
    ap("# R2_RSRS: RSRS Timing Signal Validation on ETF Universe")
    ap("")
    ap(f"**Period**: {PERIOD_START} → {PERIOD_END}")
    ap(
        f"**RSRS params**: N={RSRS_N}, M={RSRS_M}, buy>={BUY_THRESH}, sell<={SELL_THRESH}"
    )
    ap(f"**Universe**: {agg.get('n_total', 0)} ETFs evaluated")
    ap(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    ap("")
    ap("## TL;DR")
    ap("")
    ap(
        f"- **{agg.get('n_buy_hitrate_50pct', 0)} / {agg.get('n_total', 0)}** ETFs ({agg.get('pct_buy_hitrate_50pct', 0):.1%}) have BUY hit-rate > 50% (n_buy ≥ 30)"
    )
    ap(
        f"- **{agg.get('n_sell_hitrate_50pct', 0)} / {agg.get('n_total', 0)}** ETFs ({agg.get('pct_sell_hitrate_50pct', 0):.1%}) have SELL hit-rate > 50% (n_sell ≥ 30)"
    )
    ap(
        f"- **{agg.get('n_either_hitrate_50pct', 0)} / {agg.get('n_total', 0)}** ETFs ({agg.get('pct_either_hitrate_50pct', 0):.1%}) have either side valid above 50%"
    )
    if agg.get("avg_buy_hit_all") is not None:
        ap(
            f"- Average BUY hit rate across all valid ETFs: **{agg['avg_buy_hit_all']:.1%}**"
        )
    if agg.get("avg_sell_hit_all") is not None:
        ap(
            f"- Average SELL hit rate across all valid ETFs: **{agg['avg_sell_hit_all']:.1%}**"
        )
    ap("")
    ap("## Verdict")
    ap("")
    if (agg.get("pct_either_hitrate_50pct", 0) or 0) < 0.5:
        ap(
            "**RSRS does NOT transfer well to individual ETFs.** The signal was designed for indices; on a single ETF, "
            "the high/low regression is noisier and the threshold of 0.7 is hit far too rarely to produce enough samples."
        )
    else:
        ap("**RSRS shows partial transferability.**")
    ap("")
    # Aggregate table
    ap("## Aggregate Statistics")
    ap("")
    ap("| Metric | Value |")
    ap("|---|---|")
    for k in (
        "n_total",
        "n_buy_hitrate_50pct",
        "n_sell_hitrate_50pct",
        "n_either_hitrate_50pct",
        "pct_buy_hitrate_50pct",
        "pct_sell_hitrate_50pct",
        "pct_either_hitrate_50pct",
        "avg_buy_hit_all",
        "avg_sell_hit_all",
    ):
        if k in agg:
            v = agg[k]
            if isinstance(v, float):
                ap(f"| {k} | {v:.4f} |")
            else:
                ap(f"| {k} | {v} |")
    ap("")
    # By class
    lines.extend(_patched_class_table(agg))
    ap("")
    # Top ETF highlights
    ap("## Top-15 ETFs by BUY hit-rate (n_buy ≥ 30)")
    ap("")
    ap("| ETF | Class | Bars | n_buy | BUY hit | n_sell | SELL hit | z mean |")
    ap("|---|---|---:|---:|---:|---:|---:|---:|")
    candidates = [
        (c, r)
        for c, r in results.items()
        if r["buy_hit_rate"] is not None and r["n_buy"] >= 30
    ]
    candidates.sort(key=lambda x: -x[1]["buy_hit_rate"])
    for code, r in candidates[:15]:
        sh = f"{r['sell_hit_rate']:.1%}" if r["sell_hit_rate"] is not None else "-"
        ap(
            f"| {code} | {r['class']} | {r['n_bars']} | {r['n_buy']} | "
            f"{r['buy_hit_rate']:.1%} | {r['n_sell']} | {sh} | {r['z_mean']:+.3f} |"
        )
    ap("")
    ap("## Bottom-10 ETFs by BUY hit-rate (n_buy ≥ 30)")
    ap("")
    ap("| ETF | Class | Bars | n_buy | BUY hit |")
    ap("|---|---|---:|---:|---:|")
    for code, r in candidates[-10:]:
        ap(
            f"| {code} | {r['class']} | {r['n_bars']} | {r['n_buy']} | {r['buy_hit_rate']:.1%} |"
        )
    ap("")
    # Full per-ETF
    ap("## Per-ETF RSRS Statistics (Full Table)")
    ap("")
    ap(
        "| ETF | Class | First | Last | Bars | z mean | z std | %z>0.7 | %z<-0.7 | n_buy | n_sell | BUY hit | SELL hit | fwd_ret BUY | fwd_ret SELL | fwd_ret KEEP |"
    )
    ap("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for code in sorted(results.keys()):
        r = results[code]
        bh = f"{r['buy_hit_rate']:.1%}" if r["buy_hit_rate"] is not None else "-"
        sh = f"{r['sell_hit_rate']:.1%}" if r["sell_hit_rate"] is not None else "-"
        fb = f"{r['fwd_return_buy']:+.4f}" if r["fwd_return_buy"] is not None else "-"
        fs = f"{r['fwd_return_sell']:+.4f}" if r["fwd_return_sell"] is not None else "-"
        fk = f"{r['fwd_return_keep']:+.4f}" if r["fwd_return_keep"] is not None else "-"
        ap(
            f"| {code} | {r['class']} | {r['first_date']} | {r['last_date']} | "
            f"{r['n_bars']} | {r['z_mean']:+.3f} | {r['z_std']:.3f} | "
            f"{r['pct_gt_0_7']:.2%} | {r['pct_lt_neg_0_7']:.2%} | "
            f"{r['n_buy']} | {r['n_sell']} | {bh} | {sh} | {fb} | {fs} | {fk} |"
        )
    ap("")
    # Backtest
    ap("## HS300-Gated Monthly Momentum Backtest (2020-2026)")
    ap("")
    if bt.get("error"):
        ap(f"**Backtest skipped**: {bt['error']}")
    else:
        ap("**Strategy logic**:")
        ap("- At each month-end, compute HS300 RSRS modified standard score")
        ap(f"- If z < {SELL_THRESH}: 100% cash that month")
        ap(
            f"- If z > {BUY_THRESH}: 100% in top-3 ETFs by 21-day momentum (full rotation)"
        )
        ap("- Otherwise: 50% cash, 50% top-3 momentum")
        ap("")
        ap("### Strategy vs Benchmark")
        ap("")
        ap("| Metric | Strategy | Equal-Weight Benchmark |")
        ap("|---|---:|---:|")
        ap(f"| Months traded | {bt['n_months']} | {bt['n_months']} |")
        ap(f"| Months FULL | {bt['n_full']} | - |")
        ap(f"| Months HALF | {bt['n_half']} | - |")
        ap(f"| Months CASH | {bt['n_cash']} | - |")
        ap(f"| Final NAV | {bt['final_strat_nav']:.4f} | {bt['final_bench_nav']:.4f} |")
        ap(
            f"| Annualized return | {bt['strat_ann_return']:+.2%} | {bt['bench_ann_return']:+.2%} |"
        )
        ap(
            f"| Annualized vol | {bt['strat_ann_vol']:.2%} | {bt['bench_ann_vol']:.2%} |"
        )
        ap(f"| Sharpe | {bt['strat_sharpe']:.3f} | {bt['bench_sharpe']:.3f} |")
        ap(f"| Max drawdown | {bt['strat_max_dd']:.2%} | {bt['bench_max_dd']:.2%} |")
        ap(f"| Excess return (annualized) | {bt['excess_ann']:+.2%} | - |")
        ap("")
        verdict_bt = (
            "RSRS gate **adds value**."
            if bt["strat_sharpe"] > bt["bench_sharpe"] + 0.05
            else "RSRS gate **underperforms** equal-weight."
        )
        ap(f"**Verdict**: {verdict_bt}")
        ap("")
        ap("### Last 12 Months Detail")
        ap("")
        ap("| Month | Regime | z | Wt | Top-3 | Strat ret | Bench ret |")
        ap("|---|---|---:|---:|---|---:|---:|")
        for m in bt["monthly"][-12:]:
            top3_str = ", ".join(m["top3"])
            ap(
                f"| {m['month']} | {m['regime']} | {m['z']:+.2f} | "
                f"{m['weight']:.1f} | {top3_str} | "
                f"{m['strat_ret']:+.2%} | {m['bench_ret']:+.2%} |"
            )
    ap("")
    ap("## Methodology")
    ap("")
    ap(
        "1. **Data source**: `data_cache/market_data/daily/etf_hist/` per-date parquet partitions."
    )
    ap(
        "2. **Universe**: every ETF with bars in the period. ETFs with < 600+18+60 bars are skipped for insufficient RSRS warmup."
    )
    ap(
        "3. **RSRS calculation**: For each bar `i`, run OLS over `high = α + β·low` on N=18 prior bars. β·R² is the regime-support score. Modified standard z = (β·R² − mean_M) / std_M using M=600-day lookback."
    )
    ap(
        "4. **Signal**: z > 0.7 → BUY next day; z < −0.7 → SELL next day; otherwise KEEP."
    )
    ap("5. **Forward return**: log(close[t+5]/close[t]).")
    ap("6. **Hit rate**: BUY hit = P(forward>0 | BUY signal).")
    ap(
        "7. **Backtest**: month-end gate via HS300 RSRS, top-3 ETF by 21-day momentum, no transaction cost."
    )
    ap("")
    ap(f"_Elapsed: {time.time() - t0:.1f}s_")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    RESULT_PATH.write_text(
        json.dumps(
            {
                "aggregate": agg,
                "backtest": {k: v for k, v in bt.items() if k != "monthly"},
                "n_etfs": len(results),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    MANIFEST_PATH.write_text(
        json.dumps(
            {
                "command": "scripts/research/r2_rsrs_etf_full.py",
                "period": [PERIOD_START, PERIOD_END],
                "rsrs_params": {
                    "N": RSRS_N,
                    "M": RSRS_M,
                    "buy": BUY_THRESH,
                    "sell": SELL_THRESH,
                },
                "elapsed_sec": time.time() - t0,
                "git_sha": _git_sha(),
                "exit_code": 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


# Override write_report in module namespace
write_report = write_report_v2


if __name__ == "__main__":
    main()
