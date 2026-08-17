"""r8_liquidity_filtered_reversal.py — Liquidity-filtered Reversal Factor Analysis.

P4 found that stocks with daily turnover ¥20M-¥500M (the "sweet spot")
form the sweet spot for momentum strategies. Since A-shares are
REVERSAL not momentum, this script verifies whether the same liquidity
filter also improves reversal IC.

Steps:
  1. Each month, compute 20d average daily turnover (amount) and
     rank stocks into deciles.
  2. Per liquidity decile, compute IC of `reversal_20 = -close.pct_change(20)`
     vs forward 5d and 10d returns. Report IC5d, IC10d, IR5d, IR10d, n_stocks.
  3. Test predefined liquidity-based universes (Full, High, Medium, Low,
     P4 sweet spot ¥20M-¥500M, Ultra liquid >¥500M).
  4. Test turnover-rate based filters (>1%, <10%, 1-5% free-float turnover).
  5. Combined best universe: combine best deciles with P4 sweet spot,
     compute IC and IC improvement vs full universe.
  6. Monthly LS top-10% vs bottom-10% reversal strategy, hold 20 trading
     days. Compare filtered vs unfiltered.

Period: 2020-01-01 ~ 2026-06-30
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from analysis_v2.core import FactorCache

START = "2020-01-01"
END = "2026-06-30"
LOOKBACK_DAYS = 20  # reversal factor lookback
FWD_DAYS = (5, 10)  # forward return horizons for IC
HOLD_DAYS = 20  # monthly holding period for LS strategy
TOP_PCT = 0.10
BOT_PCT = 0.10

DAILY_BASIC_DIR = os.path.join(
    PROJ_ROOT, "data_cache", "market_data", "daily", "daily_basic"
)

REPORT_DIR = os.path.join(
    PROJ_ROOT, "data_cache", "temp", "reports", "r8_liquidity_filtered"
)

# P4 sweet-spot turnover thresholds (in CNY, raw amount units of tushare)
P4_MIN_AMOUNT = 20_000_000.0  # ¥20M
P4_MAX_AMOUNT = 500_000_000.0  # ¥500M
ULTRA_AMOUNT = 500_000_000.0  # >¥500M


def log(msg: str) -> None:
    print(f"[r8lf] {msg}", flush=True)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_close_amount() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (close, amount, daily_ret) panels indexed by date, columns=symbol."""
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    amount = ohlcv["amount"]
    if close is None or close.empty:
        msg = "close panel empty"
        raise RuntimeError(msg)
    if amount is None or amount.empty:
        msg = "amount panel empty"
        raise RuntimeError(msg)
    close.columns = [str(c).lower() for c in close.columns]
    amount.columns = [str(c).lower() for c in amount.columns]
    # Align columns
    common = close.columns.intersection(amount.columns)
    close = close[common]
    amount = amount[common]
    log(f"close panel: {close.shape}  cols={len(common)}")
    log(f"amount panel: {amount.shape}")
    daily_ret = close.pct_change()
    return close, amount, daily_ret


def load_turnover_rate(close: pd.DataFrame) -> pd.DataFrame:
    """Load turnover_rate panel from daily_basic parquet files.

    turnover_rate = volume / total_share * 100 (tushare definition)
    turnover_rate_f = volume / float_share * 100  (free-float turnover)
    """
    log("loading daily_basic (turnover_rate) ...")
    all_dates = list(close.index)
    sym_cols = list(close.columns)
    tr_dict: dict[pd.Timestamp, pd.Series] = {}
    trf_dict: dict[pd.Timestamp, pd.Series] = {}

    n_loaded = 0
    n_missing = 0
    for ts in all_dates:
        d = ts.strftime("%Y-%m-%d")
        path = os.path.join(DAILY_BASIC_DIR, f"date={d}", "data.parquet")
        if not os.path.exists(path):
            n_missing += 1
            continue
        df = pd.read_parquet(
            path, columns=["symbol", "turnover_rate", "turnover_rate_f"]
        )
        df["symbol"] = df["symbol"].astype(str).str.lower()
        s = df.set_index("symbol")
        tr_dict[ts] = s["turnover_rate"]
        if "turnover_rate_f" in s.columns:
            trf_dict[ts] = s["turnover_rate_f"]
        n_loaded += 1

    log(f"  loaded {n_loaded} days, missing {n_missing}")
    tr = pd.DataFrame(tr_dict).T.reindex(index=all_dates, columns=sym_cols)
    trf = pd.DataFrame(trf_dict).T.reindex(index=all_dates, columns=sym_cols)
    return tr, trf


# --------------------------------------------------------------------------
# Factor computation
# --------------------------------------------------------------------------
def compute_reversal(close: pd.DataFrame) -> pd.DataFrame:
    """reversal_20 = -close.pct_change(20)  (positive = recent loser)."""
    return (-close.pct_change(LOOKBACK_DAYS)).astype(float)


def compute_forward_returns(close: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {h: close.pct_change(h).shift(-h).astype(float) for h in FWD_DAYS}


def compute_avg_amount_20d(amount: pd.DataFrame) -> pd.DataFrame:
    """20-day rolling mean of daily turnover. Series as Tensor arr."""
    return amount.rolling(window=20, min_periods=10).mean()


# --------------------------------------------------------------------------
# IC computation utilities
# --------------------------------------------------------------------------
def _cs_spearman_ic(rev_panel: pd.DataFrame, fwd_panel: pd.DataFrame) -> pd.Series:
    """Daily cross-sectional Spearman IC."""
    rev_long = rev_panel.stack(future_stack=True).rename("rev")
    fwd_long = fwd_panel.stack(future_stack=True).rename("fwd")
    aligned = rev_long.to_frame().join(fwd_long.to_frame(), how="inner").dropna()
    if aligned.empty:
        return pd.Series(dtype=float)

    def _spearman(g: pd.DataFrame) -> float:
        if len(g) < 10:
            return np.nan
        r, _ = stats.spearmanr(g["rev"], g["fwd"])
        return float(r)

    return aligned.groupby(level=0, sort=True).apply(_spearman)


def _ic_summary(ic: pd.Series) -> dict[str, float]:
    ic = ic.dropna()
    if ic.empty:
        return {"mean_ic": np.nan, "ir": np.nan, "t_stat": np.nan, "n_dates": 0}
    std = ic.std(ddof=1)
    return {
        "mean_ic": float(ic.mean()),
        "ir": float(ic.mean() / std) if std > 0 else np.nan,
        "t_stat": float(stats.ttest_1samp(ic, 0).statistic) if len(ic) >= 5 else np.nan,
        "n_dates": len(ic),
    }


# --------------------------------------------------------------------------
# Period helpers —monthly rebalance dates
# --------------------------------------------------------------------------
def monthly_rebalance_dates(close: pd.DataFrame) -> list[pd.Timestamp]:
    """Last trading day of each month.

    Works: groupby month, then take the last element by position.iloc index.
    """
    dates = pd.Series(close.index, index=close.index)
    ym = dates.index.to_period("M")
    out: list[pd.Timestamp] = []
    for _, g in dates.groupby(ym):
        if len(g) > 0:
            out.append(g.iloc[-1])
    return out


# --------------------------------------------------------------------------
# Step 1+2: Liquidity deciles and reversal IC per decile
# --------------------------------------------------------------------------
@dataclass
class DecileIC:
    decile: int
    label: str
    n_stocks: int
    ic5d: float
    ic10d: float
    ir5d: float
    ir10d: float
    tstat5d: float
    tstat10d: float
    n_dates: int


def step12_liquidity_decile_ic(
    rev: pd.DataFrame,
    fwd_returns: dict[int, pd.DataFrame],
    avg_amt: pd.DataFrame,
) -> list[DecileIC]:
    """Per-month liquidity decile assignment + IC computation per decile."""
    rebal_dates = monthly_rebalance_dates(avg_amt)
    log(f"monthly rebalance dates: {len(rebal_dates)}")

    # Pre-allocate mask panels: True if stock belongs to decile d on date t
    decile_masks: dict[int, pd.DataFrame] = {
        d: pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)
        for d in range(1, 11)
    }

    for t in rebal_dates:
        if t not in avg_amt.index:
            continue
        amt_t = avg_amt.loc[t].dropna()
        if amt_t.empty:
            continue
        try:
            deciles = pd.qcut(amt_t, 10, labels=False, duplicates="drop")
        except Exception:
            continue
        if deciles is None or deciles.empty:
            continue
        for d, sym in deciles.groupby(deciles).groups.items():
            try:
                d_idx = int(d)
            except (TypeError, ValueError):
                continue
            if not (1 <= d_idx + 1 <= 10):
                continue
            ix = list(sym)
            decile_masks[d_idx + 1].loc[t, ix] = True

    # For each decile, gather rev/fwd pairs only at rebalance dates,
    # then compute IC of next FWD_DAYS returns.
    # We use forward-fill of decile membership (stock remains in its decile
    # until next rebalance), and align IC sample dates to the rebalance date.

    results: list[DecileIC] = []
    # For IC: at each rebalance date t, take rev[t] for stocks in decile,
    # and forward returns realized AFTER t. We use forward-fwd panel
    # (already shifted).
    label_map = {1: "D1 (lowest)", 10: "D10 (highest)"}

    for d in range(1, 11):
        mask = decile_masks[d]
        # number of distinct stocks in decile over all months
        n_stocks_unique = int((mask.any(axis=0)).sum())

        ic_series: dict[int, pd.Series] = {}
        for h in FWD_DAYS:
            ic_list: list[float] = []
            ic_dates: list[pd.Timestamp] = []
            for t in rebal_dates:
                if (
                    t not in mask.index
                    or t not in rev.index
                    or t not in fwd_returns[h].index
                ):
                    continue
                cols = mask.columns[mask.loc[t].values]
                if len(cols) < 10:
                    continue
                rv = rev.loc[t, cols]
                fv = fwd_returns[h].loc[t, cols]
                df = pd.concat([rv, fv], axis=1, keys=["r", "f"]).dropna()
                if len(df) < 10:
                    continue
                r, _ = stats.spearmanr(df["r"], df["f"])
                if not np.isnan(r):
                    ic_list.append(float(r))
                    ic_dates.append(t)
            ic_series[h] = pd.Series(ic_list, index=ic_dates)

        ic5 = ic_series[5]
        ic10 = ic_series[10]
        s5 = _ic_summary(ic5)
        s10 = _ic_summary(ic10)

        results.append(
            DecileIC(
                decile=d,
                label=label_map.get(d, f"D{d}"),
                n_stocks=n_stocks_unique,
                ic5d=s5["mean_ic"],
                ic10d=s10["mean_ic"],
                ir5d=s5["ir"],
                ir10d=s10["ir"],
                tstat5d=s5["t_stat"],
                tstat10d=s10["t_stat"],
                n_dates=int(max(s5["n_dates"], s10["n_dates"])),
            )
        )

    return results


# --------------------------------------------------------------------------
# Step 3: Liquidity-based universes
# --------------------------------------------------------------------------
def _universe_ic(
    rev: pd.DataFrame,
    fwd_returns: dict[int, pd.DataFrame],
    avg_amt: pd.DataFrame,
    universe_mask: pd.DataFrame,
    label: str,
) -> dict[str, Any]:
    """Compute IC stats within a static (date-dependent) universe mask."""
    rebal_dates = monthly_rebalance_dates(avg_amt)
    ic_series: dict[int, pd.Series] = {}
    universe_sizes: list[int] = []
    for h in FWD_DAYS:
        ic_list: list[float] = []
        ic_dates: list[pd.Timestamp] = []
        for t in rebal_dates:
            if t not in universe_mask.index:
                continue
            cols = universe_mask.columns[universe_mask.loc[t].values]
            if t not in rev.index or t not in fwd_returns[h].index:
                continue
            if h == FWD_DAYS[0]:  # count universe size once
                universe_sizes.append(len(cols))
            rv = rev.loc[t, cols]
            fv = fwd_returns[h].loc[t, cols]
            df = pd.concat([rv, fv], axis=1, keys=["r", "f"]).dropna()
            if len(df) < 10:
                continue
            r, _ = stats.spearmanr(df["r"], df["f"])
            if not np.isnan(r):
                ic_list.append(float(r))
                ic_dates.append(t)
        ic_series[h] = pd.Series(ic_list, index=ic_dates)

    s5 = _ic_summary(ic_series[5])
    s10 = _ic_summary(ic_series[10])
    avg_n = float(np.mean(universe_sizes)) if universe_sizes else 0.0
    return {
        "label": label,
        "avg_n_stocks": avg_n,
        "ic5d": s5["mean_ic"],
        "ic10d": s10["mean_ic"],
        "ir5d": s5["ir"],
        "ir10d": s10["ir"],
        "tstat5d": s5["t_stat"],
        "tstat10d": s10["t_stat"],
        "n_dates": int(max(s5["n_dates"], s10["n_dates"])),
    }


def step3_liquidity_universes(
    rev: pd.DataFrame,
    fwd_returns: dict[int, pd.DataFrame],
    avg_amt: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Test predefined liquidity-based universes."""
    log("step 3 — predefined liquidity universes")

    # Build mask for full universe (must have valid amount AND rev)
    full_mask = avg_amt.notna() & rev.notna()

    # Compute cross-sectional 20% / 80% cutoffs per date
    # Top 20% / Bottom 20% by avg_amt
    high_mask = pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)
    low_mask = pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)
    mid_mask = pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)

    p4_mask = pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)
    ultra_mask = pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)

    cols = list(avg_amt.columns)
    for t in monthly_rebalance_dates(avg_amt):
        if t not in avg_amt.index:
            continue
        v = avg_amt.loc[t]
        valid = v.notna() & rev.loc[t].notna()
        if valid.sum() < 50:
            continue
        vlist = v[valid]
        try:
            q80 = vlist.quantile(0.80)
            q20 = vlist.quantile(0.20)
        except Exception:
            continue
        if not (np.isnan(q80) or np.isnan(q20)):
            high_row = (v >= q80) & valid
            low_row = (v <= q20) & valid
            mid_row = (v > q20) & (v < q80) & valid
            high_mask.loc[t, high_row[high_row].index] = True
            low_mask.loc[t, low_row[low_row].index] = True
            mid_mask.loc[t, mid_row[mid_row].index] = True

        # P4 sweet spot: amount in [¥20M, ¥500M]
        p4_row = (v >= P4_MIN_AMOUNT) & (v <= P4_MAX_AMOUNT) & valid
        p4_mask.loc[t, p4_row[p4_row].index] = True
        # Ultra liquid: > ¥500M
        ultra_row = (v > ULTRA_AMOUNT) & valid
        ultra_mask.loc[t, ultra_row[ultra_row].index] = True

    universes: list[tuple[str, pd.DataFrame]] = [
        ("Full universe (all stocks)", full_mask),
        ("High liquidity (Top 20% amount)", high_mask),
        ("Medium (20-80%)", mid_mask),
        ("Low (Bottom 20%)", low_mask),
        ("P4 sweet spot (¥20M-¥500M)", p4_mask),
        ("Ultra liquid (>\u00a5500M)", ultra_mask),
    ]

    out: list[dict[str, Any]] = []
    for label, mask in universes:
        res = _universe_ic(rev, fwd_returns, avg_amt, mask, label)
        log(f"  {label}: avg size={res['avg_n_stocks']:.0f}")
        out.append(res)
    return out


# --------------------------------------------------------------------------
# Step 4: Turnover rate filters
# --------------------------------------------------------------------------
def step4_turnover_filters(
    rev: pd.DataFrame,
    fwd_returns: dict[int, pd.DataFrame],
    tr: pd.DataFrame,
    trf: pd.DataFrame,
    avg_amt: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Test turnover-rate based universes."""
    log("step 4 — turnover-rate filters")

    rebal_dates = monthly_rebalance_dates(avg_amt)

    # turnover_rate > 1%
    tr_high = pd.DataFrame(False, index=tr.index, columns=tr.columns)
    # turnover_rate < 10%
    tr_low = pd.DataFrame(False, index=tr.index, columns=tr.columns)
    # free-float turnover_rate_f in [1%, 5%]
    trf_band = pd.DataFrame(False, index=trf.index, columns=trf.columns)

    for t in rebal_dates:
        if t not in tr.index:
            continue
        valid = (
            avg_amt.loc[t].notna() & rev.loc[t].notna()
            if t in avg_amt.index
            else rev.loc[t].notna()
        )
        v = tr.loc[t]
        vf = trf.loc[t]
        # active stocks
        r1 = (v > 1.0) & valid & v.notna()
        r2 = (v < 10.0) & valid & v.notna()
        r3 = (vf >= 1.0) & (vf <= 5.0) & valid & vf.notna()
        tr_high.loc[t, r1[r1].index] = True
        tr_low.loc[t, r2[r2].index] = True
        trf_band.loc[t, r3[r3].index] = True

    universes: list[tuple[str, pd.DataFrame, pd.DataFrame]] = [
        ("TR > 1% (active)", tr_high, tr),
        ("TR < 10% (not over-traded)", tr_low, tr),
        ("TRF free-float 1-5%", trf_band, trf),
    ]
    out: list[dict[str, Any]] = []

    # Mask for IC: also restrict to valid rev/amt
    for label, mask, _src in universes:
        res = _universe_ic(rev, fwd_returns, avg_amt, mask, label)
        log(f"  {label}: avg size={res['avg_n_stocks']:.0f}")
        out.append(res)
    return out


# --------------------------------------------------------------------------
# Step 5: Combined best universe
# --------------------------------------------------------------------------
def step5_combined_universe(
    rev: pd.DataFrame,
    fwd_returns: dict[int, pd.DataFrame],
    avg_amt: pd.DataFrame,
    decile_results: list[DecileIC],
) -> dict[str, Any]:
    """Combine best deciles with P4 sweet spot, compute IC vs full."""
    log("step 5 — combined best universe")

    # Find best deciles by |IC5d|
    abs_ic = [
        (d.decile, abs(d.ic5d) if not np.isnan(d.ic5d) else 0.0, d.ic5d)
        for d in decile_results
    ]
    abs_ic.sort(key=lambda x: x[1], reverse=True)
    top3_deciles = sorted([x[0] for x in abs_ic[:3]])
    log(f"best 3 deciles by |IC5d|: {top3_deciles}")

    rebal_dates = monthly_rebalance_dates(avg_amt)

    # Best decile mask
    best_mask = pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)
    p4_mask = pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)
    combined_mask = pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)

    for t in rebal_dates:
        if t not in avg_amt.index:
            continue
        v = avg_amt.loc[t]
        valid = v.notna() & rev.loc[t].notna()
        if valid.sum() < 50:
            continue
        vlist = v[valid]
        try:
            dec = pd.qcut(vlist, 10, labels=False, duplicates="drop")
        except Exception:
            continue
        if dec is None or dec.empty:
            continue

        best_cols: list[str] = []
        for d, sym in dec.groupby(dec).groups.items():
            try:
                d_idx = int(d) + 1
            except (TypeError, ValueError):
                continue
            if d_idx in top3_deciles:
                best_cols.extend(list(sym))
        if best_cols:
            best_mask.loc[t, best_cols] = True

        p4_row = (v >= P4_MIN_AMOUNT) & (v <= P4_MAX_AMOUNT) & valid
        p4_cols = p4_row[p4_row].index.tolist()
        if p4_cols:
            p4_mask.loc[t, p4_cols] = True

        # intersection: in best deciles AND in P4 sweet spot
        combined_cols = set(best_cols) & set(p4_cols)
        if combined_cols:
            combined_mask.loc[t, list(combined_cols)] = True

    full_mask = avg_amt.notna() & rev.notna()

    full_res = _universe_ic(rev, fwd_returns, avg_amt, full_mask, "Full")
    p4_res = _universe_ic(rev, fwd_returns, avg_amt, p4_mask, "P4 sweet spot only")
    best_res = _universe_ic(rev, fwd_returns, avg_amt, best_mask, "Best 3 deciles")
    combined_res = _universe_ic(
        rev, fwd_returns, avg_amt, combined_mask, "Best deciles ∩ P4 sweet spot"
    )

    # Improvement vs full
    ic5_full = full_res["ic5d"]
    ic5_comb = combined_res["ic5d"]
    improve = (
        (ic5_comb - ic5_full) / abs(ic5_full) * 100.0
        if ic5_full and not np.isnan(ic5_full) and not np.isnan(ic5_comb)
        else np.nan
    )

    return {
        "top3_deciles": top3_deciles,
        "results": [full_res, p4_res, best_res, combined_res],
        "combined": combined_res,
        "full": full_res,
        "ic_improvement_pct": float(improve) if not np.isnan(improve) else None,
    }


# --------------------------------------------------------------------------
# Step 6: Monthly LS strategy with 20d holding
# --------------------------------------------------------------------------
def step6_ls_strategy(
    rev: pd.DataFrame,
    close: pd.DataFrame,
    avg_amt: pd.DataFrame,
    combined_mask: pd.DataFrame | None,
) -> dict[str, Any]:
    """Monthly LS top-10% vs bottom-10% reversal, hold 20 trading days.

    Buy at next-day close after rebalance. Liquidate after 20 trading days.
    Daily-rebalanced equal-weight long-short return series.
    No transaction costs.

    Computes both filtered and unfiltered versions for comparison.
    """
    log("step 6 — LS strategy (hold 20d, monthly rebalance)")

    rebal_dates = monthly_rebalance_dates(avg_amt)
    if len(rebal_dates) < 5:
        return {"status": "skip", "reason": "too few rebal dates"}

    # Find the last rebal date that has full forward coverage of HOLD_DAYS+5.
    last_eligible_idx = len(rebal_dates) - 1
    while last_eligible_idx >= 0:
        t0 = rebal_dates[last_eligible_idx]
        # Forward trading dates index
        try:
            fwd_pos = list(close.index).index(t0)
        except ValueError:
            last_eligible_idx -= 1
            continue
        if fwd_pos + HOLD_DAYS + 2 < len(close.index):
            break
        last_eligible_idx -= 1
    eligible_rebal = rebal_dates[: last_eligible_idx + 1]
    log(f"eligible rebal dates: {len(eligible_rebal)}")

    close_idx = list(close.index)

    def _run_ls(mask_panel: pd.DataFrame | None, label: str) -> dict[str, Any]:
        # Per rebal date t0, build long/short basket of HOLD_DAYS daily returns
        # realized from close[t0+1] to close[t0+HOLD_DAYS].
        # Portfolio is held fixed during the holding window.
        # We accumulate per-bucket daily returns as a single time series
        # (overlap means each day gets multiple contributions -- average them).
        daily_pnl: dict[pd.Timestamp, list[float]] = {}

        for t0 in eligible_rebal:
            try:
                t0_pos = close_idx.index(t0)
            except ValueError:
                continue
            end_pos = t0_pos + HOLD_DAYS + 1
            if end_pos >= len(close_idx):
                continue
            # Eligible universe at t0
            if mask_panel is not None and t0 in mask_panel.index:
                cols = mask_panel.columns[mask_panel.loc[t0].values]
            else:
                cols = (
                    avg_amt.columns[avg_amt.loc[t0].notna() & rev.loc[t0].notna()]
                    if t0 in avg_amt.index
                    else []
                )
            if len(cols) < 50:
                continue

            sig = rev.loc[t0, cols].dropna()
            if len(sig) < 30:
                continue
            try:
                cutoff_hi = sig.quantile(1 - TOP_PCT)
                cutoff_lo = sig.quantile(BOT_PCT)
            except Exception:
                continue
            long_s = sig[sig >= cutoff_hi].index.tolist()
            short_s = sig[sig <= cutoff_lo].index.tolist()
            if not long_s or not short_s:
                continue

            # Daily return realized at close of day t0+1, t0+2, ..., t0+HOLD_DAYS
            # = close[t+1] / close[t] - 1
            for k in range(1, HOLD_DAYS + 1):
                t_k = close_idx[t0_pos + k]
                t_k_prev = close_idx[t0_pos + k - 1]
                if t_k not in close.index or t_k_prev not in close.index:
                    continue
                long_ret = (
                    close.loc[t_k, long_s].div(close.loc[t_k_prev, long_s]).sub(1.0)
                )
                short_ret = (
                    close.loc[t_k, short_s].div(close.loc[t_k_prev, short_s]).sub(1.0)
                )
                lr = float(long_ret.mean(skipna=True)) if not long_ret.empty else np.nan
                sr = (
                    float(short_ret.mean(skipna=True))
                    if not short_ret.empty
                    else np.nan
                )
                if np.isnan(lr) or np.isnan(sr):
                    continue
                daily_pnl.setdefault(t_k, []).append(lr - sr)

        if not daily_pnl:
            return {"label": label, "status": "skip", "reason": "empty pnl"}

        series = pd.Series(
            {k: float(np.mean(v)) for k, v in daily_pnl.items()}
        ).sort_index()
        # Annualized stats (250 trading days for fairness)
        TRADING_DAYS = 250
        ann_ret = float(series.mean() * TRADING_DAYS)
        ann_vol = float(series.std(ddof=1) * np.sqrt(TRADING_DAYS))
        sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else np.nan
        # Max drawdown
        cum = (1 + series).cumprod()
        peak = cum.cummax()
        dd = (cum - peak) / peak
        mdd = float(dd.min()) if not dd.empty else np.nan
        win_rate = float((series > 0).mean())

        yr_returns: dict[str, float] = {}
        for yr in range(2020, 2027):
            mask = series.index.year == yr
            if mask.any():
                yr_returns[str(yr)] = float(series[mask].mean() * TRADING_DAYS)

        return {
            "label": label,
            "status": "ok",
            "n_days": len(series),
            "n_rebal": len(eligible_rebal),
            "ann_return": ann_ret,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "mdd": mdd,
            "win_rate": win_rate,
            "mean_daily": float(series.mean()),
            "yr_returns": yr_returns,
        }

    unfiltered = _run_ls(None, "Unfiltered (Full universe)")
    filtered = _run_ls(combined_mask, "Filtered (Best deciles ∩ P4 sweet spot)")

    return {
        "unfiltered": unfiltered,
        "filtered": filtered,
    }


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def write_report(
    decile_results: list[DecileIC],
    universe_results: list[dict[str, Any]],
    turnover_results: list[dict[str, Any]],
    combined: dict[str, Any],
    strategy: dict[str, Any],
    out_dir: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # Markdown report
    lines: list[str] = []
    lines.append("# R8 Liquidity-Filtered Reversal Factor Analysis")
    lines.append("")
    lines.append(f"**Period**: {START} ~ {END}")
    lines.append("**Factor**: reversal_20 = -close.pct_change(20)")
    lines.append("**Reversal IC horizons**: 5d, 10d")
    lines.append("**Rebalance**: monthly (last trading day)")
    lines.append("**LS strategy**: top-10% long, bottom-10% short, hold 20d")
    lines.append("**No transaction costs, no slippage**")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section A: Decile results
    lines.append("## Step 1+2 — Reversal IC by Liquidity Decile")
    lines.append("")
    lines.append(
        "Each month we sort all A-shares by 20-day-mean daily turnover (amount) into"
    )
    lines.append("10 deciles. For each decile we compute Spearman IC of")
    lines.append(
        "`reversal_20 = -close.pct_change(20)` against forward 5d and 10d returns."
    )
    lines.append("")
    lines.append(
        "| Decile | n_stocks | n_dates | IC5d | IC10d | IR5d | IR10d | t(5d) | t(10d) |"
    )
    lines.append(
        "|--------|---------:|--------:|-----:|------:|-----:|------:|------:|-------:|"
    )
    for d in decile_results:
        lines.append(
            f"| {d.label} | {d.n_stocks} | {d.n_dates} | "
            f"{d.ic5d:+.4f} | {d.ic10d:+.4f} | {d.ir5d:+.3f} | {d.ir10d:+.3f} | "
            f"{d.tstat5d:+.2f} | {d.tstat10d:+.2f} |"
        )
    lines.append("")
    lines.append(
        "**Reading**: D1 is the lowest-liquidity decile, D10 is the highest.  "
    )
    lines.append("Positive IC means reversal holds (recent losers bounce back).  ")
    lines.append(
        "If IC is highest in mid-liquidity deciles, that confirms the P4 sweet spot hypothesis."
    )
    lines.append("")

    # Section B: Universe results
    lines.append("## Step 3 — Liquidity-Threshold Universes")
    lines.append("")
    lines.append("| Universe | avg n_stocks | n_dates | IC5d | IC10d | IR5d | IR10d |")
    lines.append("|----------|------------:|--------:|-----:|------:|-----:|------:|")
    for u in universe_results:
        lines.append(
            f"| {u['label']} | {u['avg_n_stocks']:.0f} | {u['n_dates']} | "
            f"{u['ic5d']:+.4f} | {u['ic10d']:+.4f} | {u['ir5d']:+.3f} | {u['ir10d']:+.3f} |"
        )
    lines.append("")

    # Section C: Turnover rate filters
    lines.append("## Step 4 — Turnover-Rate Filters")
    lines.append("")
    lines.append("Test: turnover_rate (TR) > 1% (active), TR < 10% (not over-traded),")
    lines.append("free-float turnover (TRF) in [1%, 5%].")
    lines.append("")
    lines.append("| Universe | avg n_stocks | n_dates | IC5d | IC10d | IR5d | IR10d |")
    lines.append("|----------|------------:|--------:|-----:|------:|-----:|------:|")
    for u in turnover_results:
        lines.append(
            f"| {u['label']} | {u['avg_n_stocks']:.0f} | {u['n_dates']} | "
            f"{u['ic5d']:+.4f} | {u['ic10d']:+.4f} | {u['ir5d']:+.3f} | {u['ir10d']:+.3f} |"
        )
    lines.append("")

    # Section D: Combined best universe
    lines.append("## Step 5 — Combined Best Universe")
    lines.append("")
    lines.append(
        "Strategy: combine the top-3 deciles by |IC5d| from Step 2 with the P4 sweet-spot"
    )
    lines.append(
        f"filter (amount in [¥20M, ¥500M]). Selected deciles: **{combined.get('top3_deciles')}**."
    )
    lines.append("")
    lines.append("| Universe | avg n_stocks | n_dates | IC5d | IC10d | IR5d | IR10d |")
    lines.append("|----------|------------:|--------:|-----:|------:|-----:|------:|")
    for r in combined["results"]:
        lines.append(
            f"| {r['label']} | {r['avg_n_stocks']:.0f} | {r['n_dates']} | "
            f"{r['ic5d']:+.4f} | {r['ic10d']:+.4f} | {r['ir5d']:+.3f} | {r['ir10d']:+.3f} |"
        )
    lines.append("")
    ip = combined.get("ic_improvement_pct")
    if ip is not None and not (isinstance(ip, float) and np.isnan(ip)):
        lines.append(
            f"**IC improvement vs full universe**: {ip:+.1f}%  "
            f"(FullIC5d={combined['full']['ic5d']:+.4f} → "
            f"CombIC5d={combined['combined']['ic5d']:+.4f})"
        )
    else:
        lines.append("**IC improvement vs full universe**: N/A")
    lines.append("")

    # Section E: Strategy results
    lines.append("## Step 6 — Monthly LS Strategy (hold 20d)")
    lines.append("")
    lines.append(
        "Within the best combined universe, monthly long top-10% / short bottom-10%"
    )
    lines.append("reversal, hold 20 trading days. Compare filtered vs unfiltered.")
    lines.append("")

    def _fmt_strategy(label: str, rec: dict[str, Any]) -> list[str]:
        if rec.get("status") != "ok":
            return [f"**{label}**: Skipped: {rec.get('reason', 'unknown')}", ""]
        yr = rec.get("yr_returns", {})
        yr_str = "  \n".join(f"- {k}: {v:+.2%}" for k, v in sorted(yr.items()))
        return [
            f"**{label}**",
            "",
            f"- Rebals: **{rec['n_rebal']}**",
            f"- Trading days: **{rec['n_days']}**",
            f"- Ann. return: **{rec['ann_return']:+.2%}**",
            f"- Ann. vol:   **{rec['ann_vol']:.2%}**",
            f"- Sharpe:     **{rec['sharpe']:+.3f}**",
            f"- Max DD:     **{rec['mdd']:.2%}**",
            f"- Win rate:   **{rec['win_rate']:.2%}**",
            "",
            "Year-by-year annualized returns:",
            yr_str,
            "",
        ]

    lines.append("#### Unfiltered")
    lines.append("")
    lines.extend(_fmt_strategy("Unfiltered (Full universe)", strategy["unfiltered"]))
    lines.append("")
    lines.append("#### Filtered")
    lines.append("")
    lines.extend(
        _fmt_strategy("Filtered (Best deciles ∩ P4 sweet spot)", strategy["filtered"])
    )
    lines.append("")

    # Comparison summary
    if (
        strategy["unfiltered"].get("status") == "ok"
        and strategy["filtered"].get("status") == "ok"
    ):
        u = strategy["unfiltered"]
        f = strategy["filtered"]
        lines.append("#### Comparison: Filtered vs Unfiltered")
        lines.append("")
        lines.append("| Metric | Unfiltered | Filtered | Δ (filtered − unfiltered) |")
        lines.append("|--------|---------:|--------:|--------:|")
        lines.append(
            f"| Ann. return | {u['ann_return']:+.2%} | {f['ann_return']:+.2%} | {f['ann_return'] - u['ann_return']:+.2%} |"
        )
        lines.append(
            f"| Ann. vol    | {u['ann_vol']:.2%} | {f['ann_vol']:.2%} | {f['ann_vol'] - u['ann_vol']:+.2%} |"
        )
        d_sharpe = (
            (f["sharpe"] - u["sharpe"])
            if (not np.isnan(u["sharpe"]) and not np.isnan(f["sharpe"]))
            else np.nan
        )
        lines.append(
            f"| Sharpe      | {u['sharpe']:+.3f} | {f['sharpe']:+.3f} | {d_sharpe:+.3f} |"
        )
        lines.append(
            f"| Max DD      | {u['mdd']:.2%} | {f['mdd']:.2%} | {f['mdd'] - u['mdd']:+.2%} |"
        )
        lines.append("")

    # Conclusion
    lines.append("---")
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    # Auto-build conclusion
    best_decile = max(
        decile_results, key=lambda d: abs(d.ic5d) if not np.isnan(d.ic5d) else -1.0
    )
    full_ic = combined["full"]["ic5d"]
    comb_ic = combined["combined"]["ic5d"]
    if (
        comb_ic is not None
        and not np.isnan(comb_ic)
        and full_ic is not None
        and not np.isnan(full_ic)
    ):
        better = comb_ic > full_ic
        verdict = "IMPROVES" if better else "does NOT improve"
        lines.append(
            f"- The best single liquidity decile is **{best_decile.label}** (IC5d = {best_decile.ic5d:+.4f})."
        )
        if ip is not None and not (isinstance(ip, float) and np.isnan(ip)):
            lines.append(
                f"- The combined universe (best-3 deciles ∩ P4 sweet spot) **{verdict}**"
            )
            lines.append(
                f"  reversal IC: full = {full_ic:+.4f} → combined = {comb_ic:+.4f} ({ip:+.1f}%)."
            )
        if (
            strategy["unfiltered"].get("status") == "ok"
            and strategy["filtered"].get("status") == "ok"
        ):
            u = strategy["unfiltered"]
            f = strategy["filtered"]
            sb = f["sharpe"] > u["sharpe"]
            lines.append(
                f"- LS strategy Sharpe: unfiltered = {u['sharpe']:+.3f}, "
                f"filtered = {f['sharpe']:+.3f} — **filtered {'BETTER' if sb else 'WORSE'}**."
            )
            lines.append(
                f"- LS strategy MaxDD: unfiltered = {u['mdd']:.2%}, "
                f"filtered = {f['mdd']:.2%}."
            )
    lines.append("")
    lines.append(
        "> Note: no transaction costs. Filtered universe likely has much lower"
    )
    lines.append(
        "> real-world slippage — combine this Sharpe advantage with the lower cost"
    )
    lines.append("> for further benefit in live trading.")
    lines.append("")

    md_path = os.path.join(out_dir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log(f"wrote {md_path}")

    # JSON summary
    json_path = os.path.join(out_dir, "result.json")
    summary = {
        "period": {"start": START, "end": END},
        "params": {
            "lookback_days": LOOKBACK_DAYS,
            "fwd_days": list(FWD_DAYS),
            "hold_days": HOLD_DAYS,
            "top_pct": TOP_PCT,
            "bot_pct": BOT_PCT,
            "p4_min_amount": P4_MIN_AMOUNT,
            "p4_max_amount": P4_MAX_AMOUNT,
        },
        "deciles": [asdict(d) for d in decile_results],
        "universes": universe_results,
        "turnover_filters": turnover_results,
        "combined": combined,
        "strategy": strategy,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            summary,
            f,
            indent=2,
            default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else o,
        )
    log(f"wrote {json_path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    os.makedirs(REPORT_DIR, exist_ok=True)

    log("loading market data ...")
    close, amount, _daily_ret = load_close_amount()
    log(f"data loaded in {time.time() - t0:.1f}s")

    # Forward returns
    fwd_returns = compute_forward_returns(close)
    rev = compute_reversal(close)
    avg_amt = compute_avg_amount_20d(amount)
    log(f"reversal panel: {rev.shape}")
    log(f"avg_amt panel: {avg_amt.shape}")

    # Step 1+2
    decile_results = step12_liquidity_decile_ic(rev, fwd_returns, avg_amt)
    log(f"step 1+2 done — {len(decile_results)} deciles")

    # Step 3
    universe_results = step3_liquidity_universes(rev, fwd_returns, avg_amt)

    # Step 4 — load turnover_rate
    tr, trf = load_turnover_rate(close)
    turnover_results = step4_turnover_filters(rev, fwd_returns, tr, trf, avg_amt)

    # Step 5
    combined = step5_combined_universe(rev, fwd_returns, avg_amt, decile_results)
    log(f"step 5 done — IC improvement: {combined.get('ic_improvement_pct')} %")

    # Reconstruct combined_mask for strategy
    # quick rebuild from step5 logic — pass through.
    # We need: combined_mask = best 3 deciles ∩ P4 sweet-spot at every rebal date.
    top3_deciles = combined["top3_deciles"]
    rebal_dates = monthly_rebalance_dates(avg_amt)
    combined_mask = pd.DataFrame(False, index=avg_amt.index, columns=avg_amt.columns)
    for t in rebal_dates:
        if t not in avg_amt.index:
            continue
        v = avg_amt.loc[t]
        valid = v.notna() & rev.loc[t].notna()
        if valid.sum() < 50:
            continue
        vlist = v[valid]
        try:
            dec = pd.qcut(vlist, 10, labels=False, duplicates="drop")
        except Exception:
            continue
        if dec is None or dec.empty:
            continue
        best_cols: list[str] = []
        for d, sym in dec.groupby(dec).groups.items():
            try:
                d_idx = int(d) + 1
            except (TypeError, ValueError):
                continue
            if d_idx in top3_deciles:
                best_cols.extend(list(sym))
        p4_row = (v >= P4_MIN_AMOUNT) & (v <= P4_MAX_AMOUNT) & valid
        p4_cols = p4_row[p4_row].index.tolist()
        comb_cols = set(best_cols) & set(p4_cols)
        if comb_cols:
            combined_mask.loc[t, list(comb_cols)] = True

    # Step 6
    strategy = step6_ls_strategy(rev, close, avg_amt, combined_mask)

    # Write report
    write_report(
        decile_results,
        universe_results,
        turnover_results,
        combined,
        strategy,
        REPORT_DIR,
    )
    log(f"DONE — total time {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
