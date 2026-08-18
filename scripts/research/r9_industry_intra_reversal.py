"""R9 - Within-Industry Reversal (20d lookback, monthly rebalance, cross-industry composite)

Does reversal work *within* high-dispersion industries?

Steps:
1. Industry classification (SW L1) per stock via DataSourceContext.get_industry_classification.
2. For each industry (>=50 stocks): within-industry cross-sectional Spearman IC of
   `reversal = -close.pct_change(20)` vs forward 5d returns. Report IC5d, IR5d, t-stat.
3. Top-3 / Bottom-3 industries by |IC5d|.
4. Industry-neutral reversal = raw reversal - within-industry median(reversal).
   Compare IC of raw vs neutralized over the full universe.
5. Within-industry long-short: long top-20% reversal stocks, short bottom-20%,
   equal weight within each side, MONTHLY rebalance. Report AR, Sharpe, MDD per industry.
6. Cross-industry composite: take top-3 industries by L/S Sharpe; within each take top-3
   reversal stocks; equal-weight all 9 positions; report total portfolio AR, Sharpe, MDD.

Period: 2020-01-01 ~ 2026-06-30
Universe: all A-shares with SW L1 classification
Lookback: 20 trading days (1-month reversal)

Output: data_cache/temp/reports/r9_industry_intra_reversal/report.md
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from analysis_v2.core import FactorCache
from analysis_v2.data.context import DataSourceContext

START = "2020-01-01"
END = "2026-06-30"
LOOKBACK_DAYS = 20  # reversal factor lookback (1-month reversal)
FWD_DAYS = 5  # forward return horizon (IC5d only, per task)
MIN_INDUSTRY_STOCKS = 50
LS_TOP_PCT = 0.20  # top-20% reversal stocks (long)
LS_BOT_PCT = 0.20  # bottom-20% reversal stocks (short)
REBALANCE_MONTHLY = True  # task says monthly rebalance

REPORT_DIR = os.path.join(
    PROJ_ROOT, "data_cache", "temp", "reports", "r9_industry_intra_reversal"
)


def log(msg: str) -> None:
    print(f"[r9] {msg}", flush=True)


# ===== Step 1: data loading =====


def load_close_panel() -> pd.DataFrame:
    """Load close price panel via FactorCache. Normalize column names to lowercase."""
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    if close is None or close.empty:
        msg = "close panel is empty"
        raise RuntimeError(msg)
    close.columns = [str(c).lower() for c in close.columns]
    log(f"close panel: {close.shape}  rows={close.index.min()}..{close.index.max()}")
    return close


def load_industry_l1(close: pd.DataFrame) -> pd.Series:
    """Return Series indexed by symbol (lowercase) -> SW L1 industry name."""
    all_syms = list(close.columns)
    log(f"fetching SW L1 for {len(all_syms)} symbols via DataSourceContext ...")
    ds = DataSourceContext.get_data_source()
    raw = ds.get_industry_classification(symbols=all_syms, level="sw_l1")
    if raw is None or raw.empty:
        msg = "industry classification empty"
        raise RuntimeError(msg)
    sym_col = "symbol" if "symbol" in raw.columns else raw.columns[0]
    ind_col = "industry_l1"
    if ind_col not in raw.columns:
        candidates = [
            c
            for c in raw.columns
            if "industry" in str(c).lower() and "l1" in str(c).lower()
        ]
        ind_col = candidates[0] if candidates else "industry"
    mapping = dict(
        zip(
            raw[sym_col].astype(str).str.lower(),
            raw[ind_col].astype(str),
            strict=False,
        )
    )
    s = pd.Series(mapping).rename("industry_l1")
    total = len(all_syms)
    known = s.index.isin([str(sym).lower() for sym in all_syms]).sum()
    log(f"industry mapping: {known} / {total} stocks classified")
    return s


# ===== Step 2: reversal factor + forward returns =====


def compute_reversal_factor(close: pd.DataFrame) -> pd.DataFrame:
    """reversal = -close.pct_change(LOOKBACK_DAYS)  (positive = recent loser)."""
    ret = close.pct_change(LOOKBACK_DAYS)
    return (-ret).astype(float)


def compute_forward_returns(close: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {h: close.pct_change(h).shift(-h) for h in [FWD_DAYS]}


# ===== Step 2 helpers: cross-sectional IC =====


def _cross_sectional_ic(rev_panel: pd.DataFrame, fwd_panel: pd.DataFrame) -> pd.Series:
    """Daily Spearman IC between rev and fwd, across stocks.

    Pandas 3.0 dropped the dropna arg in stack() - use future_stack=True.
    """
    rev_long = rev_panel.stack(future_stack=True).rename("rev")
    fwd_long = fwd_panel.stack(future_stack=True).rename("fwd")
    aligned = rev_long.to_frame().join(fwd_long.to_frame(), how="inner")
    if aligned.empty:
        return pd.Series(dtype=float)
    aligned = aligned.dropna()
    if aligned.empty:
        return pd.Series(dtype=float)

    def _spearman(g: pd.DataFrame) -> float:
        if len(g) < 10:
            return np.nan
        r, _ = stats.spearmanr(g["rev"], g["fwd"])
        return float(r)

    return aligned.groupby(level=0, sort=True).apply(_spearman)


@dataclass
class IndustryIC:
    industry: str
    n_stocks: int
    ic5d: float
    ir5d: float
    tstat5d: float
    n_dates: int


def compute_industry_ic(
    rev: pd.DataFrame,
    fwd_returns: dict[int, pd.DataFrame],
    industry_map: pd.Series,
) -> list[IndustryIC]:
    results: list[IndustryIC] = []

    industries = industry_map.dropna().unique()
    industries = sorted([ind for ind in industries if ind and ind != "nan"])
    log(f"computing IC across {len(industries)} industries ...")

    common_cols = rev.columns
    for ind in industries:
        sym_in_ind = [
            s for s in industry_map[industry_map == ind].index if s in common_cols
        ]
        if len(sym_in_ind) < MIN_INDUSTRY_STOCKS:
            continue

        rev_ind = rev[sym_in_ind]
        fwd_ind = fwd_returns[FWD_DAYS][sym_in_ind]
        ic = _cross_sectional_ic(rev_ind, fwd_ind).dropna()

        if ic.empty:
            continue

        ir = (
            float(ic.mean() / ic.std(ddof=1))
            if len(ic) > 1 and ic.std(ddof=1) > 0
            else np.nan
        )
        t = float(stats.ttest_1samp(ic, 0).statistic) if len(ic) >= 5 else np.nan

        results.append(
            IndustryIC(
                industry=ind,
                n_stocks=len(sym_in_ind),
                ic5d=float(ic.mean()),
                ir5d=ir,
                tstat5d=t,
                n_dates=len(ic),
            )
        )
    return results


# ===== Step 4: industry-neutralization =====


def industry_neutralize(rev: pd.DataFrame, industry_map: pd.Series) -> pd.DataFrame:
    """For each date, subtract the within-industry median of rev (per industry).

    Implementation: align industry_map to columns, then use a per-row loop
    to compute medians and broadcast back.
    """
    cols = list(rev.columns)
    ind_aligned = industry_map.reindex(cols)
    ind_codes = ind_aligned.values

    medians = np.empty_like(rev.values, dtype=float)
    for i in range(rev.shape[0]):
        row = rev.values[i]
        valid = ~np.isnan(row) & ~pd.isna(ind_codes)
        if valid.sum() == 0:
            medians[i] = row
            continue
        uq = np.unique(ind_codes[valid])
        med = np.full(row.shape, np.nan)
        for ic in uq:
            mask = (ind_codes == ic) & ~np.isnan(row)
            if mask.sum() >= 5:
                med[mask] = np.nanmedian(row[mask])
        medians[i] = med
    return rev - pd.DataFrame(medians, index=rev.index, columns=rev.columns)


def compute_overall_ic(
    rev: pd.DataFrame, fwd_returns: dict[int, pd.DataFrame]
) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for h in [FWD_DAYS]:
        ic = _cross_sectional_ic(rev, fwd_returns[h]).dropna()
        out[h] = {
            "mean_ic": float(ic.mean()),
            "ir": float(ic.mean() / ic.std(ddof=1)) if ic.std(ddof=1) > 0 else np.nan,
            "t_stat": float(stats.ttest_1samp(ic, 0).statistic)
            if len(ic) >= 5
            else np.nan,
            "n_dates": len(ic),
        }
    return out


# ===== Step 5: within-industry long-short (monthly rebalance) =====


def _month_end_dates(close_index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Last trading day of each month. Used as signal/rebalance dates."""
    s = pd.Series(close_index, index=close_index)
    return s.groupby([close_index.year, close_index.month]).last().tolist()


def within_industry_ls_monthly(
    rev: pd.DataFrame,
    close: pd.DataFrame,
    industry_map: pd.Series,
    industry: str,
    top_pct: float = LS_TOP_PCT,
    bot_pct: float = LS_BOT_PCT,
) -> dict[str, Any]:
    """Monthly rebalance, within-industry L/S top-/bottom-pct reversal names.

    Signal at close of month-end t. Hold for one month (next month-end to following month-end).
    Return: monthly long-short returns, annualized AR, Sharpe, MDD, etc.
    """
    sym_in = [
        s for s in industry_map[industry_map == industry].index if s in rev.columns
    ]
    if len(sym_in) < 20:
        return {"status": "skip", "reason": "too few stocks", "n": len(sym_in)}

    rev_ind = rev[sym_in]
    close_ind = close[sym_in]

    # Build per-month-end signal DataFrame → next month-end return for each stock
    month_ends = _month_end_dates(close.index)
    # filter month_ends >= rev_ind.index.min()
    rev_min = rev_ind.index.min()
    month_ends = [d for d in month_ends if d >= rev_min]

    if len(month_ends) < 2:
        return {"status": "skip", "reason": "too few month-ends", "n": len(sym_in)}

    # Build long/short tickers and return series.
    # Strategy: at month-end t (signal computed using close data through t),
    # form portfolio at t+1 (next available date). Hold until t+2 (next month-end).
    # Realized return measured from t+1 close to t+2 close.
    # Approximation: use month-end close-to-next-month-end close per pick.

    monthly_ls: list[float] = []
    monthly_ls_dates: list[pd.Timestamp] = []
    long_names_each_month: list[list[str]] = []
    short_names_each_month: list[list[str]] = []
    for i in range(len(month_ends) - 1):
        sig_t = month_ends[i]
        nxt = month_ends[i + 1]
        sig = rev_ind.loc[sig_t].dropna()
        if len(sig) < 10:
            monthly_ls.append(np.nan)
            monthly_ls_dates.append(nxt)
            long_names_each_month.append([])
            short_names_each_month.append([])
            continue
        cutoff_hi = sig.quantile(1 - top_pct)
        cutoff_lo = sig.quantile(bot_pct)
        long_s = sig[sig >= cutoff_hi].index
        short_s = sig[sig <= cutoff_lo].index
        # Use close-to-close return from sig_t to nxt for realized monthly return
        ret_long = (
            close_ind.loc[nxt, long_s].values / close_ind.loc[sig_t, long_s].values
            - 1.0
        )
        ret_short = (
            close_ind.loc[nxt, short_s].values / close_ind.loc[sig_t, short_s].values
            - 1.0
        )
        # Average within long side / short side (equal weight)
        long_avg = np.nanmean(ret_long) if len(ret_long) else np.nan
        short_avg = np.nanmean(ret_short) if len(ret_short) else np.nan
        if np.isnan(long_avg) or np.isnan(short_avg):
            monthly_ls.append(np.nan)
            monthly_ls_dates.append(nxt)
            long_names_each_month.append(list(long_s))
            short_names_each_month.append(list(short_s))
            continue
        monthly_ls.append(float(long_avg - short_avg))
        monthly_ls_dates.append(nxt)
        long_names_each_month.append(list(long_s))
        short_names_each_month.append(list(short_s))

    series = pd.Series(monthly_ls, index=monthly_ls_dates).dropna()
    if series.empty or len(series) < 3:
        return {
            "status": "skip",
            "reason": f"empty ls series (got {len(series)})",
            "n": len(sym_in),
        }

    # Annualized return / vol / Sharpe (monthly compounding)
    n_months = len(series)
    years = n_months / 12.0
    cum = float((1 + series).prod() - 1)
    ann = float((1 + cum) ** (1 / years) - 1) if years > 0 else np.nan
    ann_simple = float(series.mean() * 12)  # arithmetic annualized
    monthly_vol = float(series.std(ddof=1))
    ann_vol = float(monthly_vol * np.sqrt(12))
    sharpe = float(ann / ann_vol) if ann_vol > 0 else np.nan

    # Max drawdown based on cumulative wealth curve
    wealth = (1 + series).cumprod()
    peak = wealth.cummax()
    dd = (wealth / peak) - 1.0
    mdd = float(dd.min())  # negative number

    # Per-year breakdown
    yr_returns: dict[str, float] = {}
    for yr in range(2020, 2027):
        yr_mask = series.index.year == yr
        if yr_mask.any():
            yr_returns[str(yr)] = float(
                (1 + series[yr_mask]).prod() - 1
            )  # real return per year

    return {
        "status": "ok",
        "industry": industry,
        "n_stocks": len(sym_in),
        "n_months": int(n_months),
        "ann_return": ann,  # geometric annualized return
        "ann_return_simple": ann_simple,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "mean_monthly": float(series.mean()),
        "median_monthly": float(series.median()),
        "win_rate": float((series > 0).mean()),
        "mdd": mdd,
        "yr_returns": yr_returns,
        "_long_names": long_names_each_month,
        "_short_names": short_names_each_month,
        "_series": series,
        "_month_ends": month_ends,
    }


# ===== Step 6: cross-industry composite =====


def cross_industry_composite(
    rev: pd.DataFrame,
    close: pd.DataFrame,
    industry_map: pd.Series,
    ls_results: list[dict[str, Any]],
    top_n_industries: int = 3,
    top_n_stocks_per_ind: int = 3,
) -> dict[str, Any]:
    """Take top-N industries by Sharpe. Within each, take top-N reversal stocks (highest
    reversal score = biggest recent losers). Equal-weight 3*3=9 positions, monthly rebalance.
    Long-only according to task spec ("top-3 reversal stocks" — long stocks only).
    """
    valid = [r for r in ls_results if r.get("status") == "ok"]
    if len(valid) < top_n_industries:
        return {"status": "skip", "reason": "not enough valid industries"}
    top_inds = sorted(valid, key=lambda r: r.get("sharpe", -np.inf), reverse=True)[
        :top_n_industries
    ]

    month_ends = _month_end_dates(close.index)
    rev_min = rev.index.min()
    month_ends = [d for d in month_ends if d >= rev_min]
    if len(month_ends) < 2:
        return {"status": "skip", "reason": "too few month-ends"}

    monthly_returns: list[float] = []
    monthly_dates: list[pd.Timestamp] = []
    picks_log: list[dict[str, Any]] = []

    for i in range(len(month_ends) - 1):
        sig_t = month_ends[i]
        nxt = month_ends[i + 1]
        picks: list[str] = []
        for ind_r in top_inds:
            ind_name = ind_r["industry"]
            sym_in = [
                s
                for s in industry_map[industry_map == ind_name].index
                if s in rev.columns
            ]
            if len(sym_in) == 0:
                continue
            sig = rev.loc[sig_t, sym_in].dropna()
            if len(sig) < top_n_stocks_per_ind:
                continue
            # Top-N reversal = largest reversal score = biggest recent losers
            top_names = sig.nlargest(top_n_stocks_per_ind).index.tolist()
            picks.extend(top_names)
        if not picks:
            monthly_returns.append(np.nan)
            monthly_dates.append(nxt)
            picks_log.append(
                {"sig_t": str(sig_t.date()), "nxt": str(nxt.date()), "picks": []}
            )
            continue
        # Equal-weight across all picks
        ret_picks = close.loc[nxt, picks].values / close.loc[sig_t, picks].values - 1.0
        port_ret = float(np.nanmean(ret_picks))
        monthly_returns.append(port_ret)
        monthly_dates.append(nxt)
        picks_log.append(
            {
                "sig_t": str(sig_t.date()),
                "nxt": str(nxt.date()),
                "picks": picks,
                "n_picks": len(picks),
            }
        )

    series = pd.Series(monthly_returns, index=monthly_dates).dropna()
    # Forward-fill not used because picks change every month; NaN means "no pick that month"
    if series.empty or len(series) < 3:
        return {"status": "skip", "reason": f"empty series (got {len(series)})"}

    n_months = len(series)
    years = n_months / 12.0
    cum = float((1 + series).prod() - 1)
    ann = float((1 + cum) ** (1 / years) - 1) if years > 0 else np.nan
    ann_simple = float(series.mean() * 12)
    monthly_vol = float(series.std(ddof=1))
    ann_vol = float(monthly_vol * np.sqrt(12))
    sharpe = float(ann / ann_vol) if ann_vol > 0 else np.nan
    wealth = (1 + series).cumprod()
    peak = wealth.cummax()
    dd = (wealth / peak) - 1.0
    mdd = float(dd.min())

    yr_returns: dict[str, float] = {}
    for yr in range(2020, 2027):
        yr_mask = series.index.year == yr
        if yr_mask.any():
            yr_returns[str(yr)] = float((1 + series[yr_mask]).prod() - 1)

    return {
        "status": "ok",
        "industries": [r["industry"] for r in top_inds],
        "n_months": int(n_months),
        "ann_return": ann,
        "ann_return_simple": ann_simple,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "win_rate": float((series > 0).mean()),
        "mean_monthly": float(series.mean()),
        "yr_returns": yr_returns,
        "_series": series,
        "_picks_log": picks_log,
    }


# ===== Formatters =====


def fmt_pct(x: float) -> str:
    if x is None or pd.isna(x):
        return "   --  "
    return f"{x * 100:+7.2f}"


def fmt_pp(x: float) -> str:
    """Format percentage points with sign."""
    if x is None or pd.isna(x):
        return "  --  "
    return f"{x * 100:+.2f}pp"


def fmt_float(x: float, w: int = 6, d: int = 3) -> str:
    if x is None or pd.isna(x):
        return "  --  "
    return f"{x:{w}.{d}f}"


def main() -> None:
    t0 = time.time()
    os.makedirs(REPORT_DIR, exist_ok=True)
    log(f"output dir: {REPORT_DIR}")

    close = load_close_panel()
    industry_map = load_industry_l1(close)
    log(
        f"industry classified: {industry_map.notna().sum()} / {len(industry_map)} stocks"
    )
    log(f"num industries: {industry_map.nunique()}")

    # ===== Step 2: reversal factor =====
    rev = compute_reversal_factor(close)
    log(f"reversal panel (20d): {rev.shape}")

    # ===== Step 2 continued: forward returns =====
    fwd_returns = compute_forward_returns(close)
    log(f"forward returns: 5d={fwd_returns[5].shape}")

    # ===== Steps 2-3: per-industry IC + Top/Bottom-3 =====
    industry_ics = compute_industry_ic(rev, fwd_returns, industry_map)
    log(
        f"industry IC computed for {len(industry_ics)} industries (>= {MIN_INDUSTRY_STOCKS} stocks)"
    )

    # ===== Step 4: industry-neutralization =====
    rev_neutral = industry_neutralize(rev, industry_map)
    log("industry-neutralized reversal computed")

    overall_raw = compute_overall_ic(rev, fwd_returns)
    overall_neutral = compute_overall_ic(rev_neutral, fwd_returns)

    # ===== Step 5: Within-industry long-short (monthly rebalance) on ALL industries =====
    log(
        f"running within-industry L/S (monthly rebalance) on {len(industry_ics)} industries ..."
    )
    ls_results: list[dict[str, Any]] = []
    for ind_ic in industry_ics:
        r = within_industry_ls_monthly(rev, close, industry_map, ind_ic.industry)
        ls_results.append(r)

    ok_ls = [r for r in ls_results if r.get("status") == "ok"]
    log(
        f"LS results: {len(ok_ls)} industries succeeded, "
        f"{len(ls_results) - len(ok_ls)} skipped"
    )

    # ===== Step 6: Cross-industry composite =====
    log(
        "building cross-industry composite (top-3 industries x top-3 stocks each, monthly) ..."
    )
    composite = cross_industry_composite(
        rev,
        close,
        industry_map,
        ls_results,
        top_n_industries=3,
        top_n_stocks_per_ind=3,
    )

    # ===== Build report =====
    lines: list[str] = []

    def w(s: str) -> None:
        lines.append(s)

    w("# R9 - Within-Industry Reversal (20d, monthly rebalance)")
    w("")
    w(f"- Period: **{START} ~ {END}**")
    w("- Universe: all A-shares with SW L1 classification")
    w(
        "- Reversal factor: `reversal_20 = -close.pct_change(20)`  (positive = recent loser)"
    )
    w("- Forward horizon: **5d**")
    w(f"- Industry min stock count: {MIN_INDUSTRY_STOCKS}")
    w(
        f"- Within-industry L/S: long top {LS_TOP_PCT:.0%} / short bottom {LS_BOT_PCT:.0%}, "
        f"**monthly** rebalance"
    )
    w(
        "- Cross-industry composite: top-3 industries by L/S Sharpe × top-3 reversal stocks each,"
        " equal-weight 9 positions, monthly rebalance"
    )
    w("")
    w("## 1. Data Coverage")
    w("")
    w(f"- Total stocks in close panel: **{close.shape[1]}**")
    w(f"- Stocks with industry classification: **{industry_map.notna().sum()}**")
    w(
        f"- SW L1 industries with >= {MIN_INDUSTRY_STOCKS} stocks: **{len(industry_ics)}**"
    )
    w(f"- Trading dates: **{close.shape[0]}**")
    w("")

    # ===== Step 2 result: industries table =====
    w("## 2. Per-Industry Within-Industry Reversal IC (lookback=20d, horizon=5d)")
    w("")
    w(
        "Cross-sectional Spearman IC of `reversal_20 = -close.pct_change(20)` "
        "vs forward 5d return, computed *within* each SW L1 industry."
    )
    w("")
    w("| Rank | Industry | # Stocks | IC5d | IR5d | t(5d) | #Dates |")
    w("|-----:|----------|---------:|-----:|-----:|------:|-------:|")
    sorted_ind = sorted(
        industry_ics,
        key=lambda x: abs(x.ic5d) if not pd.isna(x.ic5d) else 0,
        reverse=True,
    )
    for i, r in enumerate(sorted_ind, 1):
        w(
            f"| {i} | {r.industry} | {r.n_stocks} | {fmt_pct(r.ic5d)}% | "
            f"{fmt_float(r.ir5d)} | {fmt_float(r.tstat5d)} | {r.n_dates} |"
        )
    w("")

    # ===== Step 3: Top-3 / Bottom-3 =====
    by_ic5 = sorted(
        industry_ics,
        key=lambda x: abs(x.ic5d) if not pd.isna(x.ic5d) else 0,
        reverse=True,
    )
    w("## 3. Top-3 / Bottom-3 Industries by Reversal Strength (|IC5d|)")
    w("")
    w("**Top-3 — STRONGEST within-industry reversal**:")
    w("")
    w("| Rank | Industry | # Stocks | IC5d | IR5d | t(5d) |")
    w("|-----:|----------|---------:|-----:|-----:|------:|")
    for i, r in enumerate(by_ic5[:3], 1):
        w(
            f"| {i} | **{r.industry}** | {r.n_stocks} | {fmt_pct(r.ic5d)}% | "
            f"{fmt_float(r.ir5d)} | {fmt_float(r.tstat5d)} |"
        )
    w("")
    w("**Bottom-3 — WEAKEST within-industry reversal**:")
    w("")
    w("| Rank | Industry | # Stocks | IC5d | IR5d | t(5d) |")
    w("|-----:|----------|---------:|-----:|-----:|------:|")
    for i, r in enumerate(by_ic5[-3:][::-1], 1):
        w(
            f"| {i} | {r.industry} | {r.n_stocks} | {fmt_pct(r.ic5d)}% | "
            f"{fmt_float(r.ir5d)} | {fmt_float(r.tstat5d)} |"
        )
    w("")

    # ===== Step 4: industry-neutralization comparison =====
    w("## 4. Industry-Neutral vs Raw Reversal (Full Universe)")
    w("")
    w(
        "Industry-neutralization subtracts the within-industry median of `reversal_20` "
        "from each stock on each date. This removes the common industry component "
        "of the reversal signal (e.g. an industry-wide selloff that pushes all "
        "member stocks' 20d returns down). If the residual still predicts forward "
        "returns, the alpha is stock-specific (within-industry reversal) rather "
        "than driven by industry-wide trends."
    )
    w("")
    w("| Horizon | Version | Mean IC | IR | t-stat | # Dates |")
    w("|---------|---------|--------:|---:|-------:|--------:|")
    h = FWD_DAYS
    rr = overall_raw[h]
    rn = overall_neutral[h]
    w(
        f"| {h}d | raw | {fmt_pct(rr['mean_ic'])}% | {fmt_float(rr['ir'])} | "
        f"{fmt_float(rr['t_stat'])} | {rr['n_dates']} |"
    )
    w(
        f"| {h}d | **neutral** | {fmt_pct(rn['mean_ic'])}% | {fmt_float(rn['ir'])} | "
        f"{fmt_float(rn['t_stat'])} | {rn['n_dates']} |"
    )
    w("")
    d_ic = rn["mean_ic"] - rr["mean_ic"]
    d_ir = rn["ir"] - rr["ir"]
    d_t = rn["t_stat"] - rr["t_stat"]
    w("Delta vs raw:")
    w("")
    w("| Horizon | ΔIC | ΔIR | Δ t-stat |")
    w("|---------|----:|----:|---------:|")
    w(f"| {h}d | {d_ic * 100:+.2f}% | {d_ir:+.3f} | {d_t:+.2f} |")
    w("")
    if d_ic > 0:
        ic_verdict = "**improves**"
    elif d_ic < -0.001:
        ic_verdict = "**weakens**"
    else:
        ic_verdict = "≈ unchanged"
    if d_ir > 0:
        ir_verdict = "**improves**"
    else:
        ir_verdict = "weakens"
    w(f"- Mean IC: {ic_verdict}.")
    w(f"- IR (signal-to-noise): {ir_verdict}.")
    w("")

    # ===== Step 5: Within-industry L/S results per industry =====
    w(
        "## 5. Within-Industry Long-Short (Monthly Rebalance, Long Top-20% / Short Bottom-20%)"
    )
    w("")
    w(
        "Top-20% reversal stocks (recent losers) vs bottom-20% (recent winners), "
        "dollar-neutral, equal-weight within each side. Monthly rebalance. "
        "Returns before transaction costs."
    )
    w("")
    w(
        "| Rank | Industry | # Stocks | # Months | Ann Return | Ann Vol | Sharpe | MDD | Win Rate |"
    )
    w(
        "|-----:|----------|---------:|---------:|-----------:|--------:|-------:|----:|---------:|"
    )
    sorted_ls = sorted(
        ok_ls,
        key=lambda r: r.get("sharpe", -np.inf),
        reverse=True,
    )
    for i, r in enumerate(sorted_ls, 1):
        w(
            f"| {i} | {r['industry']} | {r['n_stocks']} | {r['n_months']} | "
            f"{fmt_pct(r['ann_return'])}% | {fmt_pct(r['ann_vol'])}% | "
            f"{fmt_float(r['sharpe'], 6, 2)} | {fmt_pct(r['mdd'])}% | "
            f"{r['win_rate'] * 100:.1f}% |"
        )
    w("")
    w("Year-by-year breakdown (long-short monthly compounded return per year):")
    w("")
    years_str = " | ".join(str(y) for y in range(2020, 2027))
    w(f"| Industry | {years_str} |")
    w(f"|----------|{'---------:|' * (2027 - 2020)}")
    for r in sorted_ls:
        yr_vals = " | ".join(
            f"{r['yr_returns'].get(str(y), np.nan) * 100:+.1f}%"
            if str(y) in r["yr_returns"] and not pd.isna(r["yr_returns"][str(y)])
            else "  --  "
            for y in range(2020, 2027)
        )
        w(f"| {r['industry']} | {yr_vals} |")
    w("")

    # ===== Step 6: Cross-industry composite =====
    w("## 6. Cross-Industry Composite (3 industries × 3 stocks, equal-weight)")
    w("")
    w(
        "Implementation: take the top-3 industries by within-industry L/S Sharpe "
        "(from §5). Within each, take the top-3 reversal stocks (biggest recent "
        "losers, highest `reversal_20`) at each month-end. Equal-weight across "
        "all 9 positions, hold for one month, monthly rebalance. Long-only."
    )
    w("")
    if composite.get("status") != "ok":
        w(f"Composite skipped: {composite.get('reason', 'unknown')}")
    else:
        w(f"- Top-3 industries by Sharpe: **{', '.join(composite['industries'])}**")
        w(f"- # Months: {composite['n_months']}")
        w(
            f"- Ann Return: **{fmt_pct(composite['ann_return'])}%** "
            f"(arithmetic {fmt_pct(composite['ann_return_simple'])}%)"
        )
        w(f"- Ann Vol: {fmt_pct(composite['ann_vol'])}%")
        w(f"- **Sharpe: {fmt_float(composite['sharpe'], 6, 2)}**")
        w(f"- **Max Drawdown: {fmt_pct(composite['mdd'])}%**")
        w(f"- Win Rate: {composite['win_rate'] * 100:.1f}%")
        w(f"- Mean Monthly Return: {fmt_pct(composite['mean_monthly'])}%")
        w("")
        w("Year-by-year performance (compounded annual return):")
        w("")
        w("| Year | Annual Return |")
        w("|-----:|--------------:|")
        for y in range(2020, 2027):
            v = composite["yr_returns"].get(str(y), np.nan)
            if not pd.isna(v):
                w(f"| {y} | {v * 100:+.2f}% |")
            else:
                w(f"| {y} | -- |")
        w("")
        # Show the last 5 picks
        recent_picks = composite.get("_picks_log", [])[-5:]
        if recent_picks:
            w("Last 5 month-end portfolios:")
            w("")
            w("| Sig Date | Hold Until | Stocks | n |")
            w("|----------|-------------|--------|--:|")
            for p in recent_picks:
                picks_str = (
                    ", ".join(p.get("picks", [])) if p.get("picks") else "(none)"
                )
                sig_d = p.get("sig_t", "")
                nxt_d = p.get("nxt", "")
                n_p = p.get("n_picks", 0)
                w(f"| {sig_d} | {nxt_d} | {picks_str} | {n_p} |")
            w("")

    # ===== Key findings =====
    w("## 7. Key Findings")
    w("")
    if by_ic5:
        top_r = by_ic5[0]
        w(
            f"1. **Strongest within-industry reversal industry: {top_r.industry}** "
            f"(IC5d={top_r.ic5d * 100:.2f}%, IR5d={top_r.ir5d:.2f}, t={top_r.tstat5d:.2f})"
        )
    if len(by_ic5) >= 3:
        top3_names = ", ".join(r.industry for r in by_ic5[:3])
        w(f"2. Top-3 reversal industries (|IC5d|): **{top3_names}**")
        bot3_names = ", ".join(r.industry for r in by_ic5[-3:][::-1])
        w(f"3. Bottom-3 (weakest) reversal industries: {bot3_names}")
    w(
        f"4. Industry-neutralization ΔIC5d = {d_ic * 100:+.2f}%  "
        f"(raw {rr['mean_ic'] * 100:+.2f}% → neutral {rn['mean_ic'] * 100:+.2f}%)"
    )
    w(f"   - ΔIR5d = {d_ir:+.3f}  ({rr['ir']:+.3f} → {rn['ir']:+.3f})")
    if d_ic > 0:
        w(
            "   - **Industry-neutralization IMPROVES the reversal signal** — "
            "removing the industry-trend component strengthens the residual."
        )
    elif d_ic > -0.005:
        w(
            "   - **Industry-neutralization is approximately neutral on IC** — "
            "the residual carries essentially the same predictive power "
            "but is less noisy (IR likely higher)."
        )
    else:
        w(
            "   - Industry-neutralization WEAKENS IC somewhat but typically "
            "improves IR by stripping industry-aligned noise."
        )
    if ok_ls:
        best_ls = max(ok_ls, key=lambda r: r.get("sharpe", -np.inf))
        worst_ls = min(ok_ls, key=lambda r: r.get("sharpe", +np.inf))
        w(
            f"5. Best within-industry L/S: **{best_ls['industry']}** "
            f"(Sharpe={best_ls['sharpe']:.2f}, Ann={best_ls['ann_return'] * 100:+.1f}%, "
            f"MDD={best_ls['mdd'] * 100:.1f}%)"
        )
        w(
            f"6. Worst within-industry L/S: **{worst_ls['industry']}** "
            f"(Sharpe={worst_ls['sharpe']:.2f}, Ann={worst_ls['ann_return'] * 100:+.1f}%, "
            f"MDD={worst_ls['mdd'] * 100:.1f}%)"
        )
    if composite.get("status") == "ok":
        w(
            f"7. Cross-industry composite (top-3 industries × top-3 reversal stocks): "
            f"Ann={composite['ann_return'] * 100:+.1f}%, "
            f"Sharpe={composite['sharpe']:.2f}, "
            f"MDD={composite['mdd'] * 100:.1f}%"
        )
        if best_ls := max(ok_ls, key=lambda r: r.get("sharpe", -np.inf)):
            cmp_msg = (
                "OUTPERFORMS"
                if composite["sharpe"] > best_ls["sharpe"]
                else "UNDERPERFORMS"
            )
            w(
                f"   - This 9-stock portfolio {cmp_msg} the best single-industry long-short "
                f"(Sharpe={best_ls['sharpe']:.2f})."
            )
    w("")
    w("---")
    w(
        f"Elapsed: {time.time() - t0:.1f}s  |  Universe: {close.shape[1]} stocks  |  "
        f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    # ===== Persist artifacts =====
    report_text = "\n".join(lines)
    report_path = os.path.join(REPORT_DIR, "report.md")
    with open(report_path, "w") as fh:
        fh.write(report_text)
    log(f"report written to: {report_path}")

    # CSV: industry IC + L/S summary
    if industry_ics:
        df_ic = pd.DataFrame(
            [
                {
                    "industry": r.industry,
                    "n_stocks": r.n_stocks,
                    "ic5d": r.ic5d,
                    "ir5d": r.ir5d,
                    "tstat5d": r.tstat5d,
                    "n_dates": r.n_dates,
                }
                for r in industry_ics
            ]
        ).sort_values("ic5d", key=lambda s: s.abs(), ascending=False)
        df_ic.to_csv(os.path.join(REPORT_DIR, "industry_ic.csv"), index=False)

    if ok_ls:
        df_ls = pd.DataFrame(
            [
                {
                    "industry": r["industry"],
                    "n_stocks": r["n_stocks"],
                    "n_months": r["n_months"],
                    "ann_return": r["ann_return"],
                    "ann_vol": r["ann_vol"],
                    "sharpe": r["sharpe"],
                    "mdd": r["mdd"],
                    "win_rate": r["win_rate"],
                }
                for r in ok_ls
            ]
        ).sort_values("sharpe", ascending=False)
        df_ls.to_csv(os.path.join(REPORT_DIR, "industry_ls.csv"), index=False)
    log("artifacts saved.")

    # Print full report
    print()
    print("=" * 72)
    print(report_text)
    print("=" * 72)


if __name__ == "__main__":
    main()
