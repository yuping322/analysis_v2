#!/usr/bin/env python3
"""
B0-4 Validation: RSRS × Momentum Two-Stage Gate

Question: Does adding the momentum second stage (top-K rank after RSRS pass)
to RSRS gate improve factor IC and strategy Sharpe?

Key references:
  - Existing RSRS gate: _rsrs_gate_signal() in api.py uses HS300 OLS(high ~ low, 18d)
    slope × R², z-scored over 600d. Threshold -0.7 → cash.
  - B0-4 adds: for each stock, compute per-stock RSRS score.
    Only stocks passing RSRS threshold THEN momentum ranked top-K pass.
  - JQ #34314 (42/42 positive) + JQ558_0141 (Sharpe 3.10) use this pattern.

Method:
  1. Load stock daily data (high, low, close) for all stocks across 3 test periods.
  2. Per stock per date: OLS(high ~ low, 18d window) → slope → RSRS = slope × R².
  3. Z-score RSRS per stock over rolling 252d window to normalize.
  4. Compute momentum = 20d return.
  5. Build signals:
     a. Single-stage RSRS: RSRS z-score > thresh → 1 else 0
     b. Two-stage RSRS × momentum: RSRS z-score > thresh AND momentum top-K → 1 else 0
  6. Compare IC (both rank IC and signal-next-return IC) for both signals.
  7. Compare Sharpe-like metrics (long-short spread).
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"

# ── Config ──────────────────────────────────────────────────────────
RSR_WINDOW = 18
ZSCORE_WINDOW = 252
MOM_WINDOW = 20
RSRS_ENTRY_THRESH = 0.7  # RSRS z-score entry threshold
TOP_K_PCT = 0.2  # top K = top 20% of RSRS-passing stocks by momentum

# Use HS300 index to filter universe (not the full 5500 stocks — too heavy for per-stock OLS)
HS300_SYMBOLS_PATH = (
    PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
)

PERIODS: list[tuple[str, str, str, str]] = [
    ("P1_bull", "2021-01-01", "2021-12-31", "2020-01-01"),
    ("P2_bear", "2022-01-01", "2022-12-31", "2021-01-01"),
    ("P3_mixed", "2024-06-01", "2025-05-31", "2023-06-01"),
]

# We'll use a manageable subset: ~800 stocks from the HS300 CSI800 universe
# to keep per-stock OLS feasible in pure Python (no multiprocessing needed here).


def load_hs300_symbols() -> list[str]:
    """Load HS300 constituent symbols from parquet schema scan (most active stocks)."""
    base = Path(str(DATA_DIR))
    # Pick a recent date with many symbols, read the parquet, sample ~500
    dirs = sorted(base.glob("date=2025-06-*"))
    if not dirs:
        dirs = sorted(base.glob("date=2024-12-*"))
    if not dirs:
        dirs = sorted(base.glob("date=2024-06-*"))
    if not dirs:
        # Fallback: try any date dir
        dirs = sorted(base.glob("date=*"))
    if not dirs:
        return [f"{i:06d}.SZ" for i in range(1, 101)]

    from pathlib import Path as P

    pdfs = []
    for d in dirs[:3]:
        fp = sorted(P(d).glob("*.parquet"))
        if not fp:
            continue
        try:
            df = pd.read_parquet(fp[0], columns=["symbol"])
            df["symbol"] = df["symbol"].str.lower()
            pdfs.append(df)
        except Exception:
            continue

    if not pdfs:
        return [f"{i:06d}.SZ" for i in range(1, 501)]

    all_sym = pd.concat(pdfs, ignore_index=True)["symbol"].value_counts()
    active = all_sym[all_sym >= 2].index.tolist()
    return sorted(active)[:800]  # limit to 800 for speed


def load_market_data_for_symbols(
    symbols: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Load high/low/close for given symbols."""
    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)
    records = []
    for pdir in sorted(DATA_DIR.glob("date=*")):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["symbol", "high", "low", "close"])
                df["symbol"] = df["symbol"].str.lower()
                df["date"] = dt
                records.append(df)
                break
            except Exception:
                continue

    if not records:
        return pd.DataFrame()

    raw = pd.concat(records, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw[raw["symbol"].isin(symbols)]
    return raw.sort_values(["symbol", "date"]).reset_index(drop=True)


def compute_rsrs_per_stock(
    df: pd.DataFrame,
    rsr_window: int = 18,
    zscore_window: int = 252,
) -> pd.DataFrame:
    """Per-stock RSRS: OLS(high ~ low, 18d) → slope × R² → rolling z-score."""
    result = []
    for _sym, grp in df.groupby("symbol"):
        grp = grp.sort_values("date").reset_index(drop=True)
        h = grp["high"].values.astype(float)
        l = grp["low"].values.astype(float)
        n = len(h)
        slopes = np.full(n, np.nan)
        r2s = np.full(n, np.nan)

        for i in range(rsr_window - 1, n):
            seg_h = h[i - rsr_window + 1 : i + 1]
            seg_l = l[i - rsr_window + 1 : i + 1]
            if np.isnan(seg_h).any() or np.isnan(seg_l).any():
                continue
            from numpy.polynomial import polynomial as P

            c = P.polyfit(seg_l, seg_h, 1)
            slope = c[1]
            pred = P.polyval(seg_l, c)
            residuals = seg_h - pred
            ss_res = (residuals**2).sum()
            ss_tot = ((seg_h - seg_h.mean()) ** 2).sum()
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            slopes[i] = slope
            r2s[i] = r2

        rsrs_raw = slopes * r2s  # slope × R²

        # Z-score over rolling window
        rsrs_z = np.full(n, np.nan)
        for i in range(zscore_window - 1, n):
            seg = rsrs_raw[i - zscore_window + 1 : i + 1]
            valid = seg[~np.isnan(seg)]
            if len(valid) < 30:
                continue
            rsrs_z[i] = (valid[-1] - valid.mean()) / valid.std()

        grp["rsrs_z"] = rsrs_z
        result.append(grp[["date", "symbol", "rsrs_z", "close"]])
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()


def compute_momentum(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Per-stock 20d return (momentum)."""
    result = []
    for _sym, grp in df.groupby("symbol"):
        grp = grp.sort_values("date").reset_index(drop=True)
        grp["momentum"] = grp["close"].pct_change(window)
        result.append(grp[["date", "symbol", "momentum"]])
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()


def compute_next_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Per-stock forward 1d return."""
    result = []
    for _sym, grp in df.groupby("symbol"):
        grp = grp.sort_values("date").reset_index(drop=True)
        grp["ret_t1"] = grp["close"].pct_change().shift(-1)
        result.append(grp[["date", "symbol", "ret_t1"]])
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()


def evaluate_signals(
    signals: pd.DataFrame,
    returns: pd.DataFrame,
    label: str,
) -> dict:
    """Evaluate a set of binary long signals.

    signals: DataFrame(date × symbol) with 0/1 values
    returns: DataFrame(date × symbol) with next-day returns (or contemporaneous)
    """
    common_symbols = signals.columns.intersection(returns.columns)
    signals = signals[common_symbols]
    returns = returns[common_symbols]

    common_dates = signals.index.intersection(returns.index)
    signals = signals.loc[common_dates]
    returns = returns.loc[common_dates]

    # Daily long-short spread: long signal stocks vs all
    daily_returns = []
    daily_ics = []
    for dt in signals.index:
        sig_row = signals.loc[dt]
        ret_row = returns.loc[dt]
        long_mask = sig_row == 1
        if long_mask.sum() < 3:
            daily_returns.append(0.0)
            daily_ics.append(np.nan)
            continue
        # Equally weighted long return
        long_ret = ret_row[long_mask].mean()
        # Universe mean return (for spread)
        univ_ret = ret_row.mean()
        daily_returns.append(long_ret - univ_ret)

        # Rank IC: signal rank vs return rank
        sig_valid = sig_row.dropna()
        ret_valid = ret_row.dropna()
        common = sig_valid.index.intersection(ret_valid.index)
        if len(common) < 30:
            daily_ics.append(np.nan)
            continue
        from scipy.stats import spearmanr

        ic_val, _ = spearmanr(sig_valid[common], ret_valid[common])
        daily_ics.append(ic_val)

    ls_series = pd.Series(daily_returns, index=common_dates, name=f"ls_{label}")
    ic_series = pd.Series(daily_ics, index=common_dates, name=f"ic_{label}")

    # Metrics
    ls_clean = ls_series.dropna()
    ic_clean = ic_series.dropna()

    # Sharpe-like
    mean_ls = ls_clean.mean()
    std_ls = ls_clean.std()
    sharpe = mean_ls / std_ls * np.sqrt(252) if std_ls > 0 else 0.0

    # IC stats
    mean_ic = ic_clean.mean()
    std_ic = ic_clean.std()
    ir_val = mean_ic / std_ic * np.sqrt(len(ic_clean)) if std_ic > 0 else 0.0

    return {
        "label": label,
        "n_dates": len(common_dates),
        "mean_daily_ls": round(mean_ls * 100, 4),
        "std_daily_ls": round(std_ls * 100, 4),
        "sharpe_ls": round(sharpe, 4),
        "mean_ic": round(mean_ic, 6),
        "std_ic": round(std_ic, 6),
        "ic_ir": round(ir_val, 4),
        "ic_pos_pct": round((ic_clean > 0).mean(), 4),
        "avg_long_pct": round((signals.sum(axis=1) / signals.shape[1]).mean() * 100, 2),
    }


def run_period(
    label: str, start: str, end: str, warmup: str, symbols: list[str]
) -> dict:
    """Run full B0-4 evaluation for one period."""
    log.info("Loading data %s → %s (%s)", start, end, label)
    raw = load_market_data_for_symbols(symbols, warmup, end)
    if raw.empty:
        return {"label": label, "error": "no data"}

    # Filter to period + warmup
    raw_period = raw[
        (raw["date"] >= pd.to_datetime(start)) & (raw["date"] <= pd.to_datetime(end))
    ]
    raw_warmup = raw[raw["date"] >= pd.to_datetime(warmup)]

    log.info("  Rows: %d, Symbols: %d", len(raw_warmup), raw_warmup["symbol"].nunique())

    # RSRS
    rsrs_df = compute_rsrs_per_stock(raw_warmup, RSR_WINDOW, ZSCORE_WINDOW)
    rsrs_panel = rsrs_df.pivot_table(index="date", columns="symbol", values="rsrs_z")

    # Momentum
    mom_df = compute_momentum(raw_warmup, MOM_WINDOW)
    mom_panel = mom_df.pivot_table(index="date", columns="symbol", values="momentum")

    # Next-day returns
    ret_df = compute_next_returns(raw_warmup)
    ret_panel = ret_df.pivot_table(index="date", columns="symbol", values="ret_t1")

    # Align to period
    rsrs_p = rsrs_panel.loc[pd.to_datetime(start) : pd.to_datetime(end)]
    mom_p = mom_panel.loc[pd.to_datetime(start) : pd.to_datetime(end)]
    ret_p = ret_panel.loc[pd.to_datetime(start) : pd.to_datetime(end)]

    # ── Signal 1: Single-stage RSRS ──
    sig1 = pd.DataFrame(0, index=rsrs_p.index, columns=rsrs_p.columns, dtype=int)
    sig1[rsrs_p >= RSRS_ENTRY_THRESH] = 1

    # ── Signal 2: Two-stage RSRS × momentum ──
    sig2 = pd.DataFrame(0, index=rsrs_p.index, columns=rsrs_p.columns, dtype=int)
    for dt in sig2.index:
        if dt not in rsrs_p.index or dt not in mom_p.index:
            continue
        # Stage 1: RSRS pass
        rsrs_row = rsrs_p.loc[dt]
        passing = rsrs_row[rsrs_row >= RSRS_ENTRY_THRESH].dropna()
        if len(passing) < 5:
            continue
        # Stage 2: momentum top-K of passers
        mom_row = mom_p.loc[dt]
        eligible = passing.index.intersection(mom_row.dropna().index)
        if len(eligible) < 3:
            continue
        n_top = max(1, int(len(eligible) * TOP_K_PCT))
        top_syms = mom_row[eligible].sort_values(ascending=False).head(n_top).index
        sig2.loc[dt, top_syms] = 1

    log.info(
        "  Signal 1 avg long: %.2f%%", (sig1.sum(axis=1) / sig1.shape[1]).mean() * 100
    )
    log.info(
        "  Signal 2 avg long: %.2f%%", (sig2.sum(axis=1) / sig2.shape[1]).mean() * 100
    )

    r1 = evaluate_signals(sig1, ret_p, "single_stage_RSRS")
    r2 = evaluate_signals(sig2, ret_p, "two_stage_RSRSxMOM")
    # Improvements
    r2["improvement_sharpe"] = round(r2["sharpe_ls"] - r1["sharpe_ls"], 4)
    r2["improvement_ic"] = round(r2["mean_ic"] - r1["mean_ic"], 6)
    r2["improvement_icir"] = round(r2["ic_ir"] - r1["ic_ir"], 4)
    return {"label": label, **r1, "two_stage": r2}


def main():
    log.info("=" * 72)
    log.info("B0-4 Validation: RSRS × Momentum Two-Stage Gate")
    log.info("=" * 72)

    symbols = load_hs300_symbols()
    log.info("Loaded %d symbols for universe", len(symbols))

    all_results = []
    for period_label, start, end, warmup in PERIODS:
        res = run_period(period_label, start, end, warmup, symbols)
        all_results.append(res)

    print("\n")
    print("=" * 72)
    print("RESULTS: RSRS Single-Stage vs Two-Stage (RSRS × Momentum Top-K)")
    print("=" * 72)

    print(f"\nUniverse: {len(symbols)} stocks")
    print(f"RSRS: OLS(high~low, {RSR_WINDOW}d), slope×R², z-score({ZSCORE_WINDOW}d)")
    print(f"RSRS entry: z >= {RSRS_ENTRY_THRESH}")
    print(f"Momentum: {MOM_WINDOW}d return, top {TOP_K_PCT * 100:.0f}% of passers")
    print()

    header_fmt = "{:<16s} {:>10s} {:>12s} {:>12s} {:>12s} {:>12s} {:>12s}"
    row_fmt = "{:<16s} {:>10s} {:>12.4f} {:>12.4f} {:>12.4f} {:>12.4f} {:>12.4f}"

    for res in all_results:
        if "error" in res:
            print(f"\n  {res['label']}: {res['error']}")
            continue

        print(f"\n── {res['label']} ({res['n_dates']} trading days) ──")
        print(
            header_fmt.format(
                "Signal",
                "Sharpe(LS)",
                "Mean IC",
                "IC IR",
                "IC Pos%",
                "Avg Long%",
                "Mean LS%",
            )
        )
        t1 = res
        print(
            row_fmt.format(
                t1["label"],
                f"{t1['sharpe_ls']:.2f}",
                t1["mean_ic"],
                t1["ic_ir"],
                t1["ic_pos_pct"],
                t1["avg_long_pct"],
                t1["mean_daily_ls"],
            )
        )
        t2 = res["two_stage"]
        print(
            row_fmt.format(
                t2["label"],
                f"{t2['sharpe_ls']:.2f}",
                t2["mean_ic"],
                t2["ic_ir"],
                t2["ic_pos_pct"],
                t2["avg_long_pct"],
                t2["mean_daily_ls"],
            )
        )
        print(
            f"  └─ Improvement: Sharpe={t2['improvement_sharpe']:+.4f}, "
            f"IC={t2['improvement_ic']:+.6f}, IC_IR={t2['improvement_icir']:+.4f}"
        )

    # Summary
    print("\n" + "=" * 72)
    print("OVERALL ANSWER")
    print("=" * 72)
    sharpe_deltas = [
        r["two_stage"]["improvement_sharpe"] for r in all_results if "error" not in r
    ]
    ic_deltas = [
        r["two_stage"]["improvement_ic"] for r in all_results if "error" not in r
    ]
    icir_deltas = [
        r["two_stage"]["improvement_icir"] for r in all_results if "error" not in r
    ]

    if sharpe_deltas:
        mean_sharpe_delta = np.mean(sharpe_deltas)
        mean_ic_delta = np.mean(ic_deltas)
        mean_icir_delta = np.mean(icir_deltas)
        print(f"  Avg Sharpe improvement: {mean_sharpe_delta:+.4f}")
        print(f"  Avg IC improvement:     {mean_ic_delta:+.6f}")
        print(f"  Avg IC IR improvement:  {mean_icir_delta:+.4f}")
        if mean_sharpe_delta > 0 and mean_ic_delta > 0:
            print("\n  ✓ Two-stage gate IMPROVES both Sharpe and IC.")
        elif mean_sharpe_delta > 0:
            print("\n  △ Two-stage improves Sharpe but IC is mixed.")
        elif mean_ic_delta > 0:
            print("\n  △ Two-stage improves IC but Sharpe is mixed.")
        else:
            print(
                "\n  ✗ Two-stage gate does NOT improve. Recommend single-stage RSRS only."
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
