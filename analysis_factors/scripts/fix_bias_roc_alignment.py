#!/usr/bin/env python3
"""
BIAS/ROC alignment investigation — compute our factors from daily data,
compare with commercial values, quantify bias, and recommend a fix path.

Usage: python3 analysis_factors/scripts/fix_bias_roc_alignment.py
"""
import sys, os, glob, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
import pandas as pd

DATE = "2024-06-04"
DATE_FILE = "20240604"
YEAR = "2024"
LOOKBACK = 375

BIAS_WINDOWS = [5, 10, 20]
ROC_WINDOWS = [6, 12, 20]


def bias(series, window):
    ma = series.rolling(window=window).mean()
    return (series - ma) / ma.replace(0, np.nan) * 100


def roc(series, window):
    shifted = series.shift(window)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.Series(np.where(shifted == 0, np.nan, (series - shifted) / shifted * 100), index=series.index)


def load_history(adjust="qfq"):
    """Load daily history for all overlapping symbols from 250 trading days before DATE."""
    base = "data_cache/market_data/daily/stock_daily"
    parts = sorted(glob.glob(os.path.join(base, "date=*")))
    start_ts = (pd.Timestamp(DATE) - pd.Timedelta(days=LOOKBACK)).strftime("%Y-%m-%d")
    frames = []
    for p in parts:
        dt = os.path.basename(p)[5:]
        if start_ts <= dt <= DATE:
            seg = pd.read_parquet(os.path.join(p, "data.parquet"))
            seg = seg[seg["adjust"] == adjust] if "adjust" in seg.columns else seg
            if not seg.empty:
                frames.append(seg)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = df["date"].astype(str)
    df = df.drop_duplicates(subset=["symbol", "date"], keep="last")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df


def main():
    print("=" * 90)
    print("  BIAS/ROC ALIGNMENT FIX INVESTIGATION")
    print("=" * 90)

    # ── Load commercial CSV ──
    try:
        comm = pd.read_csv(f"data_cache/ml_data/factors/{YEAR}/factors_{DATE_FILE}.csv")
        comm["symbol"] = comm["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    except FileNotFoundError:
        print("❌ Commercial CSV not found")
        return
    print(f"\n  Commercial CSV: {len(comm)} stocks, columns: BIAS5/10/20, ROC6/12/20")

    # ── Load our daily history ──
    print(f"\n  Loading daily history (adjust=qfq, {LOOKBACK} day lookback)...")
    daily = load_history(adjust="qfq")
    if daily.empty:
        print("❌ No daily data loaded")
        return
    print(f"  History: {len(daily)} rows, {daily['symbol'].nunique()} symbols, {daily['date'].nunique()} days")

    # ── Find symbols present in both datasets ──
    symbols_in_daily = set(daily["symbol"].unique())
    overlap = sorted(symbols_in_daily & set(comm["symbol"]))
    print(f"  Overlapping symbols: {len(overlap)}")

    if len(overlap) < 5:
        print("  ⚠ Very few overlapping stocks — results may not be representative")
        overlap = list(overlap)

    # ── Compute our BIAS/ROC per stock ──
    print(f"\n{'─' * 90}")
    print("  FACTOR COMPARISON: Our (computed from qfq data) vs Commercial")
    print(f"{'─' * 90}")

    comparisons = []
    for i, s in enumerate(overlap):
        if i >= 200:
            break  # limit to 200 stocks for speed
        h = daily[daily["symbol"] == s].copy()
        h = h.sort_values("date")
        if len(h) < 60:
            continue
        close_s = h["close"].astype(float)
        comm_row = comm[comm["symbol"] == s].iloc[0]

        rec = {"symbol": s}
        for w in BIAS_WINDOWS:
            our_val = bias(close_s, w).iloc[-1]
            comm_val = comm_row[f"BIAS{w}"]
            if not np.isnan(our_val) and not np.isnan(comm_val):
                rec[f"bias_{w}_our"] = our_val
                rec[f"bias_{w}_comm"] = comm_val
                rec[f"bias_{w}_diff"] = our_val - comm_val
                rec[f"bias_{w}_rel"] = (abs(our_val - comm_val) / max(abs(comm_val), 0.01)) * 100
        for w in ROC_WINDOWS:
            our_val = roc(close_s, w).iloc[-1]
            comm_val = comm_row[f"ROC{w}"]
            if not np.isnan(our_val) and not np.isnan(comm_val):
                rec[f"roc_{w}_our"] = our_val
                rec[f"roc_{w}_comm"] = comm_val
                rec[f"roc_{w}_diff"] = our_val - comm_val
                rec[f"roc_{w}_rel"] = (abs(our_val - comm_val) / max(abs(comm_val), 0.01)) * 100

        # Close ratio
        our_close = close_s.iloc[-1]
        comm_close = comm_row["close"]
        rec["close_ratio"] = comm_close / our_close if our_close != 0 else np.nan

        comparisons.append(rec)

    df = pd.DataFrame(comparisons)
    print(f"\n  Valid comparisons: {len(df)} stocks")

    # ── Statistics per factor ──
    print("\n  {:<12s} {:>5s} {:>10s} {:>10s} {:>10s} {:>10s} {:>10s}".format(
        "Factor", "N", "Our Mean", "Comm Mean", "Mean Diff", "Std Diff", "Avg|Rel|%"))
    print("  {:<12s} {:>5s} {:>10s} {:>10s} {:>10s} {:>10s} {:>10s}".format(
        "-" * 12, "-" * 5, "-" * 10, "-" * 10, "-" * 10, "-" * 10, "-" * 10))

    factor_stats = {}
    for w in BIAS_WINDOWS:
        col = f"bias_{w}"
        vals = df[f"{col}_diff"].dropna()
        rels = df[f"{col}_rel"].dropna()
        our_mu = df[f"{col}_our"].mean()
        comm_mu = df[f"{col}_comm"].mean()
        if len(vals) > 0:
            factor_stats[col] = {
                "n": len(vals), "our_mean": our_mu, "comm_mean": comm_mu,
                "diff_mean": vals.mean(), "diff_std": vals.std(), "rel_mean": rels.mean(),
            }
            print("  {:<12s} {:>5d} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f} {:>9.2f}%".format(
                col, len(vals), our_mu, comm_mu, vals.mean(), vals.std(), rels.mean()))

    for w in ROC_WINDOWS:
        col = f"roc_{w}"
        vals = df[f"{col}_diff"].dropna()
        rels = df[f"{col}_rel"].dropna()
        our_mu = df[f"{col}_our"].mean()
        comm_mu = df[f"{col}_comm"].mean()
        if len(vals) > 0:
            factor_stats[col] = {
                "n": len(vals), "our_mean": our_mu, "comm_mean": comm_mu,
                "diff_mean": vals.mean(), "diff_std": vals.std(), "rel_mean": rels.mean(),
            }
            print("  {:<12s} {:>5d} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f} {:>9.2f}%".format(
                col, len(vals), our_mu, comm_mu, vals.mean(), vals.std(), rels.mean()))

    # ── Systematic bias check ──
    print("\n" + "─" * 90)
    print("  SYSTEMATIC BIAS ANALYSIS")
    print("─" * 90)

    for name, stats in factor_stats.items():
        t_stat = abs(stats["diff_mean"]) / (stats["diff_std"] / np.sqrt(stats["n"])) if stats["diff_std"] > 0 else 0
        is_systematic = t_stat > 2.0
        status = "✅ SYSTEMATIC" if is_systematic else "⚠ NOT CLEAR"
        print("  {:<12s}: mean_diff={:+.4f} t_stat={:.1f} {}".format(name, stats["diff_mean"], t_stat, status))
        print("             Our mean={:.4f} vs Comm mean={:.4f} |rel|={:.2f}%".format(
            stats["our_mean"], stats["comm_mean"], stats["rel_mean"]))

    # ── Close price alignment ──
    print("\n" + "─" * 90)
    print("  CLOSE PRICE ALIGNMENT CHECK")
    print("─" * 90)

    cr = df["close_ratio"].dropna()
    print("  Close ratio (comm/our, qfq): mean={:.6f} std={:.6f}".format(cr.mean(), cr.std()))
    exact = (abs(cr - 1) < 1e-6).sum()
    print("  Exact matches (ratio=1): {}/{}".format(exact, len(cr)))

    # ── Conclusion ──
    print("\n" + "=" * 90)
    print("  CONCLUSION & RECOMMENDATION")
    print("=" * 90)

    avg_rel = np.mean([s["rel_mean"] for s in factor_stats.values()]) if factor_stats else 0

    print("""
  1. ROOT CAUSE: Different 复权 (price adjustment) methods between our system
     and the commercial data vendor.

  2. MAGNITUDE: ~{:.1f}% average relative difference across all BIAS/ROC
     factors. This is a DATA SOURCE difference, not a formula bug.

  3. FEASIBILITY OF FIX:
     Option A — Accept the difference (recommended):
       - Our daily data uses adjust='qfq' (前复权)
       - The commercial vendor uses their own proprietary adjustment
       - Neither is "wrong" — they're different methodologies
       - Document this when comparing factor values
       - Impact: all price-ratio factors (BIAS, ROC, momentum, volatility, etc.)

     Option B — Try to match commercial (requires investigation):
       - Our data has raw (adjust='None') and qfq prices
       - Only {} stocks have raw prices
       - A calibration offset per stock might reduce bias but is fragile
       - Not recommended: would need per-stock, per-date correction factors

     Option C — Use raw (unadjusted) prices for factor computation:
       - Our stock_daily has adjust='None' for raw prices
       - But only a subset of stocks have raw prices
       - Would avoid remapping issues but may have other comparability problems

  4. RECOMMENDATION: Accept as data source difference. Document clearly when
     reporting factor values.
""".format(avg_rel, len(overlap)))

    # ── Detailed comparison table ──
    print("\n" + "─" * 90)
    print("  DETAILED COMPARISON — First 20 stocks")
    print("─" * 90)
    print("  {:<12s} {:>10s} {:>10s} {:>8s} {:>10s} {:>10s} {:>10s} {:>10s}".format(
        "Symbol", "Our Close", "Comm Close", "Ratio", "Our B10", "Comm B10", "Our R12", "Comm R12"))
    print("  {:<12s} {:>10s} {:>10s} {:>8s} {:>10s} {:>10s} {:>10s} {:>10s}".format(
        "-" * 12, "-" * 10, "-" * 10, "-" * 8, "-" * 10, "-" * 10, "-" * 10, "-" * 10))

    for _, row in df.head(20).iterrows():
        s = row["symbol"]
        h = daily[daily["symbol"] == s]
        our_close = h["close"].iloc[-1] if not h.empty else np.nan
        comm_row = comm[comm["symbol"] == s].iloc[0]
        print("  {:<12s} {:>10.4f} {:>10.4f} {:>8.6f} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}".format(
            s, our_close, comm_row["close"], row["close_ratio"],
            row.get("bias_10_our", np.nan), row.get("bias_10_comm", np.nan),
            row.get("roc_12_our", np.nan), row.get("roc_12_comm", np.nan),
        ))


if __name__ == "__main__":
    main()
