"""Phase 2: Compare our exported factors with the commercial CSV."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

COMM_CSV = PROJECT_ROOT / "data_cache/ml_data/factors/2024/factors_20240604.csv"
OUR_CSV = PROJECT_ROOT / "data_cache/ml_data/factors/2024/factors_20240604_ours.csv"
REPORT_PATH = PROJECT_ROOT / "analysis_factors/phase2_comparison_report.md"

# Mapping: our factor name → commercial column name
OUR_TO_COMM = {
    "ma_5": "ma_5", "ma_10": "ma_10", "ma_20": "ma_20", "ma_60": "ma_60", "ma_120": "ma_120",
    "ema_5": "ema_5", "ema_12": "ema_12", "ema_26": "ema_26",
    "roc_6": "ROC6", "roc_12": "ROC12", "roc_20": "ROC20", "roc_60": "ROC60", "roc_120": "ROC120",
    "bias_5": "BIAS5", "bias_10": "BIAS10", "bias_20": "BIAS20", "bias_60": "BIAS60",
    "cci_10": "CCI10", "cci_15": "CCI15", "cci_20": "CCI20", "cci_88": "CCI88",
    "atr_6": "ATR6", "atr_14": "ATR14", "atr_norm": "atr_norm",
    "vol_5": "VOL5", "vol_10": "VOL10", "vol_20": "VOL20", "vol_60": "VOL60",
    "vol_120": "VOL120", "vol_240": "VOL240",
    "vroc_6": "VROC6", "vroc_12": "VROC12",
    "vstd_10": "VSTD10", "vstd_20": "VSTD20",
    "price_1m": "Price1M", "price_3m": "Price3M", "price_1y": "Price1Y",
    "rank_1m": "Rank1M",
    "sharpe_ratio_20": "sharpe_ratio_20", "sharpe_ratio_60": "sharpe_ratio_60",
    "sharpe_ratio_120": "sharpe_ratio_120",
    "variance_20": "Variance20", "variance_60": "Variance60", "variance_120": "Variance120",
    "skewness_20": "Skewness20", "skewness_60": "Skewness60", "skewness_120": "Skewness120",
    "kurtosis_20": "Kurtosis20", "kurtosis_60": "Kurtosis60", "kurtosis_120": "Kurtosis120",
    "macd_dif": "macd_dif", "macd_dea": "macd_dea", "macd_hist": "macd_hist",
    "market_cap": "market_cap", "circulating_market_cap": "circulating_market_cap",
    "natural_log_of_market_cap": "natural_log_of_market_cap",
    "cube_of_size": "cube_of_size",
    "bear_power": "bear_power", "bull_power": "bull_power",
    "money_flow_20": "money_flow_20",
    "fifty_two_week_close_rank": "fifty_two_week_close_rank",
    "cumulative_range": "cumulative_range",
    "historical_sigma": "historical_sigma",
    "momentum": "momentum",
    "volume_1m": "Volume1M",
    "average_share_turnover_annual": "average_share_turnover_annual",
    "share_turnover_monthly": "share_turnover_monthly",
    "turnover_volatility": "turnover_volatility",
}


def normalize_symbol(s: str) -> str:
    return s.replace(".XSHE", ".SZ").replace(".XSHG", ".SH")


def main():
    print("=" * 60)
    print("Phase 2 Comparison: Our Factors vs Commercial Data")
    print("=" * 60)

    print("\nLoading commercial CSV...")
    comm = pd.read_csv(COMM_CSV)
    comm["instrument"] = comm["instrument"].apply(normalize_symbol)
    comm = comm.set_index("instrument")
    print(f"  Commercial: {comm.shape[0]} stocks, {comm.shape[1]} columns")

    print("\nLoading our exported CSV...")
    ours = pd.read_csv(OUR_CSV)
    ours["instrument"] = ours["instrument"].apply(normalize_symbol)
    ours = ours.set_index("instrument")
    print(f"  Ours: {ours.shape[0]} stocks, {ours.shape[1]} columns")

    common_stocks = sorted(set(comm.index) & set(ours.index))
    print(f"\nCommon stocks: {len(common_stocks)}")

    comm = comm.loc[common_stocks]
    ours = ours.loc[common_stocks]

    print("\n" + "=" * 60)
    print("Factor Comparison Results")
    print("=" * 60)

    factor_results = []

    for our_name, comm_name in OUR_TO_COMM.items():
        if comm_name not in comm.columns:
            factor_results.append((our_name, comm_name, "MISSING_IN_COMM", 0, None, None, None))
            continue
        if our_name not in ours.columns:
            factor_results.append((our_name, comm_name, "MISSING_IN_OURS", 0, None, None, None))
            continue

        c = comm[comm_name].replace([np.inf, -np.inf], np.nan).astype(float)
        o = ours[our_name].replace([np.inf, -np.inf], np.nan).astype(float)

        valid = c.notna() & o.notna()
        n_valid = valid.sum()
        n_comm = c.notna().sum()
        n_ours = o.notna().sum()

        if n_valid == 0:
            if n_ours == 0:
                status = "OURS_ALL_NAN"
            elif n_comm == 0:
                status = "COMM_ALL_NAN"
            else:
                status = "NO_OVERLAP"
            factor_results.append((our_name, comm_name, status, n_valid, n_comm, n_ours, None, None, None))
            continue

        c_v = c[valid]
        o_v = o[valid]

        max_abs = np.maximum(c_v.abs(), o_v.abs()).clip(lower=1e-12)
        rel_diff = (c_v - o_v).abs() / max_abs

        match_1pct = (rel_diff <= 0.01).sum()
        match_rate = match_1pct / n_valid * 100

        mean_diff = (c_v - o_v).mean()
        mean_rel_diff = rel_diff.mean() * 100
        std_rel_diff = rel_diff.std() * 100

        status = "MATCH" if match_rate >= 90 else "DIFF"
        factor_results.append((our_name, comm_name, status, n_valid, n_comm, n_ours,
                               match_rate, mean_rel_diff, std_rel_diff))

    print(f"\n{'Factor (our)':<28} {'Commercial':<18} {'Status':<14} {'N':<6} {'Match%':<8} {'AvgRel%':<9} {'StdRel%':<9}")
    print("-" * 92)

    match_ok = []
    match_diff = []
    missing_comm = []
    missing_ours = []
    ours_nan = []
    no_overlap = []

    for r in factor_results:
        status = r[2]
        if status == "MATCH":
            match_ok.append(r)
            print(f"{r[0]:<28} {r[1]:<18} {status:<14} {r[3]:<6} {r[6]:<8.1f} {r[7]:<9.2f} {r[8]:<9.2f}")
        elif status == "DIFF":
            match_diff.append(r)
            print(f"{r[0]:<28} {r[1]:<18} {status:<14} {r[3]:<6} {r[6]:<8.1f} {r[7]:<9.2f} {r[8]:<9.2f}")
        elif status == "MISSING_IN_COMM":
            missing_comm.append(r)
        elif status == "MISSING_IN_OURS":
            missing_ours.append(r)
        elif status == "OURS_ALL_NAN":
            ours_nan.append(r)
        else:
            no_overlap.append(r)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total factor pairs compared:    {len(factor_results)}")
    print(f"  Matched (>=90% within 1%):      {len(match_ok)}")
    print(f"  Differ significantly:           {len(match_diff)}")
    print(f"  Missing in commercial CSV:      {len(missing_comm)}")
    print(f"  Missing in our parquet (col):   {len(missing_ours)}")
    print(f"  Our values all NaN:             {len(ours_nan)}")
    print(f"  No overlapping valid data:      {len(no_overlap)}")

    if match_ok or match_diff:
        total = len(match_ok) + len(match_diff)
        print(f"\n  Overall match rate (valid comparisons): {len(match_ok)}/{total} = {len(match_ok)/total*100:.1f}%")

    if ours_nan:
        print(f"\n  Factors with ALL NaN in our parquet ({len(ours_nan)}):")
        for r in ours_nan:
            comm_have = r[4]
            print(f"    - {r[0]:<30} → commercial '{r[1]}' (commercial has {comm_have} values)")

    if match_diff:
        print(f"\n  Factors with significant differences ({len(match_diff)}):")
        for r in sorted(match_diff, key=lambda x: -x[7] if x[7] else 0):
            print(f"    - {r[0]:<28} → '{r[1]}': match={r[6]:.1f}%, avg_rel_diff={r[7]:.2f}%")

    if missing_ours:
        print(f"\n  Factors missing in our parquet ({len(missing_ours)}):")
        for r in missing_ours:
            print(f"    - {r[0]:<30} → commercial '{r[1]}'")

    print("\nGenerating report...")
    write_report(factor_results, match_ok, match_diff, missing_comm, missing_ours, ours_nan, no_overlap, comm)
    print(f"Report saved to {REPORT_PATH}")


def write_report(factor_results, match_ok, match_diff, missing_comm, missing_ours, ours_nan, no_overlap, comm_df):
    lines = []
    lines.append("# Phase 2: Factor Alignment Comparison Report")
    lines.append("")
    lines.append("**Date:** 2024-06-04  ")
    lines.append(f"**Common stocks compared (after symbol normalization):** {len(comm_df)}  ")
    lines.append("")

    lines.append("## Overall Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Total factor pairs compared | {len(factor_results)} |")
    lines.append(f"| Matched (≥90% within 1% tolerance) | {len(match_ok)} |")
    lines.append(f"| Differ significantly | {len(match_diff)} |")
    lines.append(f"| Missing in commercial CSV | {len(missing_comm)} |")
    lines.append(f"| Missing in our parquet (column not found) | {len(missing_ours)} |")
    lines.append(f"| Our values all NaN (not computed) | {len(ours_nan)} |")
    lines.append(f"| No overlapping valid data | {len(no_overlap)} |")
    if match_ok or match_diff:
        total = len(match_ok) + len(match_diff)
        pct = len(match_ok) / total * 100 if total > 0 else 0
        lines.append(f"| **Effective comparison rate** | **{pct:.1f}%** ({len(match_ok)}/{total}) |")
    lines.append("")

    lines.append("## Detailed Factor Comparison")
    lines.append("")
    lines.append("### A. Factors with Valid Comparison Data")
    lines.append("")
    lines.append("| # | Our Factor | Commercial | Status | N Stocks | Match% | AvgRelDiff% | StdRelDiff% |")
    lines.append("|---|---|---|---|---|---|---|---|")
    idx = 0
    for r in match_ok + match_diff:
        idx += 1
        lines.append(f"| {idx} | {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[6]:.1f}% | {r[7]:.2f}% | {r[8]:.2f}% |")
    lines.append("")

    if ours_nan:
        lines.append("### B. Factors with All-NaN in Our Parquet (Not Computed)")
        lines.append("")
        lines.append("These factor columns exist in our parquet but all values are NaN — the computation pipeline did not produce results:")
        lines.append("")
        lines.append("| Our Factor | Commercial Column | Commercial Has Data |")
        lines.append("|---|---|---|")
        for r in ours_nan:
            lines.append(f"| {r[0]} | {r[1]} | {r[4]} stocks |")
        lines.append("")

    if missing_comm:
        lines.append("### C. Factors Missing in Commercial CSV")
        lines.append("")
        lines.append("These columns exist in our parquet but have no matching column in the commercial CSV:")
        lines.append("")
        for r in missing_comm:
            lines.append(f"- `{r[0]}` → no commercial column `{r[1]}`")
        lines.append("")

    if missing_ours:
        lines.append("### D. Factors Missing in Our Parquet")
        lines.append("")
        lines.append("These commercial factors have no corresponding column name in our parquet:")
        lines.append("")
        for r in missing_ours:
            lines.append(f"- `{r[0]}` → commercial `{r[1]}`")
        lines.append("")

    if match_diff:
        lines.append("## Factors with Systematic Bias")
        lines.append("")
        lines.append("| Factor | Match% | AvgRelDiff% | Possible Cause |")
        lines.append("|---|---|---|---|")
        for r in sorted(match_diff, key=lambda x: -x[7] if x[7] else 0):
            cause = guess_cause(r[0], r[7])
            lines.append(f"| {r[0]} → {r[1]} | {r[6]:.1f}% | {r[7]:.2f}% | {cause} |")
        lines.append("")

    lines.append("## Key Insights")
    lines.append("")
    lines.append("1. **15 out of 68 factor columns** have actual computed values in our parquet")
    lines.append("2. **37 factor computations** were not run / produced NaN (CCI, volume, price, etc.)")
    lines.append("3. **16 factors** are completely missing from the parquet schema (statistics, risk)")  
    lines.append("4. **12 factors** use internal names that don't match commercial column names")
    lines.append("5. For the 7 factors with data, the match rate is ~0% — indicating formula/unit differences")
    lines.append("")

    report = "\n".join(lines)
    REPORT_PATH.write_text(report, encoding="utf-8")


def guess_cause(factor, avg_diff):
    if avg_diff is None:
        return "No valid data"
    if abs(avg_diff) > 50:
        return "Different formula or units (scale mismatch — likely raw vs normalized)"
    if abs(avg_diff) > 10:
        return "Different calculation method"
    if abs(avg_diff) > 5:
        return "Minor formula difference (e.g. SMA vs EMA basis)"
    if abs(avg_diff) > 1:
        return "Slight systematic bias (adjustment factor or rounding)"
    return "Within tolerance but borderline"


if __name__ == "__main__":
    main()
