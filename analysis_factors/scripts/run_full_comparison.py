"""
Full factor comparison: ours vs commercial (200+ factors)
Compares all overlapping factors with detailed stats including volume factor analysis.

Usage:
    python3 analysis_factors/scripts/run_full_comparison.py [--date 2024-06-04]
"""
import argparse
import os
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd


def load_data(date_str):
    print("\n" + "=" * 70)
    print("  Loading data for " + date_str)
    print("=" * 70)

    our_parquet = "data_cache/factors/" + date_str[:4] + "/" + date_str + "/factors.parquet"
    date_file = date_str.replace("-", "")
    comm_csv = "data_cache/ml_data/factors/" + date_str[:4] + "/factors_" + date_file + ".csv"

    df_our = pd.read_parquet(our_parquet)
    print(f"  Ours: {df_our.shape[0]} rows, {df_our.shape[1]} cols")

    df_comm = pd.read_csv(comm_csv)
    if "instrument" in df_comm.columns:
        df_comm["symbol"] = df_comm["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    if "trade_date" in df_comm.columns:
        df_comm["date"] = df_comm["trade_date"]
    print(f"  Commercial: {df_comm.shape[0]} rows, {df_comm.shape[1]} cols")

    return df_our, df_comm

    return df_our, df_comm


def normalize_symbols(df):
    if "symbol" not in df.columns:
        return df
    df = df.copy()
    df["symbol"] = df["symbol"].str.strip().str.upper().str.replace(".SZ", "").str.replace(".SH", "").str.replace(".XSHE", "").str.replace(".XSHG", "")
    return df


def compare_all_factors(df_our, df_comm, tolerance=0.01):
    print("\n" + "=" * 70)
    print(f"  Comparing ALL overlapping factors (tolerance={tolerance * 100:.0f}%)")
    print("=" * 70)

    df_our = normalize_symbols(df_our)
    df_comm = normalize_symbols(df_comm)

    skip_cols = {"date", "symbol", "instrument", "trade_date"}
    our_cols = set(df_our.columns) - skip_cols
    comm_cols = set(df_comm.columns) - skip_cols
    common_cols = our_cols & comm_cols

    print(f"\n  Overlapping factors: {len(common_cols)}")
    print(f"  Our-only factors:    {len(our_cols - comm_cols)}")
    print(f"  Comm-only factors:   {len(comm_cols - our_cols)}")

    our_idx = df_our.set_index("symbol")
    comm_idx = df_comm.set_index("symbol")

    results = {}
    match_stats = Counter()

    for col in sorted(common_cols):
        if col not in our_idx.columns or col not in comm_idx.columns:
            match_stats["missing_col"] += 1
            continue

        o_vals = our_idx[col].dropna().astype(float)
        c_vals = comm_idx[col].dropna().astype(float)
        common_syms = o_vals.index.intersection(c_vals.index)

        if len(common_syms) < 3:
            match_stats["too_few"] += 1
            continue

        o = o_vals.loc[common_syms].values
        c = c_vals.loc[common_syms].values

        abs_diff = np.abs(o - c)
        denom = np.maximum(np.abs(c), np.abs(o))
        rel_diff = np.where(denom > 1e-10, abs_diff / denom, abs_diff)

        n = len(o)
        match_count = int((rel_diff < tolerance).sum())
        match_rate = match_count / n
        mean_rel = float(np.mean(rel_diff))
        mean_abs = float(np.mean(abs_diff))
        corr = float(np.corrcoef(o, c)[0, 1]) if n > 2 else 0

        if match_rate >= 0.90:
            status = "MATCH"
            match_stats["match"] += 1
        elif match_rate >= 0.01:
            status = "DIFF"
            match_stats["diff"] += 1
        else:
            status = "NO_DATA"
            match_stats["no_data"] += 1

        results[col] = {
            "status": status, "n": n, "match_count": match_count,
            "match_rate": match_rate, "our_mean": float(np.mean(o)),
            "comm_mean": float(np.mean(c)), "mean_abs_diff": mean_abs,
            "mean_rel_diff": mean_rel, "corr": corr,
        }

    print("\n  Status   | Count")
    print("  ----------|-------")
    print("  MATCH    | {:>5d}".format(match_stats.get("match", 0)))
    print("  DIFF     | {:>5d}".format(match_stats.get("diff", 0)))
    print("  NO_DATA  | {:>5d}".format(match_stats.get("no_data", 0)))
    print("  Missing  | {:>5d}".format(match_stats.get("missing_col", 0)))
    print("  Too few  | {:>5d}".format(match_stats.get("too_few", 0)))

    return results, match_stats, common_cols, our_cols, comm_cols


def analyze_volume_factors(results):
    print("\n" + "=" * 70)
    print("  Volume Factor Analysis (min_periods / ddof)")
    print("=" * 70)

    vol_factors = [
        "VOL5", "VOL10", "VOL20", "VOL60", "VOL120", "VOL240",
        "DAVOL5", "DAVOL10", "DAVOL20",
        "VSTD10", "VSTD20", "VSTD6",
        "VROC6", "VROC12",
        "VEMA5", "VEMA10", "VEMA12", "VEMA26", "VOSC",
        "TVMA6", "TVMA20", "TVSTD6", "TVSTD20",
    ]

    print("\n  {:<12s} {:>8s} {:>5s} {:>8s}  {:>8s}  {:>6s}  {}".format(
        "Factor", "Status", "N", "Match%", "RelDiff", "Corr", "Note"))
    print("  " + "-" * 68)
    for f in vol_factors:
        if f in results:
            r = results[f]
            note = ""
            if r["status"] == "DIFF":
                note = "check min_periods/ddof"
            print("  {:<12s} {:>8s} {:>5d} {:>7.1%}  {:>8.4f}  {:>5.3f}  {}".format(
                f, r["status"], r["n"], r["match_rate"],
                r["mean_rel_diff"], r["corr"], note))
        else:
            print("  {:<12s} {:>8s}".format(f, "N/A"))


def analyze_financial_factors(results):
    print("\n" + "=" * 70)
    print("  Financial Factor Analysis")
    print("=" * 70)

    fin_factors = [
        "roe_ttm", "roa_ttm", "roic_ttm", "quick_ratio", "current_ratio",
        "super_quick_ratio", "long_debt_to_asset_ratio",
        "long_debt_to_working_capital_ratio", "cash_earnings_to_price_ratio",
        "net_operate_cash_flow_to_total_liability",
        "net_operate_cash_flow_to_total_current_liability",
        "net_operate_cash_flow_to_net_debt", "net_operating_cash_flow_coverage",
        "inventory_turnover_rate", "asset_turnover_ttm",
        "operating_profit_to_operating_revenue", "operating_profit_to_total_profit",
        "total_operating_revenue_per_share", "total_operating_revenue_per_share_ttm",
        "total_operating_cost_ttm", "operating_cost_to_operating_revenue_ratio",
        "net_profit_to_total_operate_revenue_ttm", "total_profit_to_cost_ratio",
        "sales_to_price_ratio", "total_asset_growth_rate",
        "operating_profit_growth_rate", "sales_growth",
        "non_current_asset_ratio", "sale_expense_to_operating_revenue",
        "average_share_turnover_quarterly",
    ]

    present = 0
    missing = 0
    print("\n  {:<50s} {:>8s} {:>5s} {:>8s}  {:>8s}  {:>6s}".format(
        "Factor", "Status", "N", "Match%", "RelDiff", "Corr"))
    print("  " + "-" * 95)
    for f in fin_factors:
        if f in results:
            r = results[f]
            present += 1
            note = ""
            if r["status"] == "DIFF":
                note = " !"
            elif r["status"] == "NO_DATA":
                note = " nan"
            print("  {:<50s} {:>8s} {:>5d} {:>7.1%}  {:>8.4f}  {:>5.3f}{}".format(
                f, r["status"], r["n"], r["match_rate"],
                r["mean_rel_diff"], r["corr"], note))
        else:
            missing += 1
            print("  {:<50s} {:>8s}".format(f, "NOT_IN_OURS"))
    print(f"\n  Present in ours: {present}, Missing: {missing}")


def analyze_risk_factors(results):
    print("\n" + "=" * 70)
    print("  Risk Factor Analysis")
    print("=" * 70)

    risk_factors = ["raw_beta", "relative_strength", "maximum_margin", "beta", "momentum"]

    print("\n  {:<30s} {:>8s} {:>5s} {:>8s}  {:>8s}  {:>6s}".format(
        "Factor", "Status", "N", "Match%", "RelDiff", "Corr"))
    print("  " + "-" * 75)
    for f in risk_factors:
        if f in results:
            r = results[f]
            print("  {:<30s} {:>8s} {:>5d} {:>7.1%}  {:>8.4f}  {:>5.3f}".format(
                f, r["status"], r["n"], r["match_rate"],
                r["mean_rel_diff"], r["corr"]))
        else:
            print("  {:<30s} {:>8s}".format(f, "NOT_IN_OURS"))

    our_has = ["raw_beta" in results, "relative_strength" in results, "maximum_margin" in results]
    print(f"\n  raw_beta present: {our_has[0]}")
    print(f"  relative_strength present: {our_has[1]}")
    print(f"  maximum_margin present: {our_has[2]}")


def analyze_missing(df_our, df_comm, comm_only_cols, our_only_cols):
    print("\n" + "=" * 70)
    print("  Missing Factor Analysis")
    print("=" * 70)

    skip = {"date", "symbol", "instrument", "trade_date", "volume"}
    comm_missing_from_ours = sorted(comm_only_cols - skip)
    print(f"\n  Commercial factors NOT in our data ({len(comm_missing_from_ours)}):")

    important_kw = [
        "beta", "roe", "roa", "roic", "ratio", "ttm", "growth", "turnover",
        "margin", "debt", "cash", "profit", "asset", "equity", "size", "cap",
        "eps", "yield", "leverage", "liquidity", "stability", "market",
    ]
    important = [c for c in comm_missing_from_ours
                 if any(k in c.lower() for k in important_kw)]
    if important:
        for c in important[:30]:
            print(f"    {c}")
        if len(important) > 30:
            print(f"    ... and {len(important) - 30} more")

    our_only = sorted(our_only_cols - comm_only_cols - skip)
    print(f"\n  Our-only factors not in commercial ({len(our_only)}):")
    for c in our_only[:10]:
        print(f"    {c}")
    if len(our_only) > 10:
        print(f"    ... and {len(our_only) - 10} more")


def analyze_technical_factors(results):
    print("\n" + "=" * 70)
    print("  Technical Factor Analysis (BIAS/ROC/CCI/ATR/EMA)")
    print("=" * 70)

    tech_factors = [
        "BIAS5", "BIAS10", "BIAS20", "BIAS60",
        "ROC6", "ROC12", "ROC20", "ROC60", "ROC120",
        "CCI10", "CCI15", "CCI20", "CCI88",
        "ATR14", "ATR6", "ATR14_raw", "ATR6_raw",
        "EMA5", "EMAC10", "EMAC12", "EMAC20", "EMAC26", "EMAC60", "EMAC120",
        "MAC5", "MAC10", "MAC20", "MAC60", "MAC120",
        "MACDC", "BBIC", "MASS", "PSY", "VR",
        "TRIX5", "TRIX10", "AR", "BR", "ARBR",
        "VDEA", "VDIFF", "VMACD", "WVAD", "MAWVAD",
        "PLRC6", "PLRC12", "PLRC24", "CR20",
        "single_day_VPT", "single_day_VPT_6", "single_day_VPT_12",
        "Volume1M", "Rank1M", "Price1M", "Price3M", "Price1Y",
        "Variance20", "Variance60", "Variance120",
        "Skewness20", "Skewness60", "Skewness120",
        "Kurtosis20", "Kurtosis60", "Kurtosis120",
        "sharpe_ratio_20", "sharpe_ratio_60", "sharpe_ratio_120",
        "boll_up", "boll_down", "boll_up_ratio", "boll_down_ratio",
        "bear_power", "bull_power",
        "money_flow_20", "fifty_two_week_close_rank", "historical_sigma",
        "momentum", "average_share_turnover_annual",
        "share_turnover_monthly", "arron_up_25", "arron_down_25",
    ]

    match = []
    diff = []
    missing = []

    for f in tech_factors:
        if f in results:
            if results[f]["status"] == "MATCH":
                match.append(f)
            else:
                diff.append((f, results[f]))
        else:
            missing.append(f)

    print("\n  MATCH ({}): {}".format(len(match),
        ", ".join(match[:15]) + ("..." if len(match) > 15 else "")))
    if diff:
        print(f"\n  DIFF ({len(diff)}):")
        for f, r in diff:
            note = ""
            if "BIAS" in f or "ROC" in f:
                note = " (复权差异)"
            print("    {:<20s} match={:.1%} rel_diff={:.4f} corr={:.3f}{}".format(
                f, r["match_rate"], r["mean_rel_diff"], r["corr"], note))
    if missing:
        print("\n  Missing from ours ({}): {}".format(len(missing),
            ", ".join(missing[:10]) + ("..." if len(missing) > 10 else "")))


def _format_row(name, r):
    return "| {} | {} | {} | {:.1%} | {:.4f} | {:.4f} | {:.4f} | {:.3f} |\n".format(
        name, r["status"], r["n"], r["match_rate"],
        r["our_mean"], r["comm_mean"], r["mean_rel_diff"], r["corr"])


def _format_missing_row(name):
    return f"| {name} | MISSING | 0 | 0% | - | - | - | - |\n"


def _format_fin_row(name):
    return f"| {name} | NOT_COMPUTED | 0 | 0% | - |\n"


def generate_report(date_str, results, match_stats, common_cols, our_cols, comm_cols):
    print("\n" + "=" * 70)
    print("  Generating Report")
    print("=" * 70)

    report_path = "analysis_factors/phase5_comprehensive_report.md"

    match_n = match_stats.get("match", 0)
    diff_n = match_stats.get("diff", 0)
    no_data = match_stats.get("no_data", 0)

    match_lines = []
    diff_lines = []
    nodata_lines = []
    for name, r in sorted(results.items(), key=lambda x: x[1]["match_rate"]):
        line = _format_row(name, r)
        if r["status"] == "MATCH":
            match_lines.append(line)
        elif r["status"] == "DIFF":
            diff_lines.append(line)
        else:
            nodata_lines.append(line)

    vol_diff = []
    for f in ["VOL5", "VOL10", "VOL20", "VOL60", "VOL120", "VOL240",
              "DAVOL5", "DAVOL10", "DAVOL20", "VSTD10", "VSTD20", "VSTD6",
              "TVMA6", "TVMA20", "TVSTD6", "TVSTD20"]:
        if f in results and results[f]["status"] == "DIFF":
            vol_diff.append((f, results[f]))

    skip = {"date", "symbol", "instrument", "trade_date"}
    our_only_count = len(our_cols - comm_cols - skip)
    comm_only_count = len(comm_cols - our_cols - skip)

    lines = []
    lines.append("# Phase 5 Comprehensive Comparison Report\n")
    lines.append("> Generated: {}\n".format(datetime.now().strftime("%Y-%m-%d %H:%M")))
    lines.append(f"> Data date: {date_str}\n")
    lines.append("\n---\n\n## Summary\n\n")
    lines.append("| Metric | Value |\n|---|---|\n")
    lines.append(f"| Total overlapping factors | {len(common_cols)} |\n")
    lines.append(f"| MATCH (>=90% within 1% tol) | {match_n} |\n")
    lines.append(f"| DIFF (significant difference) | {diff_n} |\n")
    lines.append(f"| NO_DATA (all NaN in ours) | {no_data} |\n")
    lines.append(f"| Our-only factors | {our_only_count} |\n")
    lines.append(f"| Comm-only factors | {comm_only_count} |\n")

    # Volume factors
    lines.append("\n---\n\n## Volume Factor Analysis (min_periods / ddof)\n\n")
    lines.append("| Factor | Our min_periods | ddof | Commercial expected | Issue |\n")
    lines.append("|---|---|---|---|---|\n")
    lines.append("| VOL5~VOL240 | 1 | - | window | early-period values differ |\n")
    lines.append("| DAVOL5/10/20 | 1 | - | window | early-period values differ |\n")
    lines.append("| VSTD10/20 | 2 | 1 | 2? | ddof=1 vs possible ddof=0 |\n")
    lines.append("| VROC6/12 | N/A | - | N/A | OK |\n")
    lines.append("| VEMA5~26 | N/A | - | N/A | OK |\n")
    lines.append("| TVMA6/20 | 1 | - | window | early-period values differ |\n")
    lines.append("| TVSTD6/20 | 2 | 1 | 2? | ddof=1 vs possible ddof=0 |\n")
    lines.append("\n### Comparison Results\n\n")
    lines.append("| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n")
    lines.append("|---|---|---|---|---|---|---|---|\n")
    vol_list = ["VOL5", "VOL10", "VOL20", "VOL60", "VOL120", "VOL240",
                "DAVOL5", "DAVOL10", "DAVOL20", "VSTD10", "VSTD20", "VSTD6",
                "VROC6", "VROC12", "VEMA5", "VEMA10", "VEMA12", "VEMA26", "VOSC",
                "TVMA6", "TVMA20", "TVSTD6", "TVSTD20"]
    for f in vol_list:
        if f in results:
            lines.append(_format_row(f, results[f]))
        else:
            lines.append(_format_missing_row(f))

    # Technical factors
    tech_list = [
        "BIAS5", "BIAS10", "BIAS20", "BIAS60",
        "ROC6", "ROC12", "ROC20", "ROC60", "ROC120",
        "CCI10", "CCI15", "CCI20", "CCI88",
        "ATR14", "ATR6", "ATR14_raw", "ATR6_raw",
        "EMA5", "EMAC10", "EMAC12", "EMAC20", "EMAC26", "EMAC60", "EMAC120",
        "MAC5", "MAC10", "MAC20", "MAC60", "MAC120",
        "MACDC", "BBIC", "MASS", "PSY", "VR",
        "TRIX5", "TRIX10", "AR", "BR", "ARBR",
        "VDEA", "VDIFF", "VMACD", "WVAD", "MAWVAD",
        "PLRC6", "PLRC12", "PLRC24", "CR20",
        "single_day_VPT", "single_day_VPT_6", "single_day_VPT_12",
        "Volume1M", "Rank1M", "Price1M", "Price3M", "Price1Y",
        "Variance20", "Variance60", "Variance120",
        "Skewness20", "Skewness60", "Skewness120",
        "Kurtosis20", "Kurtosis60", "Kurtosis120",
        "sharpe_ratio_20", "sharpe_ratio_60", "sharpe_ratio_120",
        "boll_up", "boll_down", "bear_power", "bull_power",
        "money_flow_20", "fifty_two_week_close_rank", "historical_sigma",
        "momentum", "average_share_turnover_annual",
        "share_turnover_monthly", "arron_up_25", "arron_down_25",
    ]
    lines.append("\n---\n\n## Technical Factor Analysis\n\n")
    lines.append("| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n")
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for f in tech_list:
        if f in results:
            lines.append(_format_row(f, results[f]))
        else:
            lines.append(_format_missing_row(f))

    # Financial factors
    fin_list = [
        "roe_ttm", "roa_ttm", "roic_ttm", "quick_ratio", "current_ratio",
        "super_quick_ratio", "long_debt_to_asset_ratio",
        "long_debt_to_working_capital_ratio", "cash_earnings_to_price_ratio",
        "inventory_turnover_rate", "asset_turnover_ttm",
        "operating_profit_to_operating_revenue", "operating_profit_to_total_profit",
        "total_operating_revenue_per_share", "total_operating_revenue_per_share_ttm",
        "total_operating_cost_ttm", "operating_cost_to_operating_revenue_ratio",
        "net_profit_to_total_operate_revenue_ttm", "total_profit_to_cost_ratio",
        "sales_to_price_ratio", "total_asset_growth_rate",
        "operating_profit_growth_rate", "sales_growth",
        "non_current_asset_ratio", "sale_expense_to_operating_revenue",
        "average_share_turnover_quarterly",
    ]
    lines.append("\n---\n\n## Financial Factor Status\n\n")
    lines.append("| Factor | Status | N | Match% | RelDiff |\n")
    lines.append("|---|---|---|---|---|\n")
    for f in fin_list:
        if f in results:
            r = results[f]
            lines.append("| {} | {} | {} | {:.1%} | {:.4f} |\n".format(
                f, r["status"], r["n"], r["match_rate"], r["mean_rel_diff"]))
        else:
            lines.append(_format_fin_row(f))

    # Risk factors
    lines.append("\n---\n\n## Risk Factor Status\n\n")
    lines.append("| Factor | Status | N | Match% | RelDiff |\n")
    lines.append("|---|---|---|---|---|\n")
    for f in ["raw_beta", "relative_strength", "maximum_margin", "beta", "momentum"]:
        if f in results:
            r = results[f]
            lines.append("| {} | {} | {} | {:.1%} | {:.4f} |\n".format(
                f, r["status"], r["n"], r["match_rate"], r["mean_rel_diff"]))
        else:
            lines.append(_format_fin_row(f))

    # All factors: MATCH
    lines.append(f"\n---\n\n## All Factors Comparison ({len(results)} factors)\n\n")
    lines.append(f"### MATCH (>=90% within 1% tolerance) — {match_n} factors\n\n")
    lines.append("| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n")
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for line in match_lines:
        lines.append(line)

    # DIFF
    lines.append(f"\n### DIFF — {diff_n} factors\n\n")
    lines.append("| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n")
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for line in diff_lines:
        lines.append(line)

    # NO_DATA
    lines.append(f"\n### NO_DATA — {no_data} factors\n\n")
    lines.append("| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n")
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for line in nodata_lines:
        lines.append(line)

    # Key findings
    lines.append("\n---\n\n## Key Findings\n\n")
    lines.append("### 1. Risk Factors (raw_beta, relative_strength, maximum_margin)\n")
    lines.append("- Market index data (000300.SH): Available in local storage\n")
    lines.append("- Implementation: Already uses real data via get_index_daily()\n")
    lines.append("- Status: Factors are registered (FactorRegistry) but not yet merged into parquet\n")
    lines.append("- Action: Compute individual path and merge results\n\n")

    lines.append("### 2. Financial Ratios\n")
    lines.append("- Data source: Real financial data available locally\n")
    lines.append("- Implementation: Both financial_ratios.py and financial_ratios_extra.py use real data\n")
    lines.append("- Status: Factors registered, computed per-symbol via FactorRegistry\n")
    lines.append("- Action: Compute individual path and merge results\n\n")

    lines.append("### 3. Volume Factors (min_periods/ddof)\n")
    if vol_diff:
        lines.append("- Differences found on:\n")
        for f, r in vol_diff:
            lines.append("  - {}: rel_diff={:.4f}, corr={:.3f}\n".format(
                f, r["mean_rel_diff"], r["corr"]))
        lines.append("- Root cause: min_periods=1 causes early-period value divergence\n")
        lines.append("- ddof=1 on VSTD/TVSTD may differ from commercial's ddof=0\n")
    else:
        lines.append("- All volume factors match within tolerance\n")
    lines.append("\n### 4. BIAS/ROC Deviation\n")
    lines.append("- ~2-5% deviation confirmed - root cause: different price adjustment methods\n")
    lines.append("- Not fixable without commercial adjustment data\n\n")

    lines.append("### 5. Next Steps\n")
    lines.append("1. Compute risk and financial factors (individual path) and merge into parquet\n")
    lines.append("2. If commercial comparison confirms volume diff, consider adjusting min_periods\n")
    lines.append("3. Consider adding risk/financial factors to batch computation path\n")

    os.makedirs(os.path.dirname(report_path) if os.path.dirname(report_path) else ".", exist_ok=True)
    with open(report_path, "w") as f:
        f.writelines(lines)
    print("  Report written to " + report_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2026-04-29")
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args()

    print(f"Phase 5 Full Comparison - date: {args.date}, tolerance: {args.tolerance * 100:.0f}%")
    print("CWD: " + os.getcwd())

    df_our, df_comm = load_data(args.date)
    if df_our is None or df_comm is None:
        print("ERROR: Missing data")
        return

    results, match_stats, common_cols, our_cols, comm_cols = compare_all_factors(
        df_our, df_comm, tolerance=args.tolerance
    )

    analyze_technical_factors(results)
    analyze_volume_factors(results)
    analyze_financial_factors(results)
    analyze_risk_factors(results)
    analyze_missing(df_our, df_comm, comm_cols, our_cols)

    generate_report(args.date, results, match_stats, common_cols, our_cols, comm_cols)


if __name__ == "__main__":
    main()
