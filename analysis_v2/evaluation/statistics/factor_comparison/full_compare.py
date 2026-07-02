"""全面因子比较：我方 parquet vs 商业 CSV

按 volume/financial/risk/technical 分类分析，生成 Markdown 报告。
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import CACHE_DIR

logger = logging.getLogger(__name__)


def load_data(date_str: str):
    store = FactorStore(CACHE_DIR / "factors")
    df_our = store.read(date_str, "factors")

    date_file = date_str.replace("-", "")
    comm_csv = f"data_cache/ml_data/factors/{date_str[:4]}/factors_{date_file}.csv"
    df_comm = pd.read_csv(comm_csv)
    if "instrument" in df_comm.columns:
        df_comm["symbol"] = (
            df_comm["instrument"]
            .str.replace(".XSHE", ".SZ")
            .str.replace(".XSHG", ".SH")
        )
    if "trade_date" in df_comm.columns:
        df_comm["date"] = df_comm["trade_date"]
    logger.info("Ours: %d rows, %d cols", df_our.shape[0], df_our.shape[1])
    logger.info("Commercial: %d rows, %d cols", df_comm.shape[0], df_comm.shape[1])
    return df_our, df_comm


def normalize_symbols(df):
    if "symbol" not in df.columns:
        return df
    df = df.copy()
    df["symbol"] = (
        df["symbol"]
        .str.strip()
        .str.upper()
        .str.replace(".SZ", "")
        .str.replace(".SH", "")
        .str.replace(".XSHE", "")
        .str.replace(".XSHG", "")
    )
    return df


def compare_all_factors(df_our, df_comm, tolerance=0.01):
    df_our = normalize_symbols(df_our)
    df_comm = normalize_symbols(df_comm)

    skip_cols = {"date", "symbol", "instrument", "trade_date"}
    our_cols = set(df_our.columns) - skip_cols
    comm_cols = set(df_comm.columns) - skip_cols
    common_cols = our_cols & comm_cols

    logger.info("Overlapping factors: %d", len(common_cols))
    logger.info("Our-only factors:    %d", len(our_cols - comm_cols))
    logger.info("Comm-only factors:   %d", len(comm_cols - our_cols))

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
            "status": status,
            "n": n,
            "match_count": match_count,
            "match_rate": match_rate,
            "our_mean": float(np.mean(o)),
            "comm_mean": float(np.mean(c)),
            "mean_abs_diff": mean_abs,
            "mean_rel_diff": mean_rel,
            "corr": corr,
        }

    return results, match_stats, common_cols, our_cols, comm_cols


def _format_row(name, r):
    return "| {} | {} | {} | {:.1%} | {:.4f} | {:.4f} | {:.4f} | {:.3f} |\n".format(
        name,
        r["status"],
        r["n"],
        r["match_rate"],
        r["our_mean"],
        r["comm_mean"],
        r["mean_rel_diff"],
        r["corr"],
    )


def _format_missing_row(name):
    return f"| {name} | MISSING | 0 | 0% | - | - | - | - |\n"


def generate_report(
    date_str, results, match_stats, common_cols, our_cols, comm_cols, output_path=None
):
    match_n = match_stats.get("match", 0)
    diff_n = match_stats.get("diff", 0)
    no_data = match_stats.get("no_data", 0)

    skip = {"date", "symbol", "instrument", "trade_date"}
    our_only_count = len(our_cols - comm_cols - skip)
    comm_only_count = len(comm_cols - our_cols - skip)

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

    lines = []
    lines.append("# 因子全面对比报告\n")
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

    vol_list = [
        "VOL5",
        "VOL10",
        "VOL20",
        "VOL60",
        "VOL120",
        "VOL240",
        "DAVOL5",
        "DAVOL10",
        "DAVOL20",
        "VSTD10",
        "VSTD20",
        "VSTD6",
        "VROC6",
        "VROC12",
        "VEMA5",
        "VEMA10",
        "VEMA12",
        "VEMA26",
        "VOSC",
        "TVMA6",
        "TVMA20",
        "TVSTD6",
        "TVSTD20",
    ]

    lines.append("\n---\n\n## 成交量因子分析\n\n")
    lines.append(
        "| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n"
    )
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for f in vol_list:
        if f in results:
            lines.append(_format_row(f, results[f]))
        else:
            lines.append(_format_missing_row(f))

    tech_list = [
        "BIAS5",
        "BIAS10",
        "BIAS20",
        "BIAS60",
        "ROC6",
        "ROC12",
        "ROC20",
        "ROC60",
        "ROC120",
        "CCI10",
        "CCI15",
        "CCI20",
        "CCI88",
        "ATR14",
        "ATR6",
        "ATR14_raw",
        "ATR6_raw",
        "EMA5",
        "EMAC10",
        "EMAC12",
        "EMAC20",
        "EMAC26",
        "EMAC60",
        "EMAC120",
        "MAC5",
        "MAC10",
        "MAC20",
        "MAC60",
        "MAC120",
        "MACDC",
        "BBIC",
        "MASS",
        "PSY",
        "VR",
        "TRIX5",
        "TRIX10",
        "AR",
        "BR",
        "ARBR",
        "VDEA",
        "VDIFF",
        "VMACD",
        "WVAD",
        "MAWVAD",
        "PLRC6",
        "PLRC12",
        "PLRC24",
        "CR20",
        "single_day_VPT",
        "single_day_VPT_6",
        "single_day_VPT_12",
        "Volume1M",
        "Rank1M",
        "Price1M",
        "Price3M",
        "Price1Y",
        "Variance20",
        "Variance60",
        "Variance120",
        "Skewness20",
        "Skewness60",
        "Skewness120",
        "Kurtosis20",
        "Kurtosis60",
        "Kurtosis120",
        "sharpe_ratio_20",
        "sharpe_ratio_60",
        "sharpe_ratio_120",
        "boll_up",
        "boll_down",
        "bear_power",
        "bull_power",
        "money_flow_20",
        "fifty_two_week_close_rank",
        "historical_sigma",
        "momentum",
        "average_share_turnover_annual",
        "share_turnover_monthly",
        "arron_up_25",
        "arron_down_25",
    ]
    lines.append("\n---\n\n## 技术因子分析\n\n")
    lines.append(
        "| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n"
    )
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for f in tech_list:
        if f in results:
            lines.append(_format_row(f, results[f]))
        else:
            lines.append(_format_missing_row(f))

    fin_list = [
        "roe_ttm",
        "roa_ttm",
        "roic_ttm",
        "quick_ratio",
        "current_ratio",
        "super_quick_ratio",
        "long_debt_to_asset_ratio",
        "long_debt_to_working_capital_ratio",
        "cash_earnings_to_price_ratio",
        "inventory_turnover_rate",
        "asset_turnover_ttm",
        "operating_profit_to_operating_revenue",
        "operating_profit_to_total_profit",
        "total_operating_revenue_per_share",
        "total_operating_revenue_per_share_ttm",
        "total_operating_cost_ttm",
        "operating_cost_to_operating_revenue_ratio",
        "net_profit_to_total_operate_revenue_ttm",
        "total_profit_to_cost_ratio",
        "sales_to_price_ratio",
        "total_asset_growth_rate",
        "operating_profit_growth_rate",
        "sales_growth",
        "non_current_asset_ratio",
        "sale_expense_to_operating_revenue",
        "average_share_turnover_quarterly",
    ]
    lines.append("\n---\n\n## 财务因子分析\n\n")
    lines.append("| Factor | Status | N | Match% | RelDiff |\n")
    lines.append("|---|---|---|---|---|\n")
    for f in fin_list:
        if f in results:
            r = results[f]
            lines.append(
                "| {} | {} | {} | {:.1%} | {:.4f} |\n".format(
                    f, r["status"], r["n"], r["match_rate"], r["mean_rel_diff"]
                )
            )
        else:
            lines.append(f"| {f} | NOT_COMPUTED | 0 | 0% | - |\n")

    lines.append("\n---\n\n## 风险因子分析\n\n")
    lines.append("| Factor | Status | N | Match% | RelDiff |\n")
    lines.append("|---|---|---|---|---|\n")
    for f in ["beta_raw", "relative_strength", "maximum_margin", "beta", "momentum"]:
        if f in results:
            r = results[f]
            lines.append(
                "| {} | {} | {} | {:.1%} | {:.4f} |\n".format(
                    f, r["status"], r["n"], r["match_rate"], r["mean_rel_diff"]
                )
            )
        else:
            lines.append(f"| {f} | NOT_COMPUTED | 0 | 0% | - |\n")

    lines.append(f"\n---\n\n## 全部因子对比 ({len(results)} factors)\n\n")
    lines.append(f"### MATCH (>=90% within 1% tolerance) — {match_n} factors\n\n")
    lines.append(
        "| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n"
    )
    lines.append("|---|---|---|---|---|---|---|---|\n")
    lines.extend(match_lines)

    lines.append(f"\n### DIFF — {diff_n} factors\n\n")
    lines.append(
        "| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n"
    )
    lines.append("|---|---|---|---|---|---|---|---|\n")
    lines.extend(diff_lines)

    lines.append(f"\n### NO_DATA — {no_data} factors\n\n")
    lines.append(
        "| Factor | Status | N | Match% | OurMean | CommMean | RelDiff | Corr |\n"
    )
    lines.append("|---|---|---|---|---|---|---|---|\n")
    lines.extend(nodata_lines)

    if output_path:
        os.makedirs(
            os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
            exist_ok=True,
        )
        with open(output_path, "w") as f:
            f.writelines(lines)
        logger.info("Report written to %s", output_path)

    return lines


def run_full_compare(date_str: str, tolerance: float = 0.01, output: str | None = None):
    """运行全面因子对比"""
    df_our, df_comm = load_data(date_str)
    results, match_stats, common_cols, our_cols, comm_cols = compare_all_factors(
        df_our, df_comm, tolerance
    )

    logger.info(
        "Status: MATCH=%d, DIFF=%d, NO_DATA=%d",
        match_stats.get("match", 0),
        match_stats.get("diff", 0),
        match_stats.get("no_data", 0),
    )

    generate_report(
        date_str, results, match_stats, common_cols, our_cols, comm_cols, output
    )

    return {
        "date": date_str,
        "total_overlapping": len(common_cols),
        "match": match_stats.get("match", 0),
        "diff": match_stats.get("diff", 0),
        "no_data": match_stats.get("no_data", 0),
        "our_only": len(
            our_cols - comm_cols - {"date", "symbol", "instrument", "trade_date"}
        ),
        "comm_only": len(
            comm_cols - our_cols - {"date", "symbol", "instrument", "trade_date"}
        ),
    }
