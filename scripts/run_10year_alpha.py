#!/usr/bin/env python3
"""
逐年处理 10 年历史 alpha 分析。

策略：
  1. 逐年加载因子数据，计算日度 alpha，保存 interim CSV
  2. 跳过已有 interim 文件的年份（支持断点续跑）
  3. 加载全部日度 alpha，计算月度汇总+显著性+滚动分析
"""

from __future__ import annotations

import gc
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")

# ── 项目路径 ──
PROJ = Path(__file__).resolve().parent.parent
os.chdir(str(PROJ))
sys.path.insert(0, str(PROJ))

# ── 维度定义 ──
DIMENSIONS = [
    "防御底仓(Defense)",
    "进攻Alpha(Alpha)",
    "小盘SMB(SMB)",
    "短线题材(Theme)",
    "成长性(Growth)",
    "杠杆风险(Leverage)",
    "会计质量(Accounting)",
    "交易活跃(Activity)",
    "技术摆动(Oscillator)",
    "流动性偿债(Liquidity)",
    "运营效率(Efficiency)",
    "现金流质量(CashFlow)",
    "分析师预期(Analyst)",
]

# ── 配置 ──
DATA_DIR = "data_cache/factors"
FR_PATH = "data_cache/temp/evaluation/market_analysis/future_return_1d.parquet"
CATALOG_PATH = "data_cache/temp/evaluation/market_analysis/dimension_factor_catalog.csv"
OUTPUT_DIR = "data_cache/temp/evaluation/market_analysis/v2_10year_20260703"
MAX_NAN_RATIO = 0.80
MAX_DIM_FACTORS = 20

YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 因子列的关键词映射 ──
DIMENSION_KEYWORDS = {
    "防御底仓(Defense)": [],
    "进攻Alpha(Alpha)": ["alpha", "alphalens"],
    "小盘SMB(SMB)": ["smb", "size", "市值", "cap"],
    "短线题材(Theme)": ["theme", "concept", "topic", "momentum_short", "reversal"],
    "成长性(Growth)": ["growth", "g_", "yoy", "qoq", "profitg", "revg"],
    "杠杆风险(Leverage)": ["leverage", "debt", "liability", "solvency", "debt_to"],
    "会计质量(Accounting)": ["accrual", "quality", "accounting", "earnings_quality"],
    "交易活跃(Activity)": ["turnover", "activity", "amt", "dollar_volume"],
    "技术摆动(Oscillator)": ["rsi", "macd", "bband", "oscillat", "william", "cci"],
    "流动性偿债(Liquidity)": [
        "liquid",
        "liquidity",
        "current_ratio",
        "quick_ratio",
        "cash_ratio",
    ],
    "运营效率(Efficiency)": ["efficiency", "turnover_asset", "asset_turn"],
    "现金流质量(CashFlow)": ["cashflow", "fcf", "ocf", "cf_", "cash_flow"],
    "分析师预期(Analyst)": [
        "analyst",
        "estimates",
        "rating",
        "target_price",
        "consensus",
    ],
}


def load_daily_factors_by_year(year: int) -> pd.DataFrame:
    """加载单年的因子数据（file-group 模式）。"""
    year_dir = os.path.join(DATA_DIR, str(year))
    if not os.path.isdir(year_dir):
        return pd.DataFrame()

    date_dirs = sorted(
        d
        for d in os.listdir(year_dir)
        if os.path.isdir(os.path.join(year_dir, d)) and d.count("-") == 2
    )
    if not date_dirs:
        return pd.DataFrame()

    all_dfs = []
    t0 = time.time()
    for date_dir_name in date_dirs:
        date_dir = os.path.join(year_dir, date_dir_name)
        first = True
        for fname in sorted(os.listdir(date_dir)):
            if not fname.endswith(".parquet"):
                continue
            fpath = os.path.join(date_dir, fname)
            try:
                df = pd.read_parquet(fpath)
                if df.empty:
                    continue
                if first:
                    all_dfs.append(df)
                    first = False
                else:
                    common = set(all_dfs[-1].columns) & set(df.columns)
                    key_cols = [
                        c
                        for c in ("instrument", "date", "trade_date", "symbol")
                        if c in common
                    ]
                    if key_cols:
                        for k in key_cols:
                            if k in all_dfs[-1].columns and k in df.columns:
                                if all_dfs[-1][k].dtype != df[k].dtype:
                                    all_dfs[-1][k] = pd.to_datetime(
                                        all_dfs[-1][k]
                                    ).dt.strftime("%Y-%m-%d")
                                    df[k] = pd.to_datetime(df[k]).dt.strftime(
                                        "%Y-%m-%d"
                                    )
                        all_dfs[-1] = all_dfs[-1].merge(df, on=key_cols, how="outer")
                    else:
                        for col in df.columns:
                            if col not in all_dfs[-1].columns:
                                all_dfs[-1][col] = df[col]
            except Exception as e:
                print(f"    WARN {date_dir_name}/{fname}: {e}", file=sys.stderr)

    if not all_dfs:
        return pd.DataFrame()

    full = pd.concat(all_dfs, ignore_index=True)
    print(
        f"  {year}: {len(full):,} rows, {full.shape[1]} cols ({time.time() - t0:.0f}s)"
    )
    return full


def load_factor_catalog() -> pd.DataFrame:
    if os.path.exists(CATALOG_PATH):
        return pd.read_csv(CATALOG_PATH)
    return pd.DataFrame()


def get_dimension_factors(
    df: pd.DataFrame, dim_name: str, factor_catalog: pd.DataFrame | None = None
) -> list[str]:
    """获取某维度的候选代理因子列名。"""
    if factor_catalog is not None and not factor_catalog.empty:
        catalog_factors = factor_catalog[factor_catalog["dimension"] == dim_name][
            "factor"
        ].tolist()
        avail = [c for c in catalog_factors if c in df.columns]
        if len(avail) >= 1:
            return avail

    candidate_keywords = DIMENSION_KEYWORDS.get(dim_name, [])
    matched = []
    for col in df.columns:
        col_lower = col.lower()
        for kw in candidate_keywords:
            if kw.lower() in col_lower:
                matched.append(col)
                break
    if len(matched) >= 1:
        return matched

    # Fallback: return top-20 numeric columns with lowest NaN ratio
    meta_cols = {
        "instrument",
        "symbol",
        "date",
        "trade_date",
        "close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "is_suspended",
        "is_st",
        "risk_flag",
        "date_norm",
        "date_str",
    }
    numeric = [
        c for c in df.select_dtypes(include=[np.number]).columns if c not in meta_cols
    ]
    # Sort by NaN ratio (ascending) so best-coverage columns come first
    nan_ratios = {c: df[c].isna().mean() if c in df.columns else 1.0 for c in numeric}
    numeric_sorted = sorted(numeric, key=lambda c: nan_ratios[c])
    return numeric_sorted[:20]


def compute_dim_zscore(df_day: pd.DataFrame, factor_cols: list[str]) -> pd.Series:
    """对单日截面计算复合 z-score。"""
    avail = [c for c in factor_cols if c in df_day.columns]
    if not avail:
        return pd.Series(np.nan, index=df_day.index)

    sub = df_day[avail].copy()
    z_list = []
    for col in avail:
        s = sub[col].astype(float).replace([np.inf, -np.inf], np.nan)
        if s.isna().all():
            continue
        mu, sd = s.mean(), s.std()
        if sd == 0 or pd.isna(sd):
            continue
        z = (s - mu) / sd
        z = z.clip(-3, 3)
        z_list.append(z)

    if not z_list:
        return pd.Series(np.nan, index=df_day.index)

    return sum(z_list) / len(z_list)


def compute_daily_alpha_for_year(
    year_df: pd.DataFrame, dim_factor_cols: dict
) -> list[dict]:
    """Compute daily alpha for each dimension."""
    dates_sorted = sorted(year_df["date_norm"].unique())
    daily_records = []
    t0 = time.time()
    for i, date in enumerate(dates_sorted):
        if i % 50 == 0:
            print(
                f"    [{i}/{len(dates_sorted)}] {pd.Timestamp(date).date()} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        day_df = year_df[year_df["date_norm"] == date]
        if "future_return_1d" not in day_df.columns:
            continue
        valid = day_df.dropna(subset=["future_return_1d"])
        if len(valid) < 100:
            continue
        market_ret = valid["future_return_1d"].mean()
        row = {"date": date}
        for dim_name in DIMENSIONS:
            cols = dim_factor_cols.get(dim_name, [])
            if not cols:
                continue
            score = compute_dim_zscore(valid, cols)
            if score.isna().all():
                continue
            v = valid.copy()
            v["_score"] = score
            v = v.dropna(subset=["_score"])
            if len(v) < 50:
                continue
            n_top = max(30, int(len(v) * 0.1))
            top = v.nlargest(n_top, "_score")
            alpha = top["future_return_1d"].mean() - market_ret
            row[dim_name] = alpha
        if len(row) > 1:
            daily_records.append(row)
    print(
        f"    [{len(dates_sorted)}/{len(dates_sorted)}] done ({time.time() - t0:.0f}s) - {len(daily_records)} days"
    )
    return daily_records


def process_year(
    year: int, fr_df: pd.DataFrame | None, factor_catalog: pd.DataFrame
) -> pd.DataFrame:
    """Process one year: load data, compute daily alpha, save interim."""
    interim_path = os.path.join(OUTPUT_DIR, f"daily_alpha_{year}.csv")
    if os.path.exists(interim_path):
        sz = os.path.getsize(interim_path)
        print(f"  >> {year}: skip (interim exists, {sz / 1024:.0f} KB)")
        return pd.read_csv(interim_path)

    print(f"\n  {'=' * 60}")
    print(f"  Processing {year}")
    print(f"  {'=' * 60}")

    # Step 1: load factor data
    full = load_daily_factors_by_year(year)
    if full.empty:
        print(f"  SKIP {year}: no data")
        return pd.DataFrame()

    # Normalize date
    date_col = None
    for col in ["trade_date", "date"]:
        if col in full.columns:
            date_col = col
            break
    if date_col is None:
        return pd.DataFrame()
    full["date_norm"] = pd.to_datetime(full[date_col].astype(str), errors="coerce")
    full = full.dropna(subset=["date_norm"])

    id_col = "instrument" if "instrument" in full.columns else "symbol"
    full = full.sort_values(["date_norm", id_col])

    # Normalize symbol to lowercase for merge consistency across years
    if "symbol" in full.columns:
        full["symbol"] = full["symbol"].str.lower()

    # Merge future_return_1d
    if fr_df is not None:
        fr_year = fr_df[fr_df["date"].dt.year == year].copy()
        fr_year["symbol"] = fr_year["symbol"].str.lower()
        # Drop future_return_1d if factor data already has it (2026+ alpha files)
        if "future_return_1d" in full.columns:
            full = full.drop(columns=["future_return_1d"])
        if "symbol" in fr_year.columns:
            fr_year = fr_year.rename(columns={"symbol": id_col})
        if not fr_year.empty:
            full["date_str"] = full["date_norm"].dt.strftime("%Y-%m-%d")
            fr_year["date_str"] = fr_year["date"].dt.strftime("%Y-%m-%d")
            full = full.merge(
                fr_year[[id_col, "date_str", "future_return_1d"]],
                on=[id_col, "date_str"],
                how="left",
            )
            filled = full["future_return_1d"].notna().sum()
            print(
                f"  future_return_1d: {filled:,}/{len(full):,} ({filled / len(full):.1%})"
            )

    # Select dimension factors
    dim_factor_cols = {}
    for dim in DIMENSIONS:
        cols = get_dimension_factors(full, dim, factor_catalog)
        cols = [c for c in cols if full[c].isna().mean() <= MAX_NAN_RATIO]
        cols = cols[:MAX_DIM_FACTORS]
        dim_factor_cols[dim] = cols
    active_dims = sum(1 for v in dim_factor_cols.values() if v)
    total_factors = sum(len(v) for v in dim_factor_cols.values())
    print(
        f"  dims: {active_dims}/{len(DIMENSIONS)} active, {total_factors} proxy factors total"
    )

    # Compute daily alpha
    daily_records = compute_daily_alpha_for_year(full, dim_factor_cols)

    # Free memory
    del full
    gc.collect()

    if not daily_records:
        print(f"  {year}: no alpha computed")
        return pd.DataFrame()

    df_out = pd.DataFrame(daily_records)
    df_out.to_csv(interim_path, index=False)
    print(f"  SAVED {year}: {len(df_out)} days -> {interim_path}")
    return df_out


def compute_monthly_summary(all_daily: pd.DataFrame):
    """Compute monthly aggregation + significance + rolling + correlation."""
    print(f"\n{'=' * 70}")
    print("  Computing monthly summary + stats")
    print(f"{'=' * 70}")

    daily_df = all_daily.sort_values("date").reset_index(drop=True)
    daily_df["date"] = pd.to_datetime(daily_df["date"])

    year_counts = daily_df["date"].dt.year.value_counts().sort_index().to_dict()
    print(f"  Total days: {len(daily_df)}, years: {year_counts}")

    # Monthly
    daily_df["month"] = daily_df["date"].dt.to_period("M")
    monthly_mean = daily_df.groupby("month")[DIMENSIONS].mean()
    monthly_se = daily_df.groupby("month")[DIMENSIONS].sem()

    # t-test
    sig_matrix = pd.DataFrame(index=monthly_mean.index, columns=DIMENSIONS, dtype=bool)
    pvalue_matrix = pd.DataFrame(
        index=monthly_mean.index, columns=DIMENSIONS, dtype=float
    )
    for dim in DIMENSIONS:
        if dim not in monthly_mean.columns:
            continue
        for month in monthly_mean.index:
            daily_alpha = daily_df.loc[daily_df["month"] == month, dim].dropna()
            if len(daily_alpha) < 3:
                sig_matrix.loc[month, dim] = False
                pvalue_matrix.loc[month, dim] = np.nan
                continue
            _, p_val = scipy_stats.ttest_1samp(daily_alpha, 0, alternative="greater")
            sig_matrix.loc[month, dim] = bool(p_val < 0.05)
            pvalue_matrix.loc[month, dim] = float(p_val)

    # Summary
    summary_rows = []
    for dim in DIMENSIONS:
        if dim not in monthly_mean.columns:
            continue
        m = monthly_mean[dim].dropna()
        if len(m) == 0:
            continue
        pos_months = (m > 0).sum()
        total_months = len(m)
        sig_months = int(sig_matrix[dim].sum()) if dim in sig_matrix.columns else 0
        summary_rows.append(
            {
                "维度": dim,
                "总月数": total_months,
                "正alpha月数": pos_months,
                "贡献率": pos_months / total_months,
                "显著月数": sig_months,
                "显著率": sig_months / total_months if total_months > 0 else 0,
                "月均alpha": m.mean(),
                "累计alpha": m.sum(),
                "最佳月份": str(m.idxmax()),
                "最佳alpha": m.max(),
            }
        )

    summary_df = pd.DataFrame(summary_rows)

    # Rolling 12-month
    rolling_alpha = (
        daily_df.set_index("date")[DIMENSIONS]
        .rolling(window=252, min_periods=120)
        .mean()
        .resample("ME")
        .mean()
    )
    rolling_count = (
        daily_df.set_index("date")[DIMENSIONS]
        .rolling(window=252, min_periods=120)
        .count()
        .resample("ME")
        .mean()
    )

    # Correlation
    corr_matrix = monthly_mean[DIMENSIONS].corr()

    # Save
    summary_df.to_csv(
        os.path.join(OUTPUT_DIR, "historical_alpha_summary_v2.csv"), index=False
    )
    monthly_mean.to_csv(os.path.join(OUTPUT_DIR, "historical_alpha_monthly_v2.csv"))
    monthly_se.to_csv(os.path.join(OUTPUT_DIR, "historical_alpha_monthly_se_v2.csv"))
    sig_matrix.to_csv(os.path.join(OUTPUT_DIR, "historical_alpha_significance_v2.csv"))
    pvalue_matrix.to_csv(os.path.join(OUTPUT_DIR, "historical_alpha_pvalues_v2.csv"))
    rolling_alpha.to_csv(os.path.join(OUTPUT_DIR, "historical_alpha_rolling_v2.csv"))
    rolling_count.to_csv(
        os.path.join(OUTPUT_DIR, "historical_alpha_rolling_count_v2.csv")
    )
    corr_matrix.to_csv(os.path.join(OUTPUT_DIR, "historical_alpha_correlation_v2.csv"))
    daily_df.to_csv(
        os.path.join(OUTPUT_DIR, "historical_alpha_daily_v2.csv"), index=False
    )

    # Print
    print(
        f"\n  {'维度':<24s} {'月数':>4s} {'正月':>4s} {'贡献率':>7s} {'显著月':>5s} {'月均alpha':>8s} {'累计alpha':>8s}"
    )
    print("  " + "-" * 70)
    for _, r in summary_df.iterrows():
        print(
            f"  {r['维度']:<24s} {r['总月数']:>4d} {r['正alpha月数']:>4d} "
            f"{r['贡献率']:>6.1%} {r['显著月数']:>5d} {r['月均alpha']:>+7.4f} {r['累计alpha']:>+7.4f}"
        )

    print(f"\n  Output: {OUTPUT_DIR}/")
    for fname in [
        "historical_alpha_summary_v2.csv",
        "historical_alpha_monthly_v2.csv",
        "historical_alpha_significance_v2.csv",
        "historical_alpha_pvalues_v2.csv",
        "historical_alpha_rolling_v2.csv",
        "historical_alpha_correlation_v2.csv",
        "historical_alpha_daily_v2.csv",
    ]:
        fpath = os.path.join(OUTPUT_DIR, fname)
        sz = os.path.getsize(fpath) if os.path.exists(fpath) else 0
        print(f"  {'OK' if sz else '--'} {fname} ({sz / 1024:.0f} KB)")


def main():
    print(f"  {'#' * 70}")
    print(f"  #  10-Year Historical Alpha Analysis ({min(YEARS)}-{max(YEARS)})")
    print(f"  #  Output: {OUTPUT_DIR}")
    print(f"  {'#' * 70}")

    # Load future_return_1d once
    fr_df = None
    if os.path.exists(FR_PATH):
        fr_df = pd.read_parquet(FR_PATH)
        fr_df["date"] = pd.to_datetime(fr_df["date"])
        fr_years = sorted(fr_df["date"].dt.year.unique())
        print(
            f"\n  future_return_1d: {len(fr_df):,} rows, years {fr_years[0]}-{fr_years[-1]}"
        )
    else:
        print("\n  WARN: future_return_1d.parquet not found!")

    factor_catalog = load_factor_catalog()
    print(f"  factor_catalog: {len(factor_catalog)} mappings")

    # Process each year
    all_daily = []
    for year in YEARS:
        df_year = process_year(year, fr_df, factor_catalog)
        if not df_year.empty:
            all_daily.append(df_year)

    if not all_daily:
        print("\n  FATAL: no daily alpha data produced")
        return

    # Combine
    daily_combined = pd.concat(all_daily, ignore_index=True)
    print(f"\n  {'=' * 60}")
    print(f"  Combined: {len(daily_combined)} trading days")
    daily_combined["date"] = pd.to_datetime(daily_combined["date"])
    print(f"  Range: {daily_combined['date'].min()} -> {daily_combined['date'].max()}")

    daily_combined.to_csv(
        os.path.join(OUTPUT_DIR, "daily_alpha_all_years.csv"), index=False
    )

    compute_monthly_summary(daily_combined)


if __name__ == "__main__":
    t_start = time.time()
    main()
    print(f"\n  Total time: {(time.time() - t_start) / 60:.1f} min")
