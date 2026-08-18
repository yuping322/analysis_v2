#!/usr/bin/env python3
"""
按年分批运行历史 alpha 验证 — 避免一次加载 10 年数据到内存。
逐年后合成最终结果。
"""

import gc
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

# 复用 v2 脚本的函数
sys.path.insert(0, os.path.dirname(__file__))
from historical_dim_alpha_v2 import (
    DIMENSIONS,
    compute_dim_zscore,
    get_dimension_factors,
    load_factor_catalog,
)

DATA_DIR = "data_cache/factors/consolidated"
OUTPUT_DIR = "data_cache/temp/evaluation/market_analysis"
ALL_YEARS = list(range(2017, 2027))  # 2017..2026


def load_year_data(year: int) -> pd.DataFrame:
    """加载单年 consolidated 数据。"""
    year_dir = os.path.join(DATA_DIR, str(year))
    if not os.path.isdir(year_dir):
        return pd.DataFrame()

    files = sorted(
        f
        for f in os.listdir(year_dir)
        if f.startswith("factors_") and f.endswith(".parquet")
    )
    if not files:
        return pd.DataFrame()

    t0 = time.time()
    all_dfs = []
    for fname in files:
        fpath = os.path.join(year_dir, fname)
        try:
            df = pd.read_parquet(fpath)
            if not df.empty:
                all_dfs.append(df)
        except Exception as e:
            print(f"    ⚠️  {fname}: {e}", flush=True)

    if not all_dfs:
        return pd.DataFrame()

    full = pd.concat(all_dfs, ignore_index=True)
    del all_dfs
    gc.collect()

    # Normalize date
    date_col = None
    for c in ["trade_date", "date"]:
        if c in full.columns:
            date_col = c
            break
    if date_col is None:
        return pd.DataFrame()

    full["date"] = pd.to_datetime(full[date_col], errors="coerce")
    full = full.dropna(subset=["date"])
    id_col = "instrument" if "instrument" in full.columns else "symbol"
    full = full.sort_values(["date", id_col])

    elapsed = time.time() - t0
    print(
        f"    {year}: {len(files)} 文件, {len(full):,} 行 x {len(full.columns)} 列 ({elapsed:.1f}s)",
        flush=True,
    )
    return full


def merge_future_return(full: pd.DataFrame) -> pd.DataFrame:
    """合并 future_return_1d。"""
    fr_path = f"{OUTPUT_DIR}/future_return_1d.parquet"
    if not os.path.exists(fr_path):
        return full

    id_col = "instrument" if "instrument" in full.columns else "symbol"
    if "future_return_1d" in full.columns:
        full = full.drop(columns=["future_return_1d"])

    fr_df = pd.read_parquet(fr_path)
    fr_df["date"] = pd.to_datetime(fr_df["date"])
    fr_df["symbol"] = fr_df["symbol"].astype(str)
    full[id_col] = full[id_col].astype(str)
    fr_df = fr_df.rename(columns={"symbol": id_col})

    full = full.merge(fr_df, on=[id_col, "date"], how="left")
    if "future_return_1d" not in full.columns:
        for suffix in ["_x", "_y", ""]:
            col = f"future_return_1d{suffix}"
            if col in full.columns:
                full.rename(columns={col: "future_return_1d"}, inplace=True)
                break
    return full


def compute_daily_alpha(full: pd.DataFrame, dim_factor_cols: dict) -> pd.DataFrame:
    """按日计算每个维度的 alpha (top 10% z-score 的均等权 future_return)。"""
    records = []
    dates_sorted = sorted(full["date"].unique())
    n_dates = len(dates_sorted)
    t0 = time.time()

    for i, date in enumerate(dates_sorted):
        if i % 50 == 0 and i > 0:
            elapsed = time.time() - t0
            eta = elapsed / i * (n_dates - i)
            print(
                f"      [{i}/{n_dates}] {date.date()!s} ({elapsed:.0f}s, ETA {eta:.0f}s)",
                flush=True,
            )

        day_df = full[full["date"] == date]
        if "future_return_1d" not in day_df.columns:
            continue

        fr = day_df["future_return_1d"].values.astype(float)
        record = {"date": date}

        for dim in DIMENSIONS:
            cols = dim_factor_cols.get(dim, [])
            if not cols:
                continue
            score = compute_dim_zscore(day_df, cols, nan_filter=False)
            if score.isna().all():
                continue

            # Top 10% by z-score, mean future return
            threshold = score.quantile(0.9, interpolation="higher")
            top_mask = score >= threshold
            if top_mask.sum() < 2:
                continue
            top_fr = fr[top_mask.values]
            record[dim] = np.nanmean(top_fr)

        records.append(record)

    if not records:
        return pd.DataFrame()

    daily_df = pd.DataFrame(records)
    for c in DIMENSIONS:
        if c not in daily_df.columns:
            daily_df[c] = np.nan
    return daily_df.sort_values("date").reset_index(drop=True)


def combine_all_years() -> pd.DataFrame:
    """读取所有年份的 daily alpha 并合并。"""
    parts = []
    for yr in ALL_YEARS:
        path = f"{OUTPUT_DIR}/cache/daily_alpha_{yr}.parquet"
        if os.path.exists(path):
            df = pd.read_parquet(path)
            parts.append(df)
            print(f"  {yr}: {len(df)} 天", flush=True)

    if not parts:
        return pd.DataFrame()
    combined = (
        pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
    )
    print(f"  合并: {len(combined)} 行", flush=True)
    return combined


def compute_monthly_stats(daily_df: pd.DataFrame) -> dict:
    """月度聚合 + t-test + 概要统计。"""
    daily_df["month"] = daily_df["date"].dt.to_period("M")

    monthly_mean = daily_df.groupby("month")[DIMENSIONS].mean()
    monthly_se = daily_df.groupby("month")[DIMENSIONS].sem()
    monthly_count = daily_df.groupby("month")[DIMENSIONS].count()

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
            _t_stat, p_val = stats.ttest_1samp(daily_alpha, 0, alternative="greater")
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
        total = len(m)
        sig_months = sig_matrix[dim].sum() if dim in sig_matrix.columns else 0
        summary_rows.append(
            {
                "维度": dim,
                "总月数": total,
                "正alpha月数": pos_months,
                "贡献率": pos_months / total,
                "显著月数": sig_months,
                "显著率": sig_months / total if total > 0 else 0,
                "月均alpha": m.mean(),
                "累计alpha": m.sum(),
                "最佳月份": str(m.idxmax()),
                "最佳alpha": m.max(),
            }
        )

    roll_window = 12 * 21
    rolling_alpha = (
        daily_df.set_index("date")[DIMENSIONS]
        .rolling(window=roll_window, min_periods=roll_window // 2)
        .mean()
        .resample("ME")
        .mean()
    )

    corr = monthly_mean[DIMENSIONS].corr()

    return {
        "monthly_mean": monthly_mean,
        "monthly_se": monthly_se,
        "monthly_count": monthly_count,
        "sig": sig_matrix,
        "pvals": pvalue_matrix,
        "summary": pd.DataFrame(summary_rows),
        "rolling": rolling_alpha,
        "corr": corr,
    }


def main():
    os.makedirs(f"{OUTPUT_DIR}/cache", exist_ok=True)
    factor_catalog = load_factor_catalog()

    # Pre-compute dimension factors
    print("Step 0: 预计算维度因子映射...", flush=True)
    sample_df = None
    for yr in ALL_YEARS:
        yr_dir = os.path.join(DATA_DIR, str(yr))
        if not os.path.isdir(yr_dir):
            continue
        files = sorted(
            f
            for f in os.listdir(yr_dir)
            if f.startswith("factors_") and f.endswith(".parquet")
        )
        if files:
            sample_df = pd.read_parquet(os.path.join(yr_dir, files[0]))
            break

    if sample_df is None:
        print("❌ 无数据", flush=True)
        return

    dim_factor_cols = {}
    for dim in DIMENSIONS:
        cols = get_dimension_factors(sample_df, dim, factor_catalog)
        dim_factor_cols[dim] = cols[:20]
        print(f"  {dim:<24s}: {len(cols)} 代理因子", flush=True)

    # Process each year
    print("\nStep 1-3: 按年计算每日 alpha...", flush=True)
    for yr in ALL_YEARS:
        cache_path = f"{OUTPUT_DIR}/cache/daily_alpha_{yr}.parquet"
        if os.path.exists(cache_path):
            n = len(pd.read_parquet(cache_path))
            print(f"  {yr}: 已缓存 ({n} 天), 跳过", flush=True)
            continue

        full = load_year_data(yr)
        if full.empty:
            continue

        full = merge_future_return(full)
        if "future_return_1d" not in full.columns:
            print(f"    ⚠️  {yr}: 无 future_return_1d, 跳过", flush=True)
            continue

        daily = compute_daily_alpha(full, dim_factor_cols)
        if daily.empty:
            print(f"    ⚠️  {yr}: 无 alpha 结果", flush=True)
            continue

        daily.to_parquet(cache_path, index=False)
        print(f"    {yr}: {len(daily)} 天写入缓存", flush=True)

        del full, daily
        gc.collect()

    # Combine all years
    print("\nStep 4: 合并所有年份...", flush=True)
    daily_df = combine_all_years()
    if daily_df.empty:
        print("❌ 无数据", flush=True)
        return

    has_val = sum(
        1 for d in DIMENSIONS if d in daily_df.columns and daily_df[d].notna().any()
    )
    print(f"  有效维度: {has_val}/{len(DIMENSIONS)}", flush=True)

    # Monthly stats + outputs
    print("\nStep 5: 月度聚合 + 统计检验...", flush=True)
    stats_results = compute_monthly_stats(daily_df)

    # Write outputs
    print("\nStep 6: 写入输出文件...", flush=True)
    stats_results["monthly_mean"].to_csv(
        f"{OUTPUT_DIR}/historical_alpha_monthly_v2.csv"
    )
    stats_results["monthly_se"].to_csv(
        f"{OUTPUT_DIR}/historical_alpha_monthly_se_v2.csv"
    )
    stats_results["monthly_count"].to_csv(
        f"{OUTPUT_DIR}/historical_alpha_monthly_count_v2.csv"
    )
    stats_results["sig"].to_csv(f"{OUTPUT_DIR}/historical_alpha_significance_v2.csv")
    stats_results["pvals"].to_csv(f"{OUTPUT_DIR}/historical_alpha_pvalues_v2.csv")
    stats_results["summary"].to_csv(
        f"{OUTPUT_DIR}/historical_alpha_summary_v2.csv", index=False
    )
    stats_results["rolling"].to_csv(f"{OUTPUT_DIR}/historical_alpha_rolling_v2.csv")
    stats_results["corr"].to_csv(f"{OUTPUT_DIR}/historical_alpha_correlation_v2.csv")
    daily_df.to_csv(f"{OUTPUT_DIR}/historical_alpha_daily_v2.csv", index=False)

    print(f"\n{'=' * 80}")
    print(
        f"  {'维度':<24s} {'月数':>4s} {'正月':>4s} {'贡献率':>7s} {'显著月':>5s} {'月均α':>8s} {'累计α':>8s}"
    )
    print(f"  {'-' * 62}")
    for _, r in stats_results["summary"].iterrows():
        print(
            f"  {r['维度']:<24s} {r['总月数']:>4d} {r['正alpha月数']:>4d} "
            f"{r['贡献率']:>6.1%} {r['显著月数']:>5d} "
            f"{r['月均alpha']:>+7.4f} {r['累计alpha']:>+7.4f}",
            flush=True,
        )

    print(f"\n✅ 完成. 输出在 {OUTPUT_DIR}/", flush=True)


if __name__ == "__main__":
    main()
