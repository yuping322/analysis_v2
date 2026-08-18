"""
历史维度 alpha 验证 v3 — 按年处理，避免全外连接内存爆炸。

vs v2:
  - 按年加载数据，逐年计算 daily alpha
  - 最后合并 daily alpha 再做月度聚合 + 显著性检验
  - 使用预合并的 consolidated_merged/*.parquet
  - 使用 v2 的 DIMENSION_KEYWORDS + get_dimension_factors()
"""

import argparse
import gc
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ── 复用 v2 的维度关键词定义 ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.historical_dim_alpha_v2 import (
    DIMENSIONS,
    compute_dim_zscore,
    get_dimension_factors,
    load_factor_catalog,
)

MERGED_DIR = "data_cache/factors/consolidated_merged"
OUTPUT_DIR = "data_cache/temp/evaluation/market_analysis"
FR_PATH = "data_cache/temp/evaluation/market_analysis/future_return_1d.parquet"


def load_one_year(year: int) -> pd.DataFrame:
    """读取一年的合并因子数据。"""
    fpath = os.path.join(MERGED_DIR, f"factors_{year}.parquet")
    if not os.path.exists(fpath):
        print(f"    ⚠️  {fpath} 不存在")
        return pd.DataFrame()

    df = pd.read_parquet(fpath)
    # 统一日期列 — 注意：parquet 中的 date 列已经是字符串
    for col in ["trade_date", "date"]:
        if col in df.columns:
            if col == "date":
                # 已经是 date 列，直接转换格式，不用删除
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
            else:
                df["date"] = pd.to_datetime(df[col], errors="coerce")
                df = df.drop(columns=[col])
            break
    return df.dropna(subset=["date"])


def merge_future_returns(df: pd.DataFrame) -> pd.DataFrame:
    """合并 future_return_1d，归一化 symbol 大小写。"""
    if not os.path.exists(FR_PATH):
        return df

    id_col = "instrument" if "instrument" in df.columns else "symbol"

    # 如果已有 future_return_1d 但覆盖率低（<50%），重新合并
    if "future_return_1d" in df.columns:
        non_null = df["future_return_1d"].notna().sum()
        if non_null > len(df) * 0.5:
            return df  # 覆盖率足够，跳过
        print(
            f"    ⚠️ future_return_1d 覆盖率仅 {non_null}/{len(df)} ({non_null / len(df):.1%}), 重新合并..."
        )
        df = df.drop(columns=["future_return_1d"])

    fr = pd.read_parquet(FR_PATH)
    fr["date"] = pd.to_datetime(fr["date"])
    fr = fr.rename(columns={"symbol": id_col})

    # 归一化 symbol 大小写（consolidated 数据有 .SZ/.sz 混合情况）
    df[id_col] = df[id_col].astype(str).str.upper().str.strip()
    fr[id_col] = fr[id_col].astype(str).str.upper().str.strip()
    return df.merge(fr, on=[id_col, "date"], how="left")


def compute_daily_alpha_for_year(df: pd.DataFrame, dim_factor_cols: dict) -> list[dict]:
    """为一年数据计算每日 alpha。"""
    dates_sorted = sorted(df["date"].unique())
    records = []

    for date in dates_sorted:
        day_df = df[df["date"] == date]
        if "future_return_1d" not in day_df.columns:
            continue
        valid = day_df.dropna(subset=["future_return_1d"])
        if len(valid) < 100:
            continue

        market_ret = valid["future_return_1d"].mean()
        row = {"date": date}

        for dim, cols in dim_factor_cols.items():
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
            row[dim] = alpha

        if len(row) > 1:
            records.append(row)

    return records


def main():
    parser = argparse.ArgumentParser(description="历史 alpha 验证 v3 — 按年处理")
    parser.add_argument("--years", nargs="+", type=int, default=[2024, 2025, 2026])
    parser.add_argument("--max-dim-factors", type=int, default=20)
    args = parser.parse_args()

    years = args.years
    output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    print(f"{'=' * 80}")
    print(f"  历史 alpha 测试 v3 — {min(years)}-{max(years)}")
    print(f"{'=' * 80}")

    factor_catalog = load_factor_catalog()
    all_records = []

    for year in years:
        print(f"\n  📅 {year}年:")
        t0 = time.time()

        # 1. 加载
        df = load_one_year(year)
        if df.empty:
            print("    跳过")
            continue
        print(
            f"    加载: {len(df):,} 行 × {len(df.columns)} 列 ({time.time() - t0:.1f}s)"
        )

        # 2. 合并收益率
        df = merge_future_returns(df)
        has_ret = (
            df["future_return_1d"].notna().sum()
            if "future_return_1d" in df.columns
            else 0
        )
        print(f"    收益率: {has_ret:,}/{len(df):,} ({has_ret / max(len(df), 1):.1%})")

        if has_ret < 1000:
            print("    收益率数据不足, 跳过")
            continue

        # 3. 筛选维度因子
        t1 = time.time()
        dim_factor_cols: dict = {}
        for dim in DIMENSIONS:
            cols = get_dimension_factors(df, dim, factor_catalog)
            dim_factor_cols[dim] = cols[: args.max_dim_factors] if cols else []
        print(f"    维度因子: {time.time() - t1:.1f}s")
        for dim in DIMENSIONS:
            n = len(dim_factor_cols.get(dim, []))
            if n > 0:
                print(f"      {dim:<24s}: {n:>3d} 个因子")

        # 4. 计算 daily alpha
        t2 = time.time()
        records = compute_daily_alpha_for_year(df, dim_factor_cols)
        print(f"    Daily alpha: {len(records)} 天 ({time.time() - t2:.1f}s)")
        all_records.extend(records)
        print(f"    该年完成 ({time.time() - t0:.1f}s)")

        # 5. 释放内存
        del df
        gc.collect()

    if not all_records:
        print("\n❌ 没有任何 alpha 记录")
        return

    # ── 合并所有年份的 daily alpha ──
    print(f"\n  📊 合并 {len(all_records)} 条 daily alpha 记录...")
    daily_df = pd.DataFrame(all_records)
    for c in DIMENSIONS:
        if c not in daily_df.columns:
            daily_df[c] = np.nan
    daily_df = daily_df.sort_values("date").reset_index(drop=True)
    print(f"  共 {len(daily_df)} 个交易日")

    # ── 月度聚合 ──
    print("\n  📊 月度聚合 + t-test...")
    daily_df["month"] = daily_df["date"].dt.to_period("M")

    monthly_mean = daily_df.groupby("month")[DIMENSIONS].mean()

    # t-test: H0: alpha <= 0
    sig_matrix = pd.DataFrame(index=monthly_mean.index, columns=DIMENSIONS, dtype=bool)
    pvalue_matrix = pd.DataFrame(
        index=monthly_mean.index, columns=DIMENSIONS, dtype=float
    )

    for dim in DIMENSIONS:
        for month in monthly_mean.index:
            daily_alpha = daily_df.loc[daily_df["month"] == month, dim].dropna()
            if len(daily_alpha) < 3:
                sig_matrix.loc[month, dim] = False
                pvalue_matrix.loc[month, dim] = np.nan
                continue
            _, p_val = stats.ttest_1samp(daily_alpha, 0, alternative="greater")
            sig_matrix.loc[month, dim] = bool(p_val < 0.05)
            pvalue_matrix.loc[month, dim] = float(p_val)

    # ── 概要统计 ──
    print("\n  📊 维度概要统计...")
    summary_rows = []
    last_dim_cols = {dim: dim_factor_cols.get(dim, []) for dim in DIMENSIONS}
    for dim in DIMENSIONS:
        if dim not in monthly_mean.columns:
            continue
        m = monthly_mean[dim].dropna()
        if len(m) == 0:
            continue

        pos_months = (m > 0).sum()
        total_months = len(m)
        sig_months = sig_matrix[dim].sum() if dim in sig_matrix.columns else 0

        summary_rows.append(
            {
                "维度": dim,
                "代理因子数": len(last_dim_cols.get(dim, [])),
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
    print(
        f"\n  {'维度':<24s} {'因子':>4s} {'月数':>4s} {'正月':>4s} {'贡献率':>7s} {'显著月':>5s} {'显著率':>7s} {'月均α':>8s} {'累计α':>8s}"
    )
    print("  " + "-" * 82)
    for _, r in summary_df.iterrows():
        print(
            f"  {r['维度']:<24s} {r['代理因子数']:>4d} {r['总月数']:>4d} "
            f"{r['正alpha月数']:>4d} {r['贡献率']:>6.1%} {r['显著月数']:>5d} "
            f"{r['显著率']:>6.1%} {r['月均alpha']:>+7.4f} {r['累计alpha']:>+7.4f}"
        )

    # ── 12月滚动alpha ──
    print("\n  📊 12月滚动 alpha...")
    rolling_alpha = (
        daily_df.set_index("date")[DIMENSIONS]
        .rolling(window=252, min_periods=120)
        .mean()
        .resample("ME")
        .mean()
    )

    # ── 相关性矩阵 ──
    corr_matrix = monthly_mean[DIMENSIONS].corr()

    # ── 输出 ──
    print("\n  📊 写入输出...")
    prefix = "historical_alpha_v3"
    summary_df.to_csv(os.path.join(output_dir, f"{prefix}_summary.csv"), index=False)
    monthly_mean.to_csv(os.path.join(output_dir, f"{prefix}_monthly.csv"))
    sig_matrix.to_csv(os.path.join(output_dir, f"{prefix}_significance.csv"))
    pvalue_matrix.to_csv(os.path.join(output_dir, f"{prefix}_pvalues.csv"))
    rolling_alpha.to_csv(os.path.join(output_dir, f"{prefix}_rolling.csv"))
    corr_matrix.to_csv(os.path.join(output_dir, f"{prefix}_correlation.csv"))
    daily_df.to_csv(os.path.join(output_dir, f"{prefix}_daily.csv"), index=False)

    print("\n  ✅ 完成!")
    for fname in [f"{prefix}_summary.csv", f"{prefix}_monthly.csv"]:
        fpath = os.path.join(output_dir, fname)
        if os.path.exists(fpath):
            print(f"    ✓ {fpath}")


if __name__ == "__main__":
    main()
