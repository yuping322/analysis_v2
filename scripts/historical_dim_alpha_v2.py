#!/usr/bin/env python3
"""
Phase 4: 历史 alpha 验证 v2 — 改进版维度 alpha 分析

相对于 v1 的改进:
  1. 读取 Parquet 而非 CSV (利用 pyarrow 快速读取多列)
  2. 每个维度 5-20 个代理因子 (原 2-3 个)，通过等权合成 z-score
  3. 添加统计显著性检验: 月度 alpha 的 t-test (H0: alpha ≤ 0)
  4. 添加滚动窗口分析: 12 个月滚动 alpha
  5. 过滤高 NaN 率因子 (>80%)

输出:
  - historical_alpha_summary_v2.csv (含显著性标记)
  - historical_alpha_monthly_v2.csv (维度×月份矩阵)
  - historical_alpha_rolling_v2.csv (滚动 alpha)
  - dimension_factor_catalog.csv (因子成员清单)

用法:
  python scripts/historical_dim_alpha_v2.py
  python scripts/historical_dim_alpha_v2.py --years 2024 2025 2026
  python scripts/historical_dim_alpha_v2.py --parquet-dir data_cache/factors --consolidated
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.core.config import FACTOR_CACHE_DIR, ML_DATA_DIR

# ── 13 维度定义（与 Phase 3 一致）──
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

# ── NaN 率阈值 ──
MAX_NAN_RATIO = 0.80

# ── 维度代理因子配置 ──
# 每个维度包含多个因子类别（category 或 关键词模式），用于自动筛选
DIMENSION_FILTERS: dict[str, list[str]] = {
    "防御底仓(Defense)": [
        "valuation", "volatility", "risk_factors", "risk", "macro",
        "barra", "quality",
    ],
    "进攻Alpha(Alpha)": [
        "momentum", "return_derived", "gs_quant", "compound",
        "custom", "expression", "barra",
    ],
    "小盘SMB(SMB)": [
        "valuation",  # size, market_cap 等
    ],
    "短线题材(Theme)": [
        "volume", "sentiment", "events", "news", "northbound", "signal",
        "technical",
    ],
    "成长性(Growth)": [
        "growth", "guosheng", "financial",
    ],
    "杠杆风险(Leverage)": [
        "financial", "barra",
    ],
    "会计质量(Accounting)": [
        "quality", "financial",
    ],
    "交易活跃(Activity)": [
        "volume", "technical",
    ],
    "技术摆动(Oscillator)": [
        "talib", "technical", "momentum", "signal",
    ],
    "流动性偿债(Liquidity)": [
        "financial", "barra",
    ],
    "运营效率(Efficiency)": [
        "financial", "quality",
    ],
    "现金流质量(CashFlow)": [
        "financial", "quality",
    ],
    "分析师预期(Analyst)": [
        "financial", "guosheng",
    ],
}

# ── 维度内因子关键词细化（在 category 筛选后再用关键词精选）──
DIMENSION_KEYWORDS: dict[str, list[str]] = {
    "防御底仓(Defense)": [
        "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "book_to_price",
        "dividend", "yield", "volatility", "atr_", "var_", "downside",
        "garman", "parkinson", "beta", "residual_volatility",
        "ep_", "bp_", "sp_", "cfp", "roe", "roa", "zscore", "score", "quality",
    ],
    "进攻Alpha(Alpha)": [
        "momentum", "roc_", "rsi", "macd", "bias", "trend", "chg",
        "returns_", "alpha", "excess_return", "information_ratio",
        "sharp", "ir_", "ic_",
    ],
    "小盘SMB(SMB)": [
        "size", "market_cap", "ln_cap", "cube_of_size",
    ],
    "短线题材(Theme)": [
        "turnover", "money_flow", "cmf", "obv", "vwap", "force_index",
        "wvad", "sentiment", "news", "north", "margin", "shibor",
        "concept", "limit_up", "dragon",
    ],
    "成长性(Growth)": [
        "growth", "momentum", "mom_", "revenue_growth", "earnings_growth", "sales_growth",
        "yoy", "profit_growth", "operating_growth", "net_profit_growth",
        "degm", "sue", "roe_growth",
    ],
    "杠杆风险(Leverage)": [
        "delta", "lever", "debt_to_asset", "debt_to_equity", "debt_to_tangible",
        "liability_ratio", "financial_leverage", "interest_coverage",
    ],
    "会计质量(Accounting)": [
        "roe", "roa", "profit_margin", "gross_profit", "net_profit",
        "operating_profit", "accrual", "quality",
    ],
    "交易活跃(Activity)": [
        "volume", "turnover", "amount", "money", "trade_count",
        "davol", "vroc", "vosc", "vema", "tvma",
    ],
    "技术摆动(Oscillator)": [
        "bb", "ma_", "ema_", "wma_", "kdj", "cci", "wr", "william",
        "adx", "dx", "aroon", "apo", "bop", "ppo", "trix", "ultosc",
        "roc_", "rsi", "macd", "stoch", "slowk", "slowd",
    ],
    "流动性偿债(Liquidity)": [
        "liquid", "current_ratio", "quick_ratio", "cash_ratio", "cash_to_current",
        "operating_cash_flow_to_current", "coverage",
    ],
    "运营效率(Efficiency)": [
        "asset_turnover", "receivable_turnover", "payable_turnover",
        "inventory_turnover", "fixed_asset_turnover", "working_capital",
    ],
    "现金流质量(CashFlow)": [
        "cash_flow", "operate_cash", "free_cash", "ocf", "ncf",
        "cash_to_asset", "cash_to_liability", "cash_coverage",
    ],
    "分析师预期(Analyst)": [
        "forecast", "analyst", "predicted", "rating", "recommend",
        "target_price", "long_term_predicted", "short_term_predicted",
    ],
}


def load_factor_catalog() -> pd.DataFrame:
    """从 Phase 3 的输出加载因子-维度映射表。"""
    catalog_path = "data_cache/temp/evaluation/market_analysis/dimension_factor_catalog.csv"
    if os.path.exists(catalog_path):
        return pd.read_csv(catalog_path)
    return pd.DataFrame()


def get_dimension_factors(
    df: pd.DataFrame,
    dim_name: str,
    factor_catalog: pd.DataFrame | None = None,
) -> list[str]:
    """获取某维度的候选代理因子列名。"""
    if factor_catalog is not None and not factor_catalog.empty:
        catalog_factors = factor_catalog[
            factor_catalog["dimension"] == dim_name
        ]["factor"].tolist()
        avail = [c for c in catalog_factors if c in df.columns]
        if len(avail) >= 1:
            return avail

    candidate_keywords = DIMENSION_KEYWORDS.get(dim_name, [])
    candidate_cats = DIMENSION_FILTERS.get(dim_name, [])

    matched = []
    for col in df.columns:
        col_lower = col.lower()
        for kw in candidate_keywords:
            if kw.lower() in col_lower:
                matched.append(col)
                break

    if len(matched) >= 1:
        return matched

    # Fallback: return all numeric columns (excluding metadata)
    meta_cols = {"instrument", "symbol", "date", "trade_date",
                  "close", "open", "high", "low", "volume", "amount",
                  "is_suspended", "is_st", "risk_flag"}
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns
               if c not in meta_cols]
    return numeric[:20]


def compute_dim_zscore(
    df_day: pd.DataFrame,
    factor_cols: list[str],
    nan_filter: bool = True,
) -> pd.Series:
    """对单日截面计算复合 z-score。"""
    avail = [c for c in factor_cols if c in df_day.columns]
    if not avail:
        return pd.Series(np.nan, index=df_day.index)

    sub = df_day[avail].copy()

    z_list = []
    for col in avail:
        s = sub[col].astype(float)
        # 过滤极值 NaN
        s = s.replace([np.inf, -np.inf], np.nan)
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

    # 等权合成
    score = sum(z_list) / len(z_list)
    return score


def load_factors_consolidated(
    data_dir: str,
    years: list[int],
) -> pd.DataFrame:
    """从 consolidated parquet 目录读取因子数据。

    目录结构: <data_dir>/<year>/factors_YYYYMMDD.parquet
    每文件包含所有因子 + instrument + trade_date 列。
    """
    all_dfs = []
    t0 = time.time()
    total_size = 0

    for year in years:
        year_dir = os.path.join(data_dir, str(year))
        if not os.path.isdir(year_dir):
            print(f"  ⚠️  {year_dir} 不存在, 跳过")
            continue

        files = sorted(
            f for f in os.listdir(year_dir)
            if f.startswith("factors_") and f.endswith(".parquet")
        )
        if not files:
            print(f"  ⚠️  {year_dir} 无 parquet 文件")
            continue
        print(f"  {year}: {len(files)} 个文件", flush=True)

        for fname in files:
            fpath = os.path.join(year_dir, fname)
            try:
                df = pd.read_parquet(fpath)
                if df.empty:
                    continue
                all_dfs.append(df)
                total_size += len(df)
            except Exception as e:
                print(f"    ⚠️  {fname}: {e}", file=sys.stderr)

    if not all_dfs:
        return pd.DataFrame()

    full = pd.concat(all_dfs, ignore_index=True)
    elapsed = time.time() - t0
    print(f"  总行数: {len(full):,} ({elapsed:.1f}s)")
    return full


def load_factors_file_group(
    data_dir: str,
    years: list[int],
) -> pd.DataFrame:
    """从 file-group parquet 目录读取并合并因子数据。

    目录结构: <data_dir>/<year>/<date>/*.parquet
    每个文件代表一个文件组 (alpha, financial, technical, ...)。
    """
    all_dfs = []
    t0 = time.time()

    for year in years:
        year_dir = os.path.join(data_dir, str(year))
        if not os.path.isdir(year_dir):
            print(f"  ⚠️  {year_dir} 不存在, 跳过")
            continue

        date_dirs = sorted(
            d for d in os.listdir(year_dir)
            if os.path.isdir(os.path.join(year_dir, d)) and d.count("-") == 2
        )
        if not date_dirs:
            print(f"  ⚠️  {year_dir} 无日期目录")
            continue
        print(f"  {year}: {len(date_dirs)} 日期", flush=True)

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
                        # merge on common keys
                        common = set(all_dfs[-1].columns) & set(df.columns)
                        key_cols = [c for c in ("instrument", "date", "trade_date", "symbol")
                                    if c in common]
                        if key_cols:
                            # Normalize key column types to avoid dtype mismatch
                            for k in key_cols:
                                if k in all_dfs[-1].columns and k in df.columns:
                                    if all_dfs[-1][k].dtype != df[k].dtype:
                                        all_dfs[-1][k] = pd.to_datetime(all_dfs[-1][k]).dt.strftime('%Y-%m-%d')
                                        df[k] = pd.to_datetime(df[k]).dt.strftime('%Y-%m-%d')
                            all_dfs[-1] = all_dfs[-1].merge(
                                df, on=key_cols, how="outer"
                            )
                        else:
                            for col in df.columns:
                                if col not in all_dfs[-1].columns:
                                    all_dfs[-1][col] = df[col]
                except Exception as e:
                    print(f"    ⚠️  {date_dir_name}/{fname}: {e}", file=sys.stderr)

    if not all_dfs:
        return pd.DataFrame()

    full = pd.concat(all_dfs, ignore_index=True)
    elapsed = time.time() - t0
    print(f"  总行数: {len(full):,} ({elapsed:.1f}s)")
    return full


def main():
    parser = argparse.ArgumentParser(
        description="历史 alpha 验证 v2 — 含统计显著性 + 滚动窗口"
    )
    parser.add_argument(
        "--years", nargs="*", type=int, default=None,
        help="分析的年份, 默认 2024-2026",
    )
    parser.add_argument(
        "--parquet-dir", default=None,
        help="Parquet 数据目录 (默认 FACTOR_CACHE_DIR)",
    )
    parser.add_argument(
        "--consolidated", action="store_true",
        help="使用 consolidated 格式 (factors_all/<year>/factors_*.parquet)",
    )
    parser.add_argument(
        "--output-dir", default="data_cache/temp/evaluation/market_analysis",
        help="输出目录",
    )
    parser.add_argument(
        "--max-dim-factors", type=int, default=20,
        help="每个维度最多使用的代理因子数 (默认 20)",
    )
    parser.add_argument(
        "--skip-nan-filter", action="store_true",
        help="跳过高 NaN 率因子过滤",
    )
    args = parser.parse_args()

    years = args.years or [2024, 2025, 2026]
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    data_dir = args.parquet_dir or str(FACTOR_CACHE_DIR)
    years_str = f"{min(years)}-{max(years)}"

    print("=" * 80)
    print(f"  历史 alpha 测试 v2 — {years_str}")
    print("=" * 80)
    print(f"  数据目录: {data_dir}")
    print(f"  输出目录: {output_dir}")

    # ── Step 1: 加载数据 ──
    print("\n  Step 1: 加载因子数据...")
    if args.consolidated:
        full = load_factors_consolidated(data_dir, years)
    else:
        full = load_factors_file_group(data_dir, years)

    if full.empty:
        print("❌ 没有数据, 退出")
        return

    # 统一日期列
    date_col = None
    for col in ["trade_date", "date"]:
        if col in full.columns:
            date_col = col
            break
    if date_col is None:
        print("❌ 无日期列, 退出")
        return

    full["date"] = pd.to_datetime(full[date_col].astype(str), errors="coerce")
    full = full.dropna(subset=["date"])
    full = full.sort_values(["date", "instrument" if "instrument" in full.columns else "symbol"])

    # ── 合并 future_return_1d（从 stock_daily 收盘价预计算）──
    fr_path = "data_cache/temp/evaluation/market_analysis/future_return_1d.parquet"
    if os.path.exists(fr_path):
        fr_df = pd.read_parquet(fr_path)
        fr_df["date"] = pd.to_datetime(fr_df["date"])
        id_col = "instrument" if "instrument" in full.columns else "symbol"
        if "symbol" in fr_df.columns:
            fr_df = fr_df.rename(columns={"symbol": id_col})
        full = full.merge(fr_df, on=[id_col, "date"], how="left")
        has_val = full["future_return_1d"].notna().sum()
        print(f"  future_return_1d 合并完成: {has_val:,}/{len(full):,} 行有值 ({has_val/max(len(full),1):.1%})")
    else:
        print(f"  ⚠️ future_return_1d.parquet 不存在，alpha 将全部跳过")


    print(f"  日期范围: {full['date'].min().date()} → {full['date'].max().date()}")
    print(f"  交易日数: {full['date'].nunique()}")
    print(f"  股票数(平均): {full.groupby('date').size().mean():.0f}")

    # ── Step 2: 加载因子目录 & 为每个维度筛选代理因子 ──
    print("\n  Step 2: 筛选维度代理因子...")
    factor_catalog = load_factor_catalog()
    dim_factor_cols: dict[str, list[str]] = {}

    for dim in DIMENSIONS:
        cols = get_dimension_factors(full, dim, factor_catalog)
        # 过滤高 NaN 率因子
        if not args.skip_nan_filter:
            valid_cols = []
            for c in cols:
                nan_ratio = full[c].isna().mean()
                if nan_ratio <= MAX_NAN_RATIO:
                    valid_cols.append(c)
            cols = valid_cols
        cols = cols[:args.max_dim_factors]
        dim_factor_cols[dim] = cols
        print(f"  {dim:<24s}: {len(cols):>3d} 代理因子")

    # ── Step 3: 按日计算每个维度的 alpha ──
    print(f"\n  Step 3: 按日计算 {len(DIMENSIONS)} 个维度 Top10% alpha...")
    daily_records = []
    t0 = time.time()

    dates_sorted = sorted(full["date"].unique())
    for i, date in enumerate(dates_sorted):
        if i % 50 == 0:
            elapsed = time.time() - t0
            print(f"    [{i}/{len(dates_sorted)}] {date.date()} ({elapsed:.0f}s)", flush=True)

        day_df = full[full["date"] == date].copy()
        if "future_return_1d" not in day_df.columns:
            continue

        valid = day_df.dropna(subset=["future_return_1d"])
        if len(valid) < 100:
            continue

        market_ret = valid["future_return_1d"].mean()
        row = {"date": date}

        for dim in DIMENSIONS:
            cols = dim_factor_cols[dim]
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
            daily_records.append(row)

    if not daily_records:
        print("❌ 没有计算出任何 alpha")
        return

    daily_df = pd.DataFrame(daily_records)
    for c in DIMENSIONS:
        if c not in daily_df.columns:
            daily_df[c] = np.nan

    daily_df = daily_df.sort_values("date").reset_index(drop=True)
    print(f"\n  共 {len(daily_df)} 个交易日")

    # ── Step 4: 月度聚合 + 统计显著性检验 ──
    print(f"\n  Step 4: 月度聚合 + t-test 显著性检验...")
    daily_df["month"] = daily_df["date"].dt.to_period("M")

    monthly_mean = daily_df.groupby("month")[DIMENSIONS].mean()
    monthly_se = daily_df.groupby("month")[DIMENSIONS].sem()
    monthly_count = daily_df.groupby("month")[DIMENSIONS].count()

    # 对每个维度 x 月份做 t-test: H0: alpha <= 0
    sig_matrix = pd.DataFrame(index=monthly_mean.index, columns=DIMENSIONS, dtype=bool)
    pvalue_matrix = pd.DataFrame(index=monthly_mean.index, columns=DIMENSIONS, dtype=float)

    for dim in DIMENSIONS:
        if dim not in monthly_mean.columns:
            continue
        for month in monthly_mean.index:
            daily_alpha = daily_df.loc[daily_df["month"] == month, dim].dropna()
            if len(daily_alpha) < 3:
                sig_matrix.loc[month, dim] = False
                pvalue_matrix.loc[month, dim] = np.nan
                continue
            t_stat, p_val = stats.ttest_1samp(daily_alpha, 0, alternative="greater")
            sig_matrix.loc[month, dim] = bool(p_val < 0.05)
            pvalue_matrix.loc[month, dim] = float(p_val)

    # ── Step 5: 概要统计 ──
    print(f"\n  Step 5: 维度概要统计...")
    summary_rows = []
    for dim in DIMENSIONS:
        if dim not in monthly_mean.columns:
            continue
        m = monthly_mean[dim].dropna()
        if len(m) == 0:
            continue

        pos_months = (m > 0).sum()
        total_months = len(m)
        contrib_rate = pos_months / total_months
        cum_alpha = m.sum()
        avg_alpha = m.mean()
        best_month = m.idxmax()
        best_alpha = m.max()

        # 显著月份数（p < 0.05）
        sig_months = sig_matrix[dim].sum() if dim in sig_matrix.columns else 0

        summary_rows.append({
            "维度": dim,
            "代理因子数": len(dim_factor_cols[dim]),
            "总月数": total_months,
            "正alpha月数": pos_months,
            "贡献率": contrib_rate,
            "显著月数": sig_months,
            "显著率": sig_months / total_months if total_months > 0 else 0,
            "月均alpha": avg_alpha,
            "累计alpha": cum_alpha,
            "最佳月份": str(best_month),
            "最佳alpha": best_alpha,
        })

    summary_df = pd.DataFrame(summary_rows)
    print(f"\n  {'维度':<24s} {'因子':>4s} {'月数':>4s} {'正月':>4s} {'贡献率':>7s} {'显著月':>5s} {'显著率':>7s} {'月均α':>8s} {'累计α':>8s}")
    print("  " + "-" * 82)
    for _, r in summary_df.iterrows():
        print(f"  {r['维度']:<24s} {r['代理因子数']:>4d} {r['总月数']:>4d} "
              f"{r['正alpha月数']:>4d} {r['贡献率']:>6.1%} {r['显著月数']:>5d} "
              f"{r['显著率']:>6.1%} {r['月均alpha']:>+7.4f} {r['累计alpha']:>+7.4f}")

    # ── Step 6: 滚动窗口 alpha (12 个月) ──
    print(f"\n  Step 6: 12 个月滚动 alpha...")
    roll_window = 12
    rolling_alpha = daily_df.set_index("date")[DIMENSIONS].rolling(
        window=roll_window * 21, min_periods=roll_window * 10
    ).mean()
    rolling_alpha = rolling_alpha.resample("ME").mean()
    rolling_count = daily_df.set_index("date")[DIMENSIONS].rolling(
        window=roll_window * 21, min_periods=roll_window * 10
    ).count()
    rolling_count = rolling_count.resample("ME").mean()

    # ── Step 7: 维度间相关性矩阵 ──
    print(f"\n  Step 7: 维度间相关性矩阵...")
    corr_matrix = monthly_mean[DIMENSIONS].corr()

    # ── Step 8: 输出 ──
    print(f"\n  Step 8: 写入输出文件...")

    summary_df.to_csv(os.path.join(output_dir, "historical_alpha_summary_v2.csv"), index=False)
    monthly_mean.to_csv(os.path.join(output_dir, "historical_alpha_monthly_v2.csv"))
    monthly_se.to_csv(os.path.join(output_dir, "historical_alpha_monthly_se_v2.csv"))
    sig_matrix.to_csv(os.path.join(output_dir, "historical_alpha_significance_v2.csv"))
    pvalue_matrix.to_csv(os.path.join(output_dir, "historical_alpha_pvalues_v2.csv"))
    rolling_alpha.to_csv(os.path.join(output_dir, "historical_alpha_rolling_v2.csv"))
    rolling_count.to_csv(os.path.join(output_dir, "historical_alpha_rolling_count_v2.csv"))
    corr_matrix.to_csv(os.path.join(output_dir, "historical_alpha_correlation_v2.csv"))
    daily_df.to_csv(os.path.join(output_dir, "historical_alpha_daily_v2.csv"), index=False)

    print(f"\n  输出文件:")
    for fname in [
        "historical_alpha_summary_v2.csv",
        "historical_alpha_monthly_v2.csv",
        "historical_alpha_significance_v2.csv",
        "historical_alpha_pvalues_v2.csv",
        "historical_alpha_rolling_v2.csv",
        "historical_alpha_correlation_v2.csv",
        "historical_alpha_daily_v2.csv",
    ]:
        fpath = os.path.join(output_dir, fname)
        if os.path.exists(fpath):
            print(f"  ✓ {fpath}")


if __name__ == "__main__":
    main()
