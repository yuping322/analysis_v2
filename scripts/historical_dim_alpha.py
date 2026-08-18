#!/usr/bin/env python3
"""
历史 alpha 测试 — 在 2024-2026 全量数据上验证每个维度的 alpha 贡献

方法:
  1. 为每个维度选定 2-3 个 proxy 因子列 (从 factors_all 273 列里挑)
  2. 每个交易日: 计算每个维度的复合 z-score, 选 Top 10% 股票, 用 future_return_1d 测 alpha
  3. 按月度聚合: 找出每个维度 alpha > 0 的月份 (即"贡献 alpha 的时间阶段")
  4. 输出: 每个维度的"alpha 贡献月份数"和"最佳贡献期"

输出:
  - 控制台报告 (按维度列出所有正 alpha 月份)
  - data_cache/temp/evaluation/market_analysis/historical_alpha_per_dim.csv
  - data_cache/temp/evaluation/market_analysis/historical_alpha_summary.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ── 13 维度的 proxy 因子映射 (从 factors_all 273 列里挑选) ──
DIMENSION_PROXIES = {
    "防御底仓(Defense)": {
        "cols": ["residual_volatility", "book_to_price_ratio", "roe_ttm"],
        "direction": "low_vol_long_value_quality",  # 低波+高价值+高质量
        "weights": [-0.4, 0.3, 0.3],
    },
    "进攻Alpha(Alpha)": {
        "cols": ["momentum", "ROC60", "ROC120"],
        "direction": "long_momentum",
        "weights": [1.0, 0.5, 0.3],
    },
    "小盘SMB(SMB)": {
        "cols": ["size"],
        "direction": "long_small_cap",  # size 通常是负向 (越小越好)
        "weights": [-1.0],
    },
    "短线题材(Theme)": {
        "cols": [
            "turnover_volatility",
            "average_share_turnover_quarterly",
            "money_flow_20",
        ],
        "direction": "long_hot_money",
        "weights": [0.3, 0.4, 0.3],
    },
    "成长性(Growth)": {
        "cols": ["growth", "earnings_growth", "sales_growth"],
        "direction": "long_growth",
        "weights": [1.0, 0.5, 0.5],
    },
    "杠杆风险(Leverage)": {
        "cols": ["leverage", "debt_to_asset_ratio", "debt_to_tangible_equity_ratio"],
        "direction": "short_leverage",  # 杠杆低的股票好
        "weights": [-1.0, -1.0, -1.0],
    },
    "会计质量(Accounting)": {
        "cols": [
            "operating_profit_to_operating_revenue",
            "gross_profit_ttm",
            "profit_margin_ttm",
        ],
        "direction": "long_quality",
        "weights": [1.0, 0.3, 0.3],
    },
    "交易活跃(Activity)": {
        "cols": ["turnover_volatility", "average_share_turnover_annual"],
        "direction": "long_active",
        "weights": [1.0, 1.0],
    },
    "技术摆动(Oscillator)": {
        "cols": ["BBIC", "MACDC", "ROC20"],
        "direction": "long_oscillator",
        "weights": [1.0, 1.0, 1.0],
    },
    "流动性偿债(Liquidity)": {
        "cols": ["current_ratio", "quick_ratio", "cash_to_current_liability"],
        "direction": "long_liquid",
        "weights": [1.0, 1.0, 1.0],
    },
    "运营效率(Efficiency)": {
        "cols": [
            "asset_turnover_ttm",
            "accounts_payable_turnover_rate",
            "fixed_assets_turnover_rate",
        ],
        "direction": "long_efficient",
        "weights": [1.0, 1.0, 1.0],
    },
    "现金流质量(CashFlow)": {
        "cols": [
            "net_operating_cash_flow_coverage",
            "net_operate_cash_flow_to_asset",
            "net_operate_cash_flow_to_total_liability",
        ],
        "direction": "long_cashflow",
        "weights": [1.0, 1.0, 1.0],
    },
    "分析师预期(Analyst)": {
        "cols": [
            "long_term_predicted_earnings_growth",
            "short_term_predicted_earnings_growth",
        ],
        "direction": "long_analyst_upgrade",
        "weights": [1.0, 1.0],
    },
}


def load_all_factors(
    factor_root: Path = Path("data_cache/ml_data/factors_all"), years: list[int] = None
) -> pd.DataFrame:
    """加载所有年的因子数据, 合并为一个 DataFrame"""
    if years is None:
        years = [2024, 2025, 2026]
    all_files = []
    for year in years:
        year_dir = factor_root / str(year)
        if not year_dir.exists():
            print(f"  ⚠️ {year_dir} 不存在, 跳过")
            continue
        files = sorted(year_dir.glob("factors_*.csv"))
        all_files.extend(files)
        print(f"  {year}: {len(files)} 个文件")

    print(f"\n  共 {len(all_files)} 个因子文件, 开始加载...")
    dfs = []
    t0 = time.time()
    for i, fpath in enumerate(all_files):
        if i % 50 == 0:
            print(
                f"    [{i}/{len(all_files)}] 加载中... {time.time() - t0:.0f}s",
                flush=True,
            )
        try:
            df = pd.read_csv(fpath, low_memory=False)
            dfs.append(df)
        except Exception as e:
            print(f"    ⚠️ {fpath.name}: {e}")
    if not dfs:
        return pd.DataFrame()
    full = pd.concat(dfs, ignore_index=True)
    print(f"  总行数: {len(full):,} ({time.time() - t0:.1f}s)")
    return full


def compute_dim_score(stock_df: pd.DataFrame, dim_name: str) -> pd.Series:
    """对单日截面, 计算指定维度的复合 z-score"""
    config = DIMENSION_PROXIES[dim_name]
    cols = config["cols"]
    weights = config["weights"]
    # 取实际存在的列
    avail_cols = [c for c in cols if c in stock_df.columns]
    if not avail_cols:
        return pd.Series(np.nan, index=stock_df.index)
    sub = stock_df[avail_cols].copy()
    # 截面 z-score
    z_list = []
    for col in avail_cols:
        s = sub[col].astype(float)
        mu, std = s.mean(), s.std()
        if std == 0 or pd.isna(std):
            z = pd.Series(0.0, index=s.index)
        else:
            z = (s - mu) / std
        z = z.clip(-3, 3)
        z_list.append(z)
    # 加权合成
    return sum(w * z for w, z in zip(weights, z_list, strict=False)) / len(z_list)


def compute_daily_alphas(stock_df: pd.DataFrame, dim_names: list[str]) -> pd.DataFrame:
    """对单日截面, 计算所有维度的 Top10% alpha"""
    if "future_return_1d" not in stock_df.columns:
        return pd.DataFrame()
    # 过滤有效股票
    valid = stock_df.dropna(subset=["future_return_1d"]).copy()
    if len(valid) < 100:
        return pd.DataFrame()
    market_ret = valid["future_return_1d"].mean()
    results = {}
    for dim in dim_names:
        score = compute_dim_score(valid, dim)
        if score.isna().all():
            continue
        valid_with_score = valid.assign(_score=score).dropna(subset=["_score"])
        if len(valid_with_score) < 100:
            continue
        # Top 10% 股票
        n_top = max(50, int(len(valid_with_score) * 0.1))
        top = valid_with_score.nlargest(n_top, "_score")
        top_ret = top["future_return_1d"].mean()
        results[dim] = top_ret - market_ret  # alpha
    return pd.DataFrame([results]) if results else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="历史维度 alpha 分析")
    parser.add_argument(
        "--data-dir",
        default="factors_all",
        choices=["factors_all", "factors"],
        help="数据目录: factors_all (全A, ~5000股/日) 或 factors (HS300, ~300股/日)",
    )
    parser.add_argument(
        "--years",
        nargs="*",
        type=int,
        default=None,
        help="分析的年份, 默认: factors_all=2024-2026, factors=2020-2026",
    )
    args = parser.parse_args()

    # 确定数据源和年份
    if args.data_dir == "factors_all":
        factor_root = Path("data_cache/ml_data/factors_all")
        default_years = [2024, 2025, 2026]
        pool_label = "全A (~5000股)"
    else:
        factor_root = Path("data_cache/ml_data/factors")
        default_years = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
        pool_label = "HS300 (~300股)"

    years = args.years if args.years is not None else default_years

    # ── Step 1: 加载数据 ──
    print("=" * 95)
    years_str = f"{min(years)}-{max(years)}"
    print(f"  历史 alpha 测试 — {years_str} {pool_label}")
    print("=" * 95)
    full = load_all_factors(factor_root, years)
    if full.empty:
        print("❌ 没有数据, 退出")
        return
    if "trade_date" in full.columns:
        # trade_date 已经是 "2024-01-02" 字符串格式
        full["date"] = pd.to_datetime(full["trade_date"].astype(str), errors="coerce")
    elif "date" in full.columns:
        full["date"] = pd.to_datetime(full["date"], errors="coerce")
    full = full.dropna(subset=["date"])
    print(f"\n  日期范围: {full['date'].min().date()} → {full['date'].max().date()}")
    print(f"  交易日数: {full['date'].nunique()}")
    print(f"  股票数(单日平均): {full.groupby('date').size().mean():.0f}")

    # ── Step 2: 按日计算 alpha ──
    dim_names = list(DIMENSION_PROXIES.keys())
    print(f"\n  Step 2: 按日计算 {len(dim_names)} 个维度的 Top10% alpha...")
    daily_records = []
    t0 = time.time()
    for i, (date, group) in enumerate(full.groupby("date")):
        if i % 30 == 0:
            print(
                f"    [{i}/{full['date'].nunique()}] {date.date()}... ({time.time() - t0:.0f}s)",
                flush=True,
            )
        alpha_row = compute_daily_alphas(group, dim_names)
        if not alpha_row.empty:
            alpha_row["date"] = date
            daily_records.append(alpha_row)
    if not daily_records:
        print("❌ 没有计算出任何 alpha")
        return
    daily_df = pd.concat(daily_records, ignore_index=True)
    daily_df = daily_df.sort_values("date").reset_index(drop=True)
    print(f"\n  共计算 {len(daily_df)} 个交易日的 alpha")

    # ── Step 3: 按月聚合 ──
    daily_df["month"] = daily_df["date"].dt.to_period("M")
    monthly_df = daily_df.groupby("month")[dim_names].mean()  # 月度平均 alpha
    monthly_count = daily_df.groupby("month")[dim_names].count()

    # ── Step 4: 输出每个维度的"贡献 alpha 的月份" ──
    print("\n" + "=" * 95)
    print("  Part 1 — 每个维度贡献 alpha 的月份数 (alpha > 0 算贡献)")
    print("=" * 95)

    summary_rows = []
    print(
        f"\n  {'维度':<24s} {'总月数':>6s} {'正alpha月':>10s} {'贡献率':>8s} {'累计alpha':>12s} {'最佳月份':>14s} {'最佳alpha':>10s}"
    )
    print("  " + "-" * 92)
    for dim in dim_names:
        if dim not in monthly_df.columns:
            continue
        m = monthly_df[dim].dropna()
        if len(m) == 0:
            continue
        positive_months = (m > 0).sum()
        contribution_rate = positive_months / len(m)
        cumulative_alpha = m.sum()
        best_month = m.idxmax()
        best_alpha = m.max()
        summary_rows.append(
            {
                "维度": dim,
                "总月数": len(m),
                "正alpha月数": positive_months,
                "贡献率": contribution_rate,
                "累计alpha": cumulative_alpha,
                "最佳月份": str(best_month),
                "最佳alpha": best_alpha,
            }
        )
        print(
            f"  {dim:<24s} {len(m):>6d} {positive_months:>10d} {contribution_rate:>7.1%} "
            f"{cumulative_alpha:>+11.4f} {best_month!s:>14s} {best_alpha:>+9.4f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    print("\n  解读:")
    print("  - 贡献率 > 50%: 该维度在多数月份都贡献 alpha, 主力维度")
    print("  - 贡献率 30-50%: 中等贡献, 适合作为补充")
    print("  - 贡献率 < 30%: 只有少数月份贡献 alpha, 是'阶段性维度'")

    # ── Step 5: 维度 vs 月份热力图 ──
    print("\n" + "=" * 95)
    print("  Part 2 — 维度 × 月份 alpha 热力图 (行: 维度, 列: 月份, 值: 月度 alpha %)")
    print("=" * 95)
    print(f"\n  显示 {len(dim_names)} 维 × {len(monthly_df)} 月的矩阵")
    print(
        f"\n  月份: {[str(m) for m in monthly_df.index[:5]]}...{[str(m) for m in monthly_df.index[-3:]]}"
    )
    print()
    # 表格化输出
    header = f"  {'维度':<22s}"
    for m in monthly_df.index:
        header += f"{str(m)[2:]:>10s}"
    header += f"{'累计':>10s}{'正月数':>8s}"
    print(header)
    print("  " + "-" * len(header))
    for dim in dim_names:
        if dim not in monthly_df.columns:
            continue
        row = f"  {dim:<22s}"
        for m in monthly_df.index:
            v = monthly_df.loc[m, dim]
            if pd.isna(v):
                row += f"{'NaN':>10s}"
            else:
                # 颜色标记: 正 alpha 红色, 负 alpha 蓝色 (实际无法上色, 用符号)
                mark = "+" if v > 0 else "-"
                row += f"{v * 100:>+9.2f}"
        row += f"{monthly_df[dim].sum() * 100:>+9.2f}{(monthly_df[dim] > 0).sum():>8d}"
        print(row)

    # ── Step 6: 输出汇总 ──
    summary_df.to_csv(
        "data_cache/temp/evaluation/market_analysis/historical_alpha_summary.csv",
        index=False,
    )
    monthly_df.to_csv(
        "data_cache/temp/evaluation/market_analysis/historical_alpha_monthly.csv",
    )
    # Also save daily alpha (for significance analysis)
    daily_df.to_csv(
        "data_cache/temp/evaluation/market_analysis/dim_daily_alpha.csv",
        index=False,
    )
    print("\n  数据已导出:")
    print("  - data_cache/temp/evaluation/market_analysis/historical_alpha_summary.csv")
    print("  - data_cache/temp/evaluation/market_analysis/historical_alpha_monthly.csv")
    print("  - data_cache/temp/evaluation/market_analysis/dim_daily_alpha.csv")


if __name__ == "__main__":
    main()
