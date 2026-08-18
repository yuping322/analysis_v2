#!/usr/bin/env python3
"""
维度每日时间序列生成 + 多方式整合 + 画图

三个功能:
1. 为 13 个维度每日计算维度综合得分 (截面所有股票 z-score 的 中位数 = 市场风格水平)
2. 多种整合方式: 等权、IC 滚动加权、主成分综合指数
3. 画出 13 维度在 2024-2026 的时间序列

输出:
  - data_cache/temp/evaluation/market_analysis/dim_daily_scores.csv     (13 维 × 每日)
  - data_cache/temp/evaluation/market_analysis/dim_combined_index.csv   (3 种综合指数)
  - data_cache/temp/evaluation/market_analysis/dim_ts.png               (时间序列图)
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── DIMENSION PROXIES ──
# 格式: {维度名: {"cols": [因子列], "weights": [权重(选填)], "dir": "long" or "short"}}
DIM_PROXIES = {
    "Defense": {
        "subs": [
            "book_to_price_ratio",
            "earnings_yield",
            "cash_flow_to_price_ratio",
            "roe_ttm",
            "roa_ttm",
            "profit_margin_ttm",
            "residual_volatility",
            "raw_beta",
        ],
        "dir": "long_value_quality_lowvol",
    },
    "Alpha": {
        "subs": [
            "momentum",
            "ROC60",
            "ROC120",
            "ROC20",
            "TRIX10",
            "BBIC",
            "sharpe_ratio_60",
        ],
        "dir": "long_momentum",
    },
    "SMB": {
        "subs": ["size"],
        "dir": "small_cap",  # size 取反 = 小盘
    },
    "Theme": {
        "subs": [
            "money_flow_20",
            "PSY",
            "turnover_volatility",
            "average_share_turnover_quarterly",
            "average_share_turnover_annual",
            "AR",
            "BR",
            "bear_power",
        ],
        "dir": "long_hot_money",
    },
    "Growth": {
        "subs": [
            "growth",
            "earnings_growth",
            "sales_growth",
            "net_profit_growth_rate",
            "operating_revenue_growth_rate",
            "total_asset_growth_rate",
        ],
        "dir": "long_growth",
    },
    "Leverage": {
        "subs": [
            "leverage",
            "debt_to_assets",
            "debt_to_equity_ratio",
            "debt_to_tangible_equity_ratio",
            "book_leverage",
        ],
        "dir": "short_leverage",
    },
    "Accounting": {
        "subs": [
            "ACCA",
            "gross_profit_ttm",
            "profit_margin_ttm",
            "net_profit_to_total_operate_revenue_ttm",
        ],
        "dir": "long_quality",
    },
    "Activity": {
        "subs": [
            "turnover_volatility",
            "average_share_turnover_quarterly",
            "average_share_turnover_annual",
        ],
        "dir": "long_active",
    },
    "Oscillator": {
        "subs": ["BBIC", "MACDC", "ROC20", "TRIX10", "PLRC6", "PLRC12"],
        "dir": "long_oscillator",
    },
    "Liquidity": {
        "subs": [
            "current_ratio",
            "quick_ratio",
            "super_quick_ratio",
            "cash_to_current_liability",
            "liquidity",
        ],
        "dir": "long_liquid",
    },
    "Efficiency": {
        "subs": [
            "asset_turnover_ttm",
            "accounts_payable_turnover_rate",
            "fixed_assets_turnover_rate",
            "inventory_turnover_rate",
            "total_asset_turnover_rate",
        ],
        "dir": "long_efficient",
    },
    "CashFlow": {
        "subs": [
            "net_operating_cash_flow_coverage",
            "net_operate_cash_flow_to_asset",
            "net_operate_cash_flow_to_total_liability",
            "net_operate_cash_flow_to_operate_income",
            "net_operate_cash_flow_to_net_debt",
        ],
        "dir": "long_cashflow",
    },
    "Analyst": {
        "subs": [
            "long_term_predicted_earnings_growth",
            "short_term_predicted_earnings_growth",
        ],
        "dir": "long_analyst_upgrade",
    },
}
# 中文名映射
CN_NAMES = {
    "Defense": "防御底仓(Defense)",
    "Alpha": "进攻Alpha(Alpha)",
    "SMB": "小盘SMB(SMB)",
    "Theme": "短线题材(Theme)",
    "Growth": "成长性(Growth)",
    "Leverage": "杠杆风险(Leverage)",
    "Accounting": "会计质量(Accounting)",
    "Activity": "交易活跃(Activity)",
    "Oscillator": "技术摆动(Oscillator)",
    "Liquidity": "流动性偿债(Liquidity)",
    "Efficiency": "运营效率(Efficiency)",
    "CashFlow": "现金流质量(CashFlow)",
    "Analyst": "分析师预期(Analyst)",
}

EN_CN = {v: k for k, v in CN_NAMES.items()}

ALL_DIMS = list(DIM_PROXIES.keys())


def safe_zscore(s: pd.Series) -> pd.Series:
    """截面 z-score, 3 sigma 截尾"""
    s = s.astype(float)
    mu, std = s.mean(), s.std()
    if std == 0 or pd.isna(std) or pd.isna(mu):
        return pd.Series(0.0, index=s.index)
    return ((s - mu) / std).clip(-3, 3)


def compute_dim_score_day(df_day: pd.DataFrame, dim: str) -> float:
    """对单日截面, 计算一个维度的综合 z-score (所有股票的中位数)"""
    config = DIM_PROXIES[dim]
    avail = [c for c in config["subs"] if c in df_day.columns]
    if not avail:
        return np.nan
    sub = df_day[avail].apply(safe_zscore)
    # 合成 composite
    composite = sub.mean(axis=1)
    # 方向: 如果 dir 含 "small_cap", size 取反
    if dim == "SMB":
        composite = -composite
    if "short" in config["dir"]:
        composite = -composite
    # 返回全体股票的中位数 (市场风格的"方向")
    return float(composite.median())


def compute_all_dim_scores_day(df_day: pd.DataFrame) -> dict:
    """对单日截面计算所有维度的得分"""
    result = {}
    for dim in ALL_DIMS:
        result[dim] = compute_dim_score_day(df_day, dim)
    return result


def compute_top10_alpha_day(df_day: pd.DataFrame, dim: str) -> float:
    """对单日截面, 计算维度的 Top10% 超额收益 (验证 alpha 的参考指标)"""
    config = DIM_PROXIES[dim]
    avail = [c for c in config["subs"] if c in df_day.columns]
    if not avail or "future_return_1d" not in df_day.columns:
        return np.nan
    sub = df_day[avail].apply(safe_zscore)
    composite = sub.mean(axis=1)
    if dim == "SMB":
        composite = -composite
    if "short" in config["dir"]:
        composite = -composite

    temp = df_day.copy()
    temp["_score"] = composite
    valid = temp.dropna(subset=["_score", "future_return_1d"])
    if len(valid) < 50:
        return np.nan
    n_top = max(10, int(len(valid) * 0.1))
    top = valid.nlargest(n_top, "_score")
    market_ret = valid["future_return_1d"].mean()
    return float(top["future_return_1d"].mean() - market_ret)


def load_all_data(factor_root: str = "data_cache/ml_data/factors_all") -> pd.DataFrame:
    """加载 2024-2026 所有因子数据, 返回 date × stock 的截面"""
    all_items = []
    for year in [2024, 2025, 2026]:
        year_dir = Path(factor_root) / str(year)
        if not year_dir.exists():
            continue
        files = sorted(year_dir.glob("factors_*.csv"))
        for fpath in files:
            date_str = fpath.stem.replace("factors_", "")
            df = pd.read_csv(fpath, low_memory=False)
            if "is_suspended" in df.columns:
                df = df[df["is_suspended"] != 1]
            if "is_st" in df.columns:
                df = df[df["is_st"] != 1]
            if "risk_flag" in df.columns:
                df = df[df["risk_flag"] != 1]
            df["_date"] = pd.to_datetime(date_str)
            all_items.append(df)
    if not all_items:
        return pd.DataFrame()
    return pd.concat(all_items, ignore_index=True)


def compute_ic_weighted_index(
    daily_scores: pd.DataFrame, dims: list[str], window: int = 60
) -> pd.DataFrame:
    """IC 滚动加权整合: 用过去 window 天的 IC 作为今天各维度的权重"""
    ic_series = {}
    for dim in dims:
        # 用 alpha 作为 IC 的代理 (过去 60 天滚动均值)
        ic_series[dim] = (
            daily_scores[f"{dim}_alpha"].rolling(window, min_periods=20).mean()
        )
    ic_df = pd.DataFrame(ic_series).fillna(0)
    # 归一化权重和为 1
    weights = ic_df.div(ic_df.abs().sum(axis=1), axis=0)
    signals = daily_scores[dims]
    combined = (weights.values * signals.values).sum(axis=1)
    return pd.DataFrame(
        {
            "date": daily_scores["date"],
            "ic_weighted": combined,
        }
    )


def main():
    print("=" * 95)
    print("  维度每日时间序列生成 — 2024-2026 全量数据")
    print("=" * 95)
    out_dir = Path("data_cache/temp/evaluation/market_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. 加载数据 ──
    t0 = time.time()
    full = load_all_data()
    print(f"\n  加载数据: {time.time() - t0:.1f}s")
    print(f"  总记录: {len(full):,}")
    print(f"  日期范围: {full['_date'].min().date()} → {full['_date'].max().date()}")
    print(f"  交易日数: {full['_date'].nunique()}")

    # ── 2. 按日计算维度得分 ──
    print(f"\n  按日计算 {len(ALL_DIMS)} 个维度得分...")
    daily_records = []
    t1 = time.time()
    for i, (date, group) in enumerate(full.groupby("_date", sort=False)):
        if i % 60 == 0:
            print(f"    [{i}/{full['_date'].nunique()}] {date.date()}...", flush=True)
        scores = compute_all_dim_scores_day(group)
        scores["date"] = date
        # 也算 alpha (Top10% 超额收益)
        for dim in ALL_DIMS:
            scores[f"{dim}_alpha"] = compute_top10_alpha_day(group, dim)
        daily_records.append(scores)

    daily_df = pd.DataFrame(daily_records)
    daily_df = daily_df.sort_values("date").reset_index(drop=True)
    print(f"  共计算 {len(daily_df)} 天 ({time.time() - t1:.1f}s)")

    # ── 3. 输出原始数据 ──
    out_df = daily_df[["date", *ALL_DIMS]].copy()
    out_df.to_csv(out_dir / "dim_daily_scores.csv", index=False)
    # 也把 alpha 信息输出
    alpha_cols = ["date"] + [f"{dim}_alpha" for dim in ALL_DIMS]
    daily_df[alpha_cols].to_csv(out_dir / "dim_daily_alpha.csv", index=False)
    print(f"\n  输出: dim_daily_scores.csv ({len(out_df)} 天 × {len(ALL_DIMS)} 维)")

    # ── 4. 多种整合方式 ──
    print("\n  整合方式:")
    # 4a. 等权
    dim_cols = [d for d in ALL_DIMS if d in daily_df.columns]
    daily_df["ew_equal"] = daily_df[dim_cols].mean(axis=1)
    print("    ✅ 等权综合指数 (ew_equal)")

    # 4b. IC 滚动加权 (60 天)
    ic_idx = compute_ic_weighted_index(daily_df, dim_cols)
    daily_df = daily_df.merge(ic_idx, on="date", how="left")
    print("    ✅ IC 滚动加权综合指数 (ic_weighted, 60d rolling IC)")

    # 4c. 主成分 PC1
    from sklearn.decomposition import PCA

    X = daily_df[dim_cols].fillna(0).values
    X_s = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    pca = PCA(n_components=3)
    pcs = pca.fit_transform(X_s)
    daily_df["pca_pc1"] = pcs[:, 0]
    daily_df["pca_pc2"] = pcs[:, 1]
    daily_df["pca_pc3"] = pcs[:, 2]
    print(
        f"    ✅ PCA 主成分: PC1({pca.explained_variance_ratio_[0]:.1%}), "
        f"PC2({pca.explained_variance_ratio_[1]:.1%}), "
        f"PC3({pca.explained_variance_ratio_[2]:.1%})"
    )

    # 4d. Macros 整合 (4 大类)
    macro_map = {
        "防御型": ["Defense", "Liquidity", "CashFlow", "Efficiency"],
        "进攻型": ["Alpha", "Theme", "Activity", "Oscillator"],
        "价值型": ["SMB", "Accounting", "Analyst"],
        "成长型": ["Growth", "Leverage"],
    }
    for macro_name, sub_dims in macro_map.items():
        avail = [d for d in sub_dims if d in daily_df.columns]
        daily_df[f"macro_{macro_name}"] = daily_df[avail].mean(axis=1)
        print(f"    ✅ Macro {macro_name} 综合指数 ({len(avail)} 维)")

    # 输出综合指数
    combined_cols = [
        "date",
        "ew_equal",
        "ic_weighted",
        "pca_pc1",
        "pca_pc2",
        "pca_pc3",
    ] + [f"macro_{m}" for m in macro_map]
    daily_df[combined_cols].to_csv(out_dir / "dim_combined_index.csv", index=False)
    print(f"\n  输出: dim_combined_index.csv ({len(combined_cols)} 列)")

    # ── 5. 画图 ──
    print("\n  画图...", flush=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["PingFang HK", "Heiti TC", "Kaiti SC"]
    plt.rcParams["axes.unicode_minus"] = False

    dates = daily_df["date"]

    DISTINCT_COLORS = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
        "#f27970",
        "#54a24b",
        "#e45756",
        "#76b7b2",
        "#4c72b0",
        "#edc948",
        "#b07aa1",
        "#59a14f",
        "#af7aa1",
        "#9c755f",
    ]

    def plot_dim_ts(ax, data, labels, title, color_palette=None):
        if color_palette is None:
            color_palette = DISTINCT_COLORS
        for i, (label, col) in enumerate(zip(labels, data.columns, strict=False)):
            ax.plot(
                dates,
                data[col],
                label=label,
                color=color_palette[i],
                linewidth=0.8,
                alpha=0.9,
            )
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper left", ncol=2, fontsize=6)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)

    fig = plt.figure(figsize=(20, 28))

    # 图 1: 13 维度原始 z-score 时间序列
    print("     图 1: 13 维度 z-score 时间序列...", flush=True)
    ax1 = fig.add_subplot(5, 2, 1)
    dim_data = daily_df[dim_cols]
    plot_dim_ts(
        ax1,
        dim_data,
        [CN_NAMES.get(d, d) for d in dim_cols],
        "13 维度 z-score 时间序列 (2024-2026)",
    )

    # 图 2: 等权 vs IC 加权 vs PCA 综合指数
    print("     图 2: 3 种综合指数...", flush=True)
    ax2 = fig.add_subplot(5, 2, 2)
    idx_data = daily_df[["ew_equal", "ic_weighted", "pca_pc1", "pca_pc2"]]
    plot_dim_ts(
        ax2, idx_data, ["等权", "IC滚动加权", "PCA PC1", "PCA PC2"], "4 种整合方式对比"
    )

    # 图 3-6: 4 大类 Macro 指数 (每类画在一个子图, 附带内部维度)
    print("     图 3-6: Macro 综合指数 + 内部维度...", flush=True)
    macro_sub_axes = [(1, 1), (1, 2), (2, 1), (2, 2)]
    colors_map = {
        "防御型": plt.cm.Blues,
        "进攻型": plt.cm.Reds,
        "价值型": plt.cm.Greens,
        "成长型": plt.cm.Oranges,
    }
    for (r, c), (macro_name, sub_dims) in zip(macro_sub_axes, macro_map.items(), strict=False):
        ax = fig.add_subplot(5, 2, r * 2 + c)
        # 画内部单个维度
        avail = [d for d in sub_dims if d in daily_df.columns]
        sub_data = daily_df[avail]
        cmap = colors_map.get(macro_name, plt.cm.Set2)
        colors = [cmap(0.2 + 0.6 * i / max(len(avail), 1)) for i in range(len(avail))]
        for i, (label, col) in enumerate(
            zip([CN_NAMES.get(d, d) for d in avail], sub_data.columns, strict=False)
        ):
            ax.plot(
                dates,
                sub_data[col],
                label=label,
                color=colors[i],
                linewidth=0.4,
                alpha=0.5,
            )
        # 画综合指数 (加粗)
        macro_col = f"macro_{macro_name}"
        if macro_col in daily_df.columns:
            ax.plot(
                dates,
                daily_df[macro_col],
                label=f"{macro_name}综合",
                color=cmap(0.6),
                linewidth=1.5,
                alpha=1.0,
            )
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_title(f"{macro_name} — 内部维度 + 综合指数", fontsize=9)
        ax.legend(loc="upper left", fontsize=5)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)

    # 图 7: 8 维度精简框架 vs 13 维全部
    print("     图 7: 8 维精简 vs 13 维全部...", flush=True)
    ax7 = fig.add_subplot(5, 2, 7)
    rec_8 = [
        "Defense",
        "Alpha",
        "SMB",
        "Theme",
        "Leverage",
        "Efficiency",
        "CashFlow",
        "Liquidity",
    ]
    data_8 = daily_df[[d for d in rec_8 if d in daily_df.columns]]
    data_13 = daily_df[dim_cols]
    roll_8 = data_8.mean(axis=1).rolling(20).mean()
    roll_13 = data_13.mean(axis=1).rolling(20).mean()
    ax7.plot(dates, roll_8, label="8 维精简（20日均）", color="blue", linewidth=1.2)
    ax7.plot(
        dates,
        roll_13,
        label="13 维全部（20日均）",
        color="red",
        linewidth=0.6,
        alpha=0.7,
    )
    ax7.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax7.set_title("8 维精简 vs 13 维全部 — 20 日滚动平均", fontsize=10)
    ax7.legend(fontsize=8)
    ax7.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax7.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)

    # 图 8: alpha 能力时间序列
    print("     图 8: alpha (Top10% 超额收益) 20 日滚动...", flush=True)
    ax8 = fig.add_subplot(5, 2, 8)
    alpha_data = daily_df[[f"{d}_alpha" for d in dim_cols]]
    # 只画 6 个关键维度
    key_dims = ["Defense", "Alpha", "SMB", "Theme", "Leverage", "Liquidity"]
    key_alpha_cols = [
        f"{d}_alpha" for d in key_dims if f"{d}_alpha" in alpha_data.columns
    ]
    alpha_colors = DISTINCT_COLORS[: len(key_alpha_cols)]
    for i, col in enumerate(key_alpha_cols):
        dim_name = col.replace("_alpha", "")
        cn = CN_NAMES.get(dim_name, dim_name)
        ax8.plot(
            dates,
            daily_df[col].rolling(20).mean(),
            label=cn,
            color=alpha_colors[i],
            linewidth=1.0,
            alpha=0.85,
        )
    ax8.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax8.set_title("6 个关键维度 — alpha (Top10% 超额, 20 日滚动)", fontsize=10)
    ax8.legend(loc="upper left", fontsize=6)
    ax8.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax8.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    plt.setp(ax8.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)

    # 图 9: 维度相关性热力图
    print("     图 9: 维度相关性热力图...", flush=True)
    ax9 = fig.add_subplot(5, 2, 9)
    corr = daily_df[dim_cols].corr()
    im = ax9.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax9.set_xticks(range(len(dim_cols)))
    ax9.set_yticks(range(len(dim_cols)))
    ax9.set_xticklabels(
        [CN_NAMES.get(d, d) for d in dim_cols], rotation=45, ha="right", fontsize=5
    )
    ax9.set_yticklabels([CN_NAMES.get(d, d) for d in dim_cols], fontsize=5)
    ax9.set_title("13 维度相关性热力图 (2024-2026)", fontsize=10)
    fig.colorbar(im, ax=ax9, shrink=0.6)

    # 图 10: 各维度月度热力图 (维度×月份 mean(z-score))
    print("     图 10: 维度×月份热力图...", flush=True)
    ax10 = fig.add_subplot(5, 2, 10)
    daily_df["month"] = daily_df["date"].dt.to_period("M")
    monthly_mat = daily_df.groupby("month")[dim_cols].mean()
    im2 = ax10.imshow(
        monthly_mat.values.T, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto"
    )
    ax10.set_yticks(range(len(dim_cols)))
    ax10.set_yticklabels([CN_NAMES.get(d, d) for d in dim_cols], fontsize=6)
    ax10.set_xticks(range(len(monthly_mat)))
    ax10.set_xticklabels(
        [str(m)[2:] for m in monthly_mat.index], rotation=45, ha="right", fontsize=5
    )
    ax10.set_title("维度 × 月份 — 月度平均 z-score", fontsize=10)
    fig.colorbar(im2, ax=ax10, shrink=0.6)

    plt.tight_layout()
    fig_path = out_dir / "dim_ts.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  ✅ 图已保存: {fig_path}")

    # ── 6. 数据统计摘要 ──
    print(f"\n{'=' * 95}")
    print("  数据统计摘要")
    print(f"{'=' * 95}")
    print(
        f"\n  {'维度':<24s} {'均值z':>8s} {'中位数z':>10s} {'波动':>8s} {'min':>8s} {'max':>8s} {'alpha均值%':>12s}"
    )
    for dim in ALL_DIMS:
        z = daily_df[dim]
        a = daily_df[f"{dim}_alpha"]
        print(
            f"  {CN_NAMES.get(dim, dim):<24s} {z.mean():>+8.3f} {z.median():>+10.3f} "
            f"{z.std():>8.4f} {z.min():>+8.3f} {z.max():>+8.3f} {a.mean() * 100:>+11.4f}"
        )
    print(f"\n  数据已保存到: {out_dir}/")
    print("  - dim_daily_scores.csv  — 每日维度 z-score")
    print("  - dim_combined_index.csv — 5 种整合方式")
    print("  - dim_daily_alpha.csv   — 每日 alpha (Top10% 超额)")
    print("  - dim_ts.png            — 10 张子图的时间序列面板")


if __name__ == "__main__":
    main()
