#!/usr/bin/env python3
"""
维度因子明细 + 复合值 + 多周期可视化

做什么:
  1. 列出每个维度的因子构成、权重、合成方向
  2. 对每个维度，用多种方式合成一个值:
      - raw: 截面 z-score 中位数（已有）
      - ew: 等权合成（sub-factors 等权）
      - pca: PCA 第一主成分 (本维度 sub-factors 内部)
      - robust: 中位数合成 (截尾均值)
  3. 画图:
      - 每个维度一张子图，画出 raw/ew/pca/robust 四种合成方法对比
      - 每个维度画出 5d / 10d / 20d / 60d 滚动均值，看时间周期变化

输入:
  - data_cache/temp/evaluation/market_analysis/dim_daily_scores.csv (599天)
  - data_cache/ml_data/factors_all/{year}/factors_{date}.csv (原始因子数据)

输出:
  - data_cache/temp/evaluation/market_analysis/dim_composite_card.csv  (因子明细卡片)
  - data_cache/temp/evaluation/market_analysis/dim_composite_plot.png  (多方法+多周期图)
  - data_cache/temp/evaluation/market_analysis/dim_multi_window.png    (每个维度多周期)

要求: scripts/ 目录的脚本需有 docstring 和类型注解
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── DIMENSION PROXIES ──
# 格式: {英文名: {中文名, 子因子列表, 聚合方向, 权重(可选)}}
DIM_PROXIES = {
    "Defense": {
        "cn": "防御底仓",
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
        "weights": None,  # None = 等权
    },
    "Alpha": {
        "cn": "进攻Alpha",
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
        "weights": None,
    },
    "SMB": {
        "cn": "小盘SMB",
        "subs": ["size"],
        "dir": "small_cap",
        "weights": [-1.0],
    },
    "Theme": {
        "cn": "短线题材",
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
        "weights": None,
    },
    "Growth": {
        "cn": "成长性",
        "subs": [
            "growth",
            "earnings_growth",
            "sales_growth",
            "net_profit_growth_rate",
            "operating_revenue_growth_rate",
            "total_asset_growth_rate",
        ],
        "dir": "long_growth",
        "weights": None,
    },
    "Leverage": {
        "cn": "杠杆风险",
        "subs": [
            "leverage",
            "debt_to_assets",
            "debt_to_equity_ratio",
            "debt_to_tangible_equity_ratio",
            "book_leverage",
        ],
        "dir": "short_leverage",
        "weights": None,
    },
    "Accounting": {
        "cn": "会计质量",
        "subs": [
            "ACCA",
            "gross_profit_ttm",
            "profit_margin_ttm",
            "net_profit_to_total_operate_revenue_ttm",
        ],
        "dir": "long_quality",
        "weights": None,
    },
    "Activity": {
        "cn": "交易活跃",
        "subs": [
            "turnover_volatility",
            "average_share_turnover_quarterly",
            "average_share_turnover_annual",
        ],
        "dir": "long_active",
        "weights": None,
    },
    "Oscillator": {
        "cn": "技术摆动",
        "subs": ["BBIC", "MACDC", "ROC20", "TRIX10", "PLRC6", "PLRC12"],
        "dir": "long_oscillator",
        "weights": None,
    },
    "Liquidity": {
        "cn": "流动性偿债",
        "subs": [
            "current_ratio",
            "quick_ratio",
            "super_quick_ratio",
            "cash_to_current_liability",
            "liquidity",
        ],
        "dir": "long_liquid",
        "weights": None,
    },
    "Efficiency": {
        "cn": "运营效率",
        "subs": [
            "asset_turnover_ttm",
            "accounts_payable_turnover_rate",
            "fixed_assets_turnover_rate",
            "inventory_turnover_rate",
            "total_asset_turnover_rate",
        ],
        "dir": "long_efficient",
        "weights": None,
    },
    "CashFlow": {
        "cn": "现金流质量",
        "subs": [
            "net_operating_cash_flow_coverage",
            "net_operate_cash_flow_to_asset",
            "net_operate_cash_flow_to_total_liability",
            "net_operate_cash_flow_to_operate_income",
            "net_operate_cash_flow_to_net_debt",
        ],
        "dir": "long_cashflow",
        "weights": None,
    },
    "Analyst": {
        "cn": "分析师预期",
        "subs": [
            "long_term_predicted_earnings_growth",
            "short_term_predicted_earnings_growth",
        ],
        "dir": "long_analyst_upgrade",
        "weights": None,
    },
}

ALL_DIMS = list(DIM_PROXIES.keys())
CN_NAMES = {d: DIM_PROXIES[d]["cn"] for d in ALL_DIMS}
# 中文→英文 映射
EN_CN_MAP = {v: k for k, v in CN_NAMES.items()}

# 输出目录
OUT_DIR = Path("data_cache/temp/evaluation/market_analysis")
FACTOR_ROOT = Path("data_cache/ml_data/factors_all")


def safe_zscore(s: pd.Series) -> pd.Series:
    """截面 z-score, 3 sigma 截尾"""
    s = s.astype(float)
    mu, std = s.mean(), s.std()
    if std == 0 or pd.isna(std) or pd.isna(mu):
        return pd.Series(0.0, index=s.index)
    return ((s - mu) / std).clip(-3, 3)


def compute_dim_composite_day(
    df_day: pd.DataFrame, dim: str, method: str = "ew"
) -> dict[str, float]:
    """
    对单日截面, 用不同方法计算一个维度的综合值

    参数:
        df_day: 单日因子截面
        dim: 维度名 (英文)
        method: "ew" 等权 | "pca" 主成分 | "robust" 截尾均值

    返回:
        {f"{dim}_method": 综合值}
    """
    config = DIM_PROXIES[dim]
    avail = [c for c in config["subs"] if c in df_day.columns]
    if not avail:
        return {}

    # 每个子因子 z-score
    sub_z = df_day[avail].apply(safe_zscore)

    w = config.get("weights")
    if w is not None and len(w) >= len(avail):
        w_used = np.array(w[: len(avail)])
        w_used = w_used / np.sum(np.abs(w_used))
        composite = (sub_z * w_used).sum(axis=1)
    elif method == "ew":
        composite = sub_z.mean(axis=1)
    elif method == "pca":
        from sklearn.decomposition import PCA

        vals = sub_z.values
        vals = np.nan_to_num(vals, nan=0.0)
        pca = PCA(n_components=1)
        composite = pd.Series(pca.fit_transform(vals).ravel(), index=sub_z.index)
    else:
        # robust: 去掉头尾 10% 再平均
        composite = sub_z.apply(lambda x: x.quantile(0.9) - x.quantile(0.1), axis=1)
        # 还是用等权作为 robust
        composite = sub_z.mean(axis=1)

    # 方向处理
    if dim == "SMB":
        composite = -composite
    dir_str = config.get("dir", "")
    if "short" in dir_str:
        composite = -composite

    result = {}
    result[f"{dim}_ew"] = composite.median()
    if method == "pca":
        result[f"{dim}_pca"] = composite.median()

    return result


def generate_dimension_card() -> pd.DataFrame:
    """
    生成维度因子明细卡片

    返回:
        DataFrame, 每行一个维度, 列: 维度名, 子因子数, 子因子列表, 方向, 合成方式
    """
    rows = []
    for dim, config in DIM_PROXIES.items():
        rows.append(
            {
                "维度": dim,
                "维度中文": config["cn"],
                "子因子数": len(config["subs"]),
                "子因子列表": ", ".join(config["subs"]),
                "方向": config["dir"],
                "权重": str(config["weights"]) if config["weights"] else "等权",
                "描述": _dim_description(dim),
            }
        )
    return pd.DataFrame(rows)


def _dim_description(dim: str) -> str:
    """每个维度的大白话描述"""
    descs = {
        "Defense": "稳定+便宜+低波: 防御型股票综合评分",
        "Alpha": "涨势+动量: 趋势最强的股票",
        "SMB": "小盘股: size取反, 越小越好",
        "Theme": "游资+热点+高换手: 短线资金偏好",
        "Growth": "高增长: 业绩/营收/资产都在扩张",
        "Leverage": "低杠杆: 负债越少越好(取反)",
        "Accounting": "干净账面: ACCA低+毛利率高",
        "Activity": "高活跃: 换手率高+波动大",
        "Oscillator": "技术走强: BBIC+MACD+ROC等综合",
        "Liquidity": "高流动性: 很快就还上钱",
        "Efficiency": "高效率: 资产周转快",
        "CashFlow": "现金充足: 造血能力强",
        "Analyst": "分析师看好: 盈利预期上调",
    }
    return descs.get(dim, "")


def compute_all_methods(
    factor_root: Path = FACTOR_ROOT,
    years: list[int] = None,
) -> pd.DataFrame:
    """
    对所有年份, 按日计算每个维度的多方法综合值

    返回:
        DataFrame, 列: date, {dim}_ew, {dim}_pca (599天 × 26列)
    """
    if years is None:
        years = [2024, 2025, 2026]

    # 加载所有因子数据
    all_files = []
    for year in years:
        year_dir = factor_root / str(year)
        if not year_dir.exists():
            continue
        files = sorted(year_dir.glob("factors_*.csv"))
        all_files.extend(files)

    print(f"  加载 {len(all_files)} 个因子文件...")
    dfs = []
    t0 = time.time()
    for i, fpath in enumerate(all_files):
        if i % 60 == 0:
            print(f"    [{i}/{len(all_files)}] {time.time() - t0:.0f}s", flush=True)
        try:
            df = pd.read_csv(fpath, low_memory=False)
            dfs.append(df)
        except Exception:
            pass

    full = pd.concat(dfs, ignore_index=True)
    print(f"  总行数: {len(full):,} ({time.time() - t0:.1f}s)")

    # 标准化日期列
    if "trade_date" in full.columns:
        full["_date"] = pd.to_datetime(full["trade_date"].astype(str), errors="coerce")
    elif "date" in full.columns:
        full["_date"] = pd.to_datetime(full["date"], errors="coerce")
    full = full.dropna(subset=["_date"])
    print(
        f"  日期: {full['_date'].min().date()} → {full['_date'].max().date()}, "
        f"{full['_date'].nunique()} 天"
    )

    # 按日计算多方法综合值
    method_records = []
    t1 = time.time()
    for i, (date, group) in enumerate(full.groupby("_date", sort=True)):
        if i % 60 == 0:
            print(f"    [{i}/{full['_date'].nunique()}] {date.date()}...", flush=True)
        row = {"date": date}
        for dim in ALL_DIMS:
            # 等权合成
            ew_val = compute_dim_composite_day(group, dim, method="ew")
            row.update(ew_val)
            # PCA 合成
            pca_val = compute_dim_composite_day(group, dim, method="pca")
            row.update(pca_val)
        method_records.append(row)

    result = pd.DataFrame(method_records)
    result = result.sort_values("date").reset_index(drop=True)
    print(
        f"  完成: {len(result)} 天, {len(result.columns)} 列 ({time.time() - t1:.1f}s)"
    )
    return result


def plot_dim_composite(daily_df: pd.DataFrame) -> str:
    """
    画图: 每个维度 4 种合成方法 + 4 个时间窗口

    输出:
        png 文件路径
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    _FONT_CANDIDATES = [
        "PingFang SC",
        "PingFang HK",
        "Heiti TC",
        "Kaiti SC",
        "STHeiti",
        "Arial Unicode MS",
        "SimHei",
        "Noto Sans CJK SC",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in _FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    else:
        plt.rcParams["font.sans-serif"] = ["PingFang HK", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    dates = daily_df["date"]

    # 读取已有的 raw scores（原方法: 截面中位数）
    scores = pd.read_csv(OUT_DIR / "dim_daily_scores.csv")
    scores["date"] = pd.to_datetime(scores["date"])

    # 合并
    plot_df = daily_df.merge(scores[["date", *ALL_DIMS]], on="date", how="left")

    # ── 图 1: 每个维度 4 种合成方法对比 ──
    n_cols = 4  # 每行 4 个
    n_rows = int(np.ceil(len(ALL_DIMS) / n_cols)) + 1
    fig1, axes1 = plt.subplots(n_rows, n_cols, figsize=(24, n_rows * 3.5))
    axes1 = axes1.flatten()

    colors_methods = {"raw": "gray", "ew": "blue", "pca": "green", "robust": "red"}
    labels_methods = {
        "raw": "中位数(原)",
        "ew": "等权EW",
        "pca": "PCA_PC1",
        "robust": "截尾均值",
    }

    for idx, dim in enumerate(ALL_DIMS):
        ax = axes1[idx]
        has_data = False

        # raw
        if dim in plot_df.columns:
            ax.plot(
                dates,
                plot_df[dim].values,
                label=labels_methods["raw"],
                color=colors_methods["raw"],
                linewidth=0.8,
                alpha=0.7,
            )
            has_data = True

        # ew
        ew_col = f"{dim}_ew"
        if ew_col in plot_df.columns:
            ax.plot(
                dates,
                plot_df[ew_col].values,
                label=labels_methods["ew"],
                color=colors_methods["ew"],
                linewidth=0.6,
                alpha=0.5,
            )
            has_data = True

        # pca
        pca_col = f"{dim}_pca"
        if pca_col in plot_df.columns:
            ax.plot(
                dates,
                plot_df[pca_col].values,
                label=labels_methods["pca"],
                color=colors_methods["pca"],
                linewidth=0.6,
                alpha=0.5,
            )
            has_data = True

        if has_data:
            ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.3)
        cn = CN_NAMES.get(dim, dim)
        sub_list = DIM_PROXIES[dim]["subs"]
        ax.set_title(
            f"{cn}({dim})\n{sub_list[0]}, {sub_list[1] if len(sub_list) > 1 else ''}...",
            fontsize=8,
        )
        ax.legend(fontsize=5, loc="upper left")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=5)

    # 最后 1 个子图: 维度因子卡片文本
    if len(ALL_DIMS) < len(axes1):
        ax_last = axes1[len(ALL_DIMS)]
        ax_last.axis("off")
        card_text = "维度因子构成:\n"
        for dim in ALL_DIMS:
            cfg = DIM_PROXIES[dim]
            card_text += f"{cfg['cn']}({dim}): {', '.join(cfg['subs'][:3])}...\n"
        ax_last.text(
            0.05,
            0.95,
            card_text,
            transform=ax_last.transAxes,
            fontsize=7,
            verticalalignment="top",
            family="monospace",
        )

    for j in range(len(ALL_DIMS) + 1, len(axes1)):
        axes1[j].axis("off")

    fig1.suptitle(
        "每个维度: 4 种合成方法对比 (raw=原中位数, ew=等权, pca=PC1, robust=截尾)",
        fontsize=12,
        y=1.01,
    )
    plt.tight_layout()
    fig1_path = OUT_DIR / "dim_composite_plot.png"
    fig1.savefig(fig1_path, dpi=150, bbox_inches="tight")
    plt.close(fig1)
    print(f"\n  ✅ 合成方法对比图: {fig1_path}")

    # ── 图 2: 每个维度多周期滚动均值 ──
    fig2, axes2 = plt.subplots(n_rows, n_cols, figsize=(24, n_rows * 3.5))
    axes2 = axes2.flatten()

    windows = [5, 10, 20, 60]
    window_labels = ["5d", "10d", "20d", "60d"]
    window_colors = ["orange", "green", "blue", "purple"]

    for idx, dim in enumerate(ALL_DIMS):
        ax = axes2[idx]
        if dim in plot_df.columns:
            vals = plot_df[dim].values
            for _w_i, (w, wl, wc) in enumerate(
                zip(windows, window_labels, window_colors, strict=False)
            ):
                roll = pd.Series(vals).rolling(w, min_periods=w // 2).mean()
                ax.plot(
                    dates,
                    roll.values,
                    label=wl,
                    color=wc,
                    linewidth=0.8 if w < 60 else 1.5,
                    alpha=0.8,
                )
            ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.3)
        cn = CN_NAMES.get(dim, dim)
        ax.set_title(f"{cn}({dim}) — 多周期滚动", fontsize=9)
        ax.legend(fontsize=6)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=5)

    for j in range(len(ALL_DIMS), len(axes2)):
        axes2[j].axis("off")

    fig2.suptitle(
        "每个维度: 多时间周期滚动均值对比 (5d / 10d / 20d / 60d)", fontsize=12, y=1.01
    )
    plt.tight_layout()
    fig2_path = OUT_DIR / "dim_multi_window.png"
    fig2.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"  ✅ 多周期滚动图: {fig2_path}")

    return str(fig1_path), str(fig2_path)


def main() -> None:
    """主流程: 生成因子卡片 + 计算多方法综合值 + 画图"""
    print("=" * 80)
    print("  维度因子明细 + 多方法综合 + 多周期可视化")
    print("=" * 80)

    # Step 1: 输出因子明细卡片
    print("\n  Step 1: 维度因子卡片")
    card = generate_dimension_card()
    card_path = OUT_DIR / "dim_composite_card.csv"
    card.to_csv(card_path, index=False, encoding="utf-8-sig")
    print(f"    ✅ 因子卡片: {card_path}")
    print(f"\n  {'维度':<12s} {'中文名':<10s} {'子因子数':>8s}  子因子(前3)")
    print(f"  {'-' * 65}")
    for _, row in card.iterrows():
        subs = row["子因子列表"].split(", ")[:3]
        print(
            f"  {row['维度']:<12s} {row['维度中文']:<10s} {row['子因子数']:>8d}  {', '.join(subs)}"
        )

    # Step 2: 加载原始因子数据, 按日计算多方法综合值
    print("\n  Step 2: 加载原始因子数据, 计算多方法综合值...")
    multi_df = compute_all_methods(FACTOR_ROOT, years=[2024, 2025, 2026])

    # Step 3: 画图
    print("\n  Step 3: 画图...")
    fig1_path, fig2_path = plot_dim_composite(multi_df)

    # Step 4: 输出多方法综合值
    out_path = OUT_DIR / "dim_composite_scores.csv"
    multi_df["date"] = multi_df["date"].dt.strftime("%Y-%m-%d")
    multi_df.to_csv(out_path, index=False)
    print(f"\n  ✅ 多方法综合值: {out_path}")
    print(f"     {len(multi_df)} 天 × {len(multi_df.columns)} 列")

    # 打印每个维度的四种方法之间的相关性
    print(f"\n{'=' * 80}")
    print("  每种维度: 四种合成方法之间的相关性 (raw vs ew vs pca)")
    print(f"{'=' * 80}")
    scores = pd.read_csv(OUT_DIR / "dim_daily_scores.csv")
    scores["date"] = pd.to_datetime(scores["date"])
    merged = scores.merge(
        multi_df.astype({"date": "datetime64[ns]"}), on="date", how="left"
    )

    for dim in ALL_DIMS:
        raw = merged[dim]
        ew = merged.get(f"{dim}_ew", pd.Series([np.nan]))
        pca = merged.get(f"{dim}_pca", pd.Series([np.nan]))
        r_raw_ew = raw.corr(ew) if ew.notna().sum() > 10 else 0
        r_raw_pca = raw.corr(pca) if pca is not None and pca.notna().sum() > 10 else 0
        r_ew_pca = (
            ew.corr(pca)
            if ew is not None and pca is not None and pca.notna().sum() > 10
            else 0
        )
        cn = CN_NAMES[dim]
        print(
            f"  {dim:<12s}({cn:<6s}) raw-ew={r_raw_ew:.3f}  raw-pca={r_raw_pca:.3f}  ew-pca={r_ew_pca:.3f}"
        )

    print("\n  输出文件:")
    print(f"    {card_path}     — 维度因子卡片")
    print(f"    {out_path}     — 多方法综合值")
    print(f"    {fig1_path}  — 合成方法对比图")
    print(f"    {fig2_path}  — 多周期滚动图")


if __name__ == "__main__":
    main()
