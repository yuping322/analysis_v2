"""
可视化图表生成 (charts.py)

把以下 3 个旧脚本中的图表逻辑整合到一处:
  - scripts/dim_analysis_charts.py  → dim_alpha_heatmap / dim_alpha_cumulative / dim_alpha_windows
  - scripts/dim_composite_plot.py  → dim_composite_plot / dim_multi_window
  - scripts/dim_daily_ts.py        → dim_ts

输入数据(均来自 INPUT_DIR):
  - dim_daily_alpha.csv   每日 alpha (Top10% 超额收益, 13 维 × 599 天)
  - dim_daily_scores.csv  每日 z-score (13 维 × 599 天)

调用方式:
    from analysis_v2.evaluation.reporting.market_assessment.charts import generate_all_charts
    saved = generate_all_charts(out_dir)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── 维度中文名 / 映射 ──
CN = {
    "Defense": "防御底仓",
    "Alpha": "进攻Alpha",
    "SMB": "小盘SMB",
    "Theme": "短线题材",
    "Growth": "成长性",
    "Leverage": "杠杆风险",
    "Accounting": "会计质量",
    "Activity": "交易活跃",
    "Oscillator": "技术摆动",
    "Liquidity": "流动性偿债",
    "Efficiency": "运营效率",
    "CashFlow": "现金流质量",
    "Analyst": "分析师预期",
}
ALL_DIMS = list(CN.keys())
COL_MAP = {dim: f"{dim}_alpha" for dim in ALL_DIMS}

CN_LONG = {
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

# 子因子定义 (从 dim_composite_plot.py / dim_daily_ts.py 整合)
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
        ]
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
        ]
    },
    "SMB": {"subs": ["size"]},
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
        ]
    },
    "Growth": {
        "subs": [
            "growth",
            "earnings_growth",
            "sales_growth",
            "net_profit_growth_rate",
            "operating_revenue_growth_rate",
            "total_asset_growth_rate",
        ]
    },
    "Leverage": {
        "subs": [
            "leverage",
            "debt_to_assets",
            "debt_to_equity_ratio",
            "debt_to_tangible_equity_ratio",
            "book_leverage",
        ]
    },
    "Accounting": {
        "subs": [
            "ACCA",
            "gross_profit_ttm",
            "profit_margin_ttm",
            "net_profit_to_total_operate_revenue_ttm",
        ]
    },
    "Activity": {
        "subs": [
            "turnover_volatility",
            "average_share_turnover_quarterly",
            "average_share_turnover_annual",
        ]
    },
    "Oscillator": {"subs": ["BBIC", "MACDC", "ROC20", "TRIX10", "PLRC6", "PLRC12"]},
    "Liquidity": {
        "subs": [
            "current_ratio",
            "quick_ratio",
            "super_quick_ratio",
            "cash_to_current_liability",
            "liquidity",
        ]
    },
    "Efficiency": {
        "subs": [
            "asset_turnover_ttm",
            "accounts_payable_turnover_rate",
            "fixed_assets_turnover_rate",
            "inventory_turnover_rate",
            "total_asset_turnover_rate",
        ]
    },
    "CashFlow": {
        "subs": [
            "net_operating_cash_flow_coverage",
            "net_operate_cash_flow_to_asset",
            "net_operate_cash_flow_to_total_liability",
            "net_operate_cash_flow_to_operate_income",
            "net_operate_cash_flow_to_net_debt",
        ]
    },
    "Analyst": {
        "subs": [
            "long_term_predicted_earnings_growth",
            "short_term_predicted_earnings_growth",
        ]
    },
}

DISTINCT_COLORS = [
    "#2196F3",
    "#FF9800",
    "#4CAF50",
    "#9C27B0",
    "#00BCD4",
    "#F44336",
    "#3F51B5",
    "#FF5722",
    "#795548",
    "#607D8B",
    "#E91E63",
    "#009688",
    "#CDDC39",
]


def _setup_plt():
    """配置 matplotlib 中文字体"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    candidates = [
        "PingFang SC",
        "PingFang HK",
        "Heiti TC",
        "STHeiti",
        "Kaiti SC",
        "Arial Unicode MS",
        "SimHei",
        "Noto Sans CJK SC",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


# ── Chart 1: 维度 × 月份 alpha 热力图 ──
def chart_alpha_heatmap(alphas: pd.DataFrame, out_dir: Path) -> str:
    plt = _setup_plt()
    df = alphas.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")

    dims = [COL_MAP[d] for d in ALL_DIMS]
    monthly = df.groupby("month")[dims].mean()
    months_str = [str(m) for m in monthly.index]
    data = monthly.values.T  # dims × months
    p90 = np.percentile(np.abs(data), 90)
    vmax = max(p90, 1e-6)

    fig, ax = plt.subplots(figsize=(max(14, len(months_str) * 0.32), 8))
    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_yticks(range(len(ALL_DIMS)))
    ax.set_yticklabels([CN[d] for d in ALL_DIMS], fontsize=9)
    ax.set_xticks(range(len(months_str)))
    ax.set_xticklabels(months_str, rotation=45, ha="right", fontsize=6)

    for i in range(len(ALL_DIMS)):
        for j in range(len(months_str)):
            val = data[i, j]
            pct = val * 100
            color = "white" if abs(pct) > vmax * 100 * 0.6 else "black"
            ax.text(
                j,
                i,
                f"{pct:.2f}%",
                ha="center",
                va="center",
                fontsize=6,
                color=color,
                fontweight="bold",
            )

    ax.set_title(
        "维度 Alpha 热力图 (%)\n"
        "绿色=该月维度跑赢大盘, 红色=跑输。数值=月度平均 alpha\n"
        "横向看: 某维度持续绿色=靠谱; 纵向看: 某月全绿=市场容易赚钱",
        fontsize=11,
        pad=18,
    )
    fig.colorbar(im, ax=ax, shrink=0.6, label="月度 alpha")
    plt.tight_layout()
    path = out_dir / "dim_alpha_heatmap.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ── Chart 2: 累计 alpha 曲线 (按梯队分色) ──
def chart_alpha_cumulative(alphas: pd.DataFrame, out_dir: Path) -> str:
    plt = _setup_plt()
    df = alphas.copy()
    df["date"] = pd.to_datetime(df["date"])

    fig, axes = plt.subplots(3, 1, figsize=(16, 14), sharex=True)

    tiers = {
        "🥇 主力维度 (贡献率>=50%)": [
            "Defense",
            "SMB",
            "Leverage",
            "Efficiency",
            "CashFlow",
        ],
        "🥈 中等贡献 (30-50%)": [
            "Accounting",
            "Alpha",
            "Growth",
            "Analyst",
            "Liquidity",
        ],
        "🥉 高弹性 (<30%)": ["Theme", "Oscillator", "Activity"],
    }
    tier_desc = {
        "🥇 主力维度 (贡献率>=50%)": "曲线向上=持续赚钱, 向下=持续亏钱。斜率越陡=赚/亏越快。\n这组是稳定器: 波动小, 大多数月份正贡献",
        "🥈 中等贡献 (30-50%)": "这组是轮动者: 时赚时亏, 但拉长看亏不多。适合用来做风格择时",
        "🥉 高弹性 (<30%)": "这组是爆发型: 平时亏, 但一赚钱就猛赚。适合在特定时期(如抱团期)配置",
    }

    for ti, (tier_name, dims) in enumerate(tiers.items()):
        ax = axes[ti]
        for di, dim in enumerate(dims):
            col = COL_MAP[dim]
            cum = df[col].cumsum() * 100
            ax.plot(
                df["date"],
                cum,
                label=f"{CN[dim]}({dim})",
                color=DISTINCT_COLORS[(ti * 5 + di) % len(DISTINCT_COLORS)],
                linewidth=1.2,
                alpha=0.9,
            )
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_ylabel("累计 alpha (%)", fontsize=9)
        ax.set_title(f"{tier_name}\n{tier_desc[tier_name]}", fontsize=10, loc="left")
        ax.legend(fontsize=7, ncol=3, loc="lower left")
        ax.grid(True, alpha=0.2)

    axes[-1].set_xlabel("日期", fontsize=9)
    fig.suptitle(
        "累计 Alpha 曲线: 每个维度选 Top10% 股票能赚多少钱?\n"
        "数值 = (Top10% 平均涨幅 - 全市场平均涨幅) 的累计和。>0 = 选股有效, 曲线越陡越有效",
        fontsize=12,
        y=1.01,
    )
    plt.tight_layout()
    path = out_dir / "dim_alpha_cumulative.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ── Chart 3: 多时间窗口 alpha (5d / 20d / 60d 滚动) ──
def chart_alpha_windows(alphas: pd.DataFrame, out_dir: Path) -> str:
    plt = _setup_plt()
    df = alphas.copy()
    df["date"] = pd.to_datetime(df["date"])

    fig, axes = plt.subplots(5, 3, figsize=(18, 18))
    axes = axes.flatten()

    windows = [5, 20, 60]
    w_labels = ["5天滚动", "20天滚动", "60天滚动"]
    w_colors = ["#FF9800", "#2196F3", "#4CAF50"]
    w_widths = [0.5, 0.8, 1.5]

    for idx, dim in enumerate(ALL_DIMS):
        ax = axes[idx]
        col = COL_MAP[dim]
        for w, wl, wc, lw in zip(windows, w_labels, w_colors, w_widths, strict=False):
            roll = df[col].rolling(w, min_periods=max(3, w // 3)).mean() * 100
            ax.plot(df["date"], roll, label=wl, color=wc, linewidth=lw, alpha=0.8)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.4)
        ax.set_title(f"{CN[dim]}", fontsize=9, fontweight="bold")
        ax.legend(fontsize=5, loc="upper left")
        ax.tick_params(axis="x", labelsize=5, rotation=45)
        ax.tick_params(axis="y", labelsize=6)

    if len(ALL_DIMS) < len(axes):
        ax = axes[len(ALL_DIMS)]
        ax.axis("off")
        desc = (
            "【怎么看这张图】\n"
            "每条线 = 不同天数的滚动平均 alpha\n"
            "  橙色(5天) = 短期表现, 波动大\n"
            "  蓝色(20天) = 中期趋势, 较平滑\n"
            "  绿色(60天) = 长期趋势, 最平滑\n\n"
            "线在 0 以上 = 这个维度最近在赚钱\n"
            "线在 0 以下 = 这个维度最近在亏钱\n"
            "三条线方向一致 = 涨跌趋势明确\n"
            "三条线方向混乱 = 近期无明确方向\n\n"
            "用法: 看哪个维度的绿线在 0 以上,\n"
            "说明该维度长期有效, 可重配\n"
            "绿线在 0 以下的维度少碰\n"
            "橙线突然上穿绿线 = 短期爆发信号"
        )
        ax.text(
            0.05,
            0.95,
            desc,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
        )

    for j in range(len(ALL_DIMS) + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        "每个维度在不同时间周期的 Alpha 表现\n"
        "线 > 0 = 能赚钱, < 0 = 亏钱。橙(5天)波动大, 绿(60天)趋势稳",
        fontsize=12,
        y=1.01,
    )
    plt.tight_layout()
    path = out_dir / "dim_alpha_windows.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ── Chart 4: 合成方法对比 (raw / ew / pca / robust) ──
def chart_composite_plot(scores: pd.DataFrame, out_dir: Path) -> str:
    plt = _setup_plt()
    df = scores.copy()
    df["date"] = pd.to_datetime(df["date"])
    dates = df["date"]

    has_composite = any(c.endswith("_raw") for c in df.columns)

    n_rows = 5
    n_cols = 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 3))
    axes = axes.flatten()

    if has_composite:
        methods = ["_raw", "_ew", "_pca", "_robust"]
        method_colors = ["black", "blue", "red", "green"]
        method_labels = ["raw (原中位数)", "ew (等权)", "pca (PC1)", "robust (截尾)"]

        for idx, dim in enumerate(ALL_DIMS):
            ax = axes[idx]
            for m, c, lbl in zip(methods, method_colors, method_labels, strict=False):
                col = dim + m
                if col in df.columns:
                    ax.plot(
                        dates, df[col], label=lbl, color=c, linewidth=0.5, alpha=0.7
                    )
            ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.3)
            cn = CN_LONG.get(dim, dim)
            ax.set_title(f"{cn} — 4 种合成方法", fontsize=8)
            ax.legend(loc="upper left", fontsize=5)
    else:
        for idx, dim in enumerate(ALL_DIMS):
            ax = axes[idx]
            if dim in df.columns:
                ax.plot(dates, df[dim], color="steelblue", linewidth=0.6)
            ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.3)
            cn = CN_LONG.get(dim, dim)
            ax.set_title(f"{cn} — z-score", fontsize=8)

    if len(ALL_DIMS) < len(axes):
        ax = axes[len(ALL_DIMS)]
        ax.axis("off")
        card_lines = []
        for d in ALL_DIMS:
            cfg = DIM_PROXIES[d]
            subs = cfg["subs"][:3]
            card_lines.append(f"{d:<12s} ({CN.get(d, ''):<6s}): {', '.join(subs)}...")
        card_text = "\n".join(card_lines)
        ax.text(
            0.05,
            0.95,
            card_text,
            transform=ax.transAxes,
            fontsize=7,
            verticalalignment="top",
            family="monospace",
        )

    for j in range(len(ALL_DIMS) + 1, len(axes)):
        axes[j].axis("off")

    subtitle = (
        "4 种合成方法对比 (raw/ew/pca/robust)"
        if has_composite
        else "原始 z-score (无合成数据)"
    )
    fig.suptitle(f"每个维度: {subtitle}", fontsize=12, y=1.01)
    plt.tight_layout()
    path = out_dir / "dim_composite_plot.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ── Chart 5: 每个维度多周期滚动均值 ──
def chart_multi_window(scores: pd.DataFrame, out_dir: Path) -> str:
    plt = _setup_plt()
    import matplotlib.dates as mdates

    df = scores.copy()
    df["date"] = pd.to_datetime(df["date"])
    dates = df["date"]

    n_rows = 5
    n_cols = 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, n_rows * 3.5))
    axes = axes.flatten()

    windows = [5, 10, 20, 60]
    window_labels = ["5d", "10d", "20d", "60d"]
    window_colors = ["orange", "green", "blue", "purple"]

    for idx, dim in enumerate(ALL_DIMS):
        ax = axes[idx]
        if dim in df.columns:
            vals = df[dim].values
            for w, wl, wc in zip(windows, window_labels, window_colors, strict=False):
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
        cn = CN_LONG.get(dim, dim)
        ax.set_title(f"{cn} — 多周期滚动", fontsize=9)
        ax.legend(fontsize=6)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=5)

    for j in range(len(ALL_DIMS), len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        "每个维度: 多时间周期滚动均值对比 (5d / 10d / 20d / 60d)", fontsize=12, y=1.01
    )
    plt.tight_layout()
    path = out_dir / "dim_multi_window.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ── Chart 6: dim_ts.png — 综合 10 子图 ──
def chart_dim_ts(scores: pd.DataFrame, alphas: pd.DataFrame, out_dir: Path) -> str:
    plt = _setup_plt()
    import matplotlib.dates as mdates

    df = scores.copy()
    df["date"] = pd.to_datetime(df["date"])
    dates = df["date"]
    dim_cols = [c for c in ALL_DIMS if c in df.columns]

    fig = plt.figure(figsize=(22, 22))

    # 图 1-6: 6 个关键维度 z-score 时间序列
    key_dims = ["Defense", "Alpha", "SMB", "Theme", "Leverage", "Liquidity"]
    for i, dim in enumerate(key_dims, start=1):
        ax = fig.add_subplot(5, 2, i)
        if dim in df.columns:
            vals = df[dim].rolling(20).mean()
            ax.plot(
                dates, vals, label=f"{CN_LONG[dim]} 20d均", color=DISTINCT_COLORS[i - 1]
            )
            ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_title(f"{CN_LONG[dim]} — 20 日滚动 z-score", fontsize=10)
        ax.legend(loc="upper left", fontsize=7)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)

    # 图 7: 8 维精简 vs 13 维全部 (20日均)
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
    data_8 = df[[d for d in rec_8 if d in df.columns]]
    data_13 = df[dim_cols]
    roll_8 = data_8.mean(axis=1).rolling(20).mean()
    roll_13 = data_13.mean(axis=1).rolling(20).mean()
    ax7.plot(dates, roll_8, label="8 维精简(20日均)", color="blue", linewidth=1.2)
    ax7.plot(
        dates, roll_13, label="13 维全部(20日均)", color="red", linewidth=0.6, alpha=0.7
    )
    ax7.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax7.set_title("8 维精简 vs 13 维全部 — 20 日滚动平均", fontsize=10)
    ax7.legend(fontsize=8)
    ax7.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax7.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)

    # 图 8: 6 个关键维度 alpha (20 日滚动)
    ax8 = fig.add_subplot(5, 2, 8)
    alpha_data = alphas.copy()
    alpha_data["date"] = pd.to_datetime(alpha_data["date"])
    alpha_df = alpha_data.set_index("date")
    key_alpha_cols = [COL_MAP[d] for d in key_dims if COL_MAP[d] in alpha_df.columns]
    for i, col in enumerate(key_alpha_cols):
        dim_name = col.replace("_alpha", "")
        ax8.plot(
            alpha_df.index,
            alpha_df[col].rolling(20).mean(),
            label=CN[dim_name],
            color=DISTINCT_COLORS[i % len(DISTINCT_COLORS)],
            linewidth=1.0,
            alpha=0.85,
        )
    ax8.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax8.set_title("6 关键维度 — alpha (Top10% 超额, 20 日滚动)", fontsize=10)
    ax8.legend(loc="upper left", fontsize=6)
    ax8.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax8.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    plt.setp(ax8.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)

    # 图 9: 维度相关性热力图
    ax9 = fig.add_subplot(5, 2, 9)
    corr = df[dim_cols].corr()
    im = ax9.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax9.set_xticks(range(len(dim_cols)))
    ax9.set_yticks(range(len(dim_cols)))
    ax9.set_xticklabels(
        [CN_LONG.get(d, d) for d in dim_cols], rotation=45, ha="right", fontsize=5
    )
    ax9.set_yticklabels([CN_LONG.get(d, d) for d in dim_cols], fontsize=5)
    ax9.set_title("13 维度相关性热力图 (2024-2026)", fontsize=10)
    fig.colorbar(im, ax=ax9, shrink=0.6)

    # 图 10: 维度 × 月份 月均 z-score 热力图
    ax10 = fig.add_subplot(5, 2, 10)
    tmp = df.copy()
    tmp["month"] = tmp["date"].dt.to_period("M")
    monthly_mat = tmp.groupby("month")[dim_cols].mean()
    im2 = ax10.imshow(
        monthly_mat.values.T, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto"
    )
    ax10.set_yticks(range(len(dim_cols)))
    ax10.set_yticklabels([CN_LONG.get(d, d) for d in dim_cols], fontsize=6)
    ax10.set_xticks(range(len(monthly_mat)))
    ax10.set_xticklabels(
        [str(m)[2:] for m in monthly_mat.index], rotation=45, ha="right", fontsize=5
    )
    ax10.set_title("维度 × 月份 — 月度平均 z-score", fontsize=10)
    fig.colorbar(im2, ax=ax10, shrink=0.6)

    plt.tight_layout()
    path = out_dir / "dim_ts.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def generate_all_charts(out_dir: Path, input_dir: Path) -> list[str]:
    """生成全部 6 张图表。返回保存路径列表。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    alpha_file = input_dir / "dim_daily_alpha.csv"
    scores_file = input_dir / "dim_daily_scores.csv"

    if not alpha_file.exists():
        raise FileNotFoundError(f"缺少 alpha 数据: {alpha_file}")
    if not scores_file.exists():
        raise FileNotFoundError(f"缺少 scores 数据: {scores_file}")

    alphas = pd.read_csv(alpha_file)
    scores = pd.read_csv(scores_file)

    saved: list[str] = []
    saved.append(chart_alpha_heatmap(alphas, out_dir))
    saved.append(chart_alpha_cumulative(alphas, out_dir))
    saved.append(chart_alpha_windows(alphas, out_dir))
    saved.append(chart_composite_plot(scores, out_dir))
    saved.append(chart_multi_window(scores, out_dir))
    saved.append(chart_dim_ts(scores, alphas, out_dir))
    return saved
