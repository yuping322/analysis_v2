"""QuantGPT V2 因子综合分析 — 使用 analyzer 模块 + 生成图表 (修复版)

用法:
    cd /Users/fengzhi/Downloads/git2/QuantGPT
    PYTHONPATH=/Users/fengzhi/Downloads/git2/QuantGPT:$PYTHONPATH \
        uv run python /Users/fengzhi/Downloads/git2/analysis_v2/scripts/debug/quantgpt_analyzer_report.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

QUANTGPT_ROOT = Path("/Users/fengzhi/Downloads/git2/QuantGPT")
sys.path.insert(0, str(QUANTGPT_ROOT))

from analyzer import AnalysisPipeline, AnalyzerInput, AnalyzerConfig
from analyzer.config import CJK_FONTS, RISK_FREE
from analyzer.metrics import calc_metrics

# CJK font
for font in CJK_FONTS:
    try:
        matplotlib.font_manager.findfont(font, fallback_to_default=False)
        plt.rcParams["font.family"] = font
        break
    except Exception:
        continue

QUANTGPT_OUTPUT = QUANTGPT_ROOT / "output"
BACKTEST_DIR = (
    Path("/Users/fengzhi/Downloads/git2/analysis_v2")
    / "output/research/quantgpt_backtest_v2"
)
OUTPUT_DIR = QUANTGPT_ROOT / "analyzer/output/quantgpt_v2_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR = OUTPUT_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

POOL = "csi500"
N_TOP = 50
COMMISSION = 0.0003


def load_pool_data(pool: str) -> pd.DataFrame:
    d = QUANTGPT_OUTPUT / f"v2_factors_weekly_{pool}"
    chunks = []
    for f in sorted(d.iterdir()):
        if not f.name.endswith(".csv") or "manifest" in f.name:
            continue
        df = pd.read_csv(f)
        if "stock_id" not in df.columns and "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "stock_id"})
        df["stock_id"] = df["stock_id"].astype(str)
        df["date"] = pd.to_datetime(df["date"])
        chunks.append(df)
    full = pd.concat(chunks, ignore_index=True)
    full = full.drop_duplicates(subset=["stock_id", "date"], keep="last")
    return full.sort_values(["date", "stock_id"]).reset_index(drop=True)


def compute_factor_returns(
    df: pd.DataFrame, factor_cols: list[str], n_top: int = 50
) -> pd.DataFrame:
    close_wide = df.pivot_table(
        index="date", columns="stock_id", values="close", aggfunc="first"
    ).ffill()

    results = {}
    for fc in factor_cols:
        alpha_wide = df.pivot_table(
            index="date", columns="stock_id", values=fc, aggfunc="first"
        )
        common_idx = close_wide.index.intersection(alpha_wide.index)
        common_cols = close_wide.columns.intersection(alpha_wide.columns)
        if len(common_idx) < 10 or len(common_cols) < 10:
            continue
        cw = close_wide.loc[common_idx, common_cols]
        aw = alpha_wide.loc[common_idx, common_cols]

        rets = []
        dates_out = []
        for i in range(1, len(common_idx)):
            prev_date = common_idx[i - 1]
            curr_date = common_idx[i]
            top = (
                aw.loc[prev_date]
                .dropna()
                .sort_values(ascending=False)
                .head(n_top)
                .index
            )
            if len(top) < 5:
                rets.append(0.0)
                dates_out.append(curr_date)
                continue
            p_prev = cw.loc[prev_date, top].values.astype(float)
            p_curr = cw.loc[curr_date, top].values.astype(float)
            valid = ~(np.isnan(p_prev) | np.isnan(p_curr))
            if valid.sum() == 0:
                rets.append(0.0)
            else:
                r = np.mean(p_curr[valid] / p_prev[valid] - 1) - COMMISSION * 2
                rets.append(r)
            dates_out.append(curr_date)

        results[fc] = pd.Series(rets, index=pd.DatetimeIndex(dates_out), name=fc)

    factor_returns = pd.DataFrame(results)
    valid = factor_returns.isna().mean() < 0.5
    return factor_returns.loc[:, valid]


def load_portfolio_returns() -> dict[str, pd.Series]:
    port_map = {
        "CSI500_20因子等权": "returns_CSI500_all_pos_ic.csv",
        "CSI500_5因子精选": "returns_CSI500_5factors.csv",
        "CSI500_17因子": "returns_CSI500_17factors.csv",
    }
    ports = {}
    for label, fname in port_map.items():
        path = BACKTEST_DIR / fname
        if path.exists():
            sr = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
            sr.name = label
            ports[label] = sr
    return ports


def generate_custom_charts(report, factor_returns, port_returns, raw_df):
    """生成自定义图表，绕过 DSR chart 的 bug。"""

    # ── Chart 1: 净值曲线 ──
    fig, ax = plt.subplots(figsize=(16, 8))
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]
    for (label, sr), color in zip(port_returns.items(), colors):
        cum = (1 + sr.fillna(0)).cumprod()
        ax.plot(cum.index, cum.values, label=label, color=color, linewidth=1.5)

    # 基准: 因子等权
    ew = factor_returns.mean(axis=1)
    cum_ew = (1 + ew.fillna(0)).cumprod()
    ax.plot(cum_ew.index, cum_ew.values, label="因子等权基准", color="gray",
            linewidth=1.5, linestyle="--", alpha=0.7)

    ax.set_title("QuantGPT V2 策略净值曲线 (CSI500 Top50 周频)", fontsize=14, fontweight="bold")
    ax.set_ylabel("净值", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.2f}"))
    path = CHART_DIR / "chart01_equity_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    chart01_equity_curves: {path}")

    # ── Chart 2: 逐年收益对比 ──
    fig, ax = plt.subplots(figsize=(14, 7))
    years = sorted(set(y for sr in port_returns.values()
                       for y in sr.index.year))
    x = np.arange(len(years))
    width = 0.2

    for i, (label, sr) in enumerate(port_returns.items()):
        yr_rets = []
        for yr in years:
            sub = sr[sr.index.year == yr]
            yr_rets.append((1 + sub.fillna(0)).prod() - 1)
        bars = ax.bar(x + i * width, [r * 100 for r in yr_rets], width,
                      label=label, color=colors[i], alpha=0.85)
        for bar, val in zip(bars, yr_rets):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (1 if val >= 0 else -3),
                    f"{val*100:+.1f}%", ha="center", fontsize=7, fontweight="bold")

    # 基准
    bm = pd.read_csv(BACKTEST_DIR / "benchmark_CSI500_all_pos_ic.csv",
                     index_col=0, parse_dates=True).iloc[:, 0]
    bm_rets = []
    for yr in years:
        sub = bm[bm.index.year == yr]
        bm_rets.append((1 + sub.fillna(0)).prod() - 1)
    ax.bar(x + len(port_returns) * width, [r * 100 for r in bm_rets], width,
           label="CSI500等权基准", color="gray", alpha=0.5)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([str(y) for y in years], fontsize=11)
    ax.set_ylabel("年度收益 (%)", fontsize=12, fontweight="bold")
    ax.set_title("逐年收益对比", fontsize=14, fontweight="bold")
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    path = CHART_DIR / "chart02_yearly_returns.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    chart02_yearly_returns: {path}")

    # ── Chart 3: 因子归因 (Marginal Contribution + Shapley) ──
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    mc = report.mc_attribution
    if mc:
        sorted_mc = sorted(mc.items(), key=lambda x: x[1], reverse=True)
        names = [n[:25] for n, _ in sorted_mc]
        vals = [v for _, v in sorted_mc]
        colors_mc = ["#2ecc71" if v > 0 else "#e74c3c" for v in vals]
        axes[0].barh(range(len(names)), vals, color=colors_mc, edgecolor="white")
        axes[0].set_yticks(range(len(names)))
        axes[0].set_yticklabels(names, fontsize=9)
        axes[0].set_xlabel("Marginal Contribution to Sharpe", fontsize=11, fontweight="bold")
        axes[0].set_title("因子边际贡献 (MC)", fontsize=13, fontweight="bold")
        axes[0].axvline(x=0, color="gray", linestyle="--", linewidth=0.5)
        axes[0].invert_yaxis()
        axes[0].grid(True, alpha=0.2)

    shap = report.shapley
    if shap:
        sorted_shap = sorted(shap.items(), key=lambda x: x[1], reverse=True)
        names = [n[:25] for n, _ in sorted_shap]
        vals = [v for _, v in sorted_shap]
        colors_sh = ["#2ecc71" if v > 0 else "#e74c3c" for v in vals]
        axes[1].barh(range(len(names)), vals, color=colors_sh, edgecolor="white")
        axes[1].set_yticks(range(len(names)))
        axes[1].set_yticklabels(names, fontsize=9)
        axes[1].set_xlabel("Shapley Value", fontsize=11, fontweight="bold")
        axes[1].set_title("因子 Shapley 值", fontsize=13, fontweight="bold")
        axes[1].axvline(x=0, color="gray", linestyle="--", linewidth=0.5)
        axes[1].invert_yaxis()
        axes[1].grid(True, alpha=0.2)

    plt.suptitle("因子归因分析", fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = CHART_DIR / "chart03_factor_attribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    chart03_factor_attribution: {path}")

    # ── Chart 4: 随机策略分布 + DSR ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # DSR bar
    labels = []
    obs_s = []
    def_s = []
    for k, v in report.dsr_results.items():
        labels.append(k.replace("_", " "))
        obs_s.append(v.get("observed_sharpe", 0))
        def_s.append(v.get("deflated_sharpe", 0))

    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w / 2, obs_s, w, label="Observed SR", color="#1f77b4", alpha=0.8)
    axes[0].bar(x + w / 2, def_s, w, label="Deflated SR", color="#ff7f0e", alpha=0.8)
    axes[0].axhline(0, color="gray", ls="-", lw=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    axes[0].set_title("Deflated Sharpe Ratio", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.2)

    # Random distribution using pre-computed sharpes
    if report.random_sharpes is not None and len(report.random_sharpes) > 0:
        sharpes_rand = report.random_sharpes
        sharpes_rand = sharpes_rand[np.isfinite(sharpes_rand)]
        if len(sharpes_rand) > 0:
            axes[1].hist(sharpes_rand, bins=60, color="#2ca02c", alpha=0.6,
                         density=True, edgecolor="white", linewidth=0.3)
            p95 = np.percentile(sharpes_rand, 95)
            p99 = np.percentile(sharpes_rand, 99)
            for p, c, ls in [(p95, "red", "--"), (p99, "darkred", "-")]:
                axes[1].axvline(p, color=c, ls=ls, lw=1.5,
                                label=f"P{95 if p == p95 else 99}={p:.2f}")
            for lbl, s in report.portfolio_sharpes.items():
                if s:
                    axes[1].axvline(s, color="blue", ls="-.", lw=1.2, alpha=0.7,
                                    label=f"{lbl} SR={s:.2f}")
            axes[1].set_title(f"随机策略 Sharpe 分布 (N={len(sharpes_rand)})",
                              fontsize=12, fontweight="bold")
            axes[1].set_xlabel("Sharpe Ratio")
            axes[1].set_ylabel("密度")
            axes[1].legend(fontsize=7)
            axes[1].grid(True, alpha=0.2)

    plt.suptitle("DSR & 随机策略分布", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = CHART_DIR / "chart04_dsr_random.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    chart04_dsr_random: {path}")

    # ── Chart 5: 综合仪表盘 ──
    fig = plt.figure(figsize=(22, 14))

    # 标题
    ax_title = fig.add_axes([0.05, 0.93, 0.9, 0.05])
    ax_title.axis("off")
    ax_title.text(0.5, 0.5, "QuantGPT V2 因子分析仪表盘 (CSI500)",
                  transform=ax_title.transAxes, fontsize=18, fontweight="bold",
                  ha="center", va="center")

    # 指标卡片
    cards_data = []
    for label, m in report.portfolio_metrics.items():
        cards_data.append((label, m))

    for i, (label, m) in enumerate(cards_data):
        row, col = divmod(i, 3)
        x = 0.03 + col * 0.32
        y = 0.55 - row * 0.25
        ax_card = fig.add_axes([x, y, 0.30, 0.20])
        ax_card.axis("off")
        ax_card.set_facecolor("#f8f9fa")
        ax_card.patch.set_alpha(0.9)

        color = ["#2ecc71", "#e74c3c", "#3498db"][i % 3]
        text = (
            f"{label}\n"
            f"Sharpe: {m['sharpe']:.3f}  |  年化: {m['ann_ret_pct']:.1f}%\n"
            f"波动: {m['ann_vol_pct']:.1f}%  |  MDD: {m['mdd_pct']:.1f}%\n"
            f"Calmar: {m['calmar']:.3f}  |  胜率: {m['win_rate']*100:.1f}%"
        )
        ax_card.text(0.05, 0.5, text, transform=ax_card.transAxes,
                     fontsize=10, va="center", fontfamily="monospace")

    # 底部: 滚动1年 Sharpe
    ax_roll = fig.add_axes([0.05, 0.05, 0.9, 0.42])
    for (label, sr), color in zip(port_returns.items(), colors):
        roll_sharpe = sr.rolling(52).apply(
            lambda x: (x.mean() * 52 - RISK_FREE) / (x.std() * np.sqrt(52) + 1e-8)
        )
        ax_roll.plot(roll_sharpe.index, roll_sharpe.values, label=label,
                     color=color, linewidth=1.5)

    ax_roll.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    ax_roll.axhline(y=0.5, color="green", linestyle="--", linewidth=0.5, alpha=0.5)
    ax_roll.set_title("滚动52周 Sharpe Ratio", fontsize=13, fontweight="bold")
    ax_roll.set_ylabel("Sharpe", fontsize=11)
    ax_roll.legend(fontsize=9)
    ax_roll.grid(True, alpha=0.3)

    path = CHART_DIR / "chart05_dashboard.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    chart05_dashboard: {path}")

    # ── Chart 6: 回撤曲线 ──
    fig, ax = plt.subplots(figsize=(16, 6))
    for (label, sr), color in zip(port_returns.items(), colors):
        cum = (1 + sr.fillna(0)).cumprod()
        rolling_max = cum.expanding().max()
        dd = (cum - rolling_max) / rolling_max * 100
        ax.fill_between(dd.index, 0, dd.values, label=label, color=color, alpha=0.3)
        ax.plot(dd.index, dd.values, color=color, linewidth=0.8)

    ax.set_title("回撤曲线", fontsize=14, fontweight="bold")
    ax.set_ylabel("回撤 (%)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    path = CHART_DIR / "chart06_drawdown.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    chart06_drawdown: {path}")

    # ── Chart 7: 因子相关性热力图 ──
    fig, ax = plt.subplots(figsize=(14, 12))
    corr = factor_returns.corr()
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels([c[:20] for c in corr.columns], rotation=90, fontsize=8)
    ax.set_yticklabels([c[:20] for c in corr.columns], fontsize=8)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("因子相关性矩阵 (Spearman)", fontsize=14, fontweight="bold")
    path = CHART_DIR / "chart07_factor_correlation.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    chart07_factor_correlation: {path}")

    # ── Chart 8: 因子 IC 时序 ──
    from scipy import stats as sp_stats

    fig, axes = plt.subplots(5, 3, figsize=(20, 18))
    axes = axes.flatten()
    for idx, fc in enumerate(factor_returns.columns[:15]):
        ax = axes[idx]
        ic_list = []
        ic_dates = []
        for date, g in raw_df.groupby("date", sort=True):
            c = g[[fc, "pchg"]].dropna()
            if len(c) < 10:
                continue
            r, _ = sp_stats.spearmanr(c[fc], c["pchg"])
            if not np.isnan(r):
                ic_list.append(r)
                ic_dates.append(date)
        ic_series = pd.Series(ic_list, index=pd.DatetimeIndex(ic_dates))
        roll_ic = ic_series.rolling(12).mean()
        ax.plot(roll_ic.index, roll_ic.values, color="#2ecc71", linewidth=1)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
        ax.set_title(fc[:25], fontsize=9)
        ax.grid(True, alpha=0.2)

    for idx in range(len(factor_returns.columns[:15]), len(axes)):
        axes[idx].axis("off")

    plt.suptitle("因子滚动12周 Rank IC", fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = CHART_DIR / "chart08_factor_ic_rolling.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    chart08_factor_ic_rolling: {path}")


def main():
    print("=" * 60)
    print("QuantGPT V2 因子综合分析 (analyzer pipeline)")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1] 加载 CSI500 因子数据...")
    df = load_pool_data(POOL)
    meta = {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount"}
    factor_cols = sorted(set(df.columns) - meta)
    print(f"    因子列: {len(factor_cols)}")

    # 2. 计算因子收益
    print("\n[2] 计算因子收益 (每因子 Top50 周频)...")
    factor_returns = compute_factor_returns(df, factor_cols, n_top=N_TOP)
    print(f"    有效因子: {factor_returns.shape[1]}, 周数: {factor_returns.shape[0]}")

    # 选 IC 最高 15 因子
    from scipy import stats as sp_stats

    ic_scores = {}
    for fc in factor_returns.columns:
        ic_list = []
        for date, g in df.groupby("date", sort=True):
            c = g[[fc, "pchg"]].dropna()
            if len(c) < 10:
                continue
            r, _ = sp_stats.spearmanr(c[fc], c["pchg"])
            if not np.isnan(r):
                ic_list.append(r)
        ic_scores[fc] = np.mean(ic_list) if ic_list else 0.0

    top_factors = sorted(ic_scores, key=ic_scores.get, reverse=True)[:15]
    factor_returns = factor_returns[top_factors]
    print(f"    选取 IC 最高 15 因子")

    # 3. 加载组合收益
    print("\n[3] 加载回测组合收益...")
    port_returns = load_portfolio_returns()
    for label, sr in port_returns.items():
        print(f"    {label}: {len(sr)} 周")

    # 4. 对齐
    common_dates = factor_returns.index.intersection(
        list(port_returns.values())[0].index
    )
    factor_returns = factor_returns.loc[common_dates]
    port_returns = {
        k: v.loc[v.index.intersection(common_dates)] for k, v in port_returns.items()
    }

    # 5. Analyzer pipeline
    print("\n[4] 运行 AnalysisPipeline...")
    cfg = AnalyzerConfig(
        risk_free=0.02,
        n_trials_dsr=252,
        n_random_portfolios=2000,
        target_vol=0.10,
        l2_lambda=0.02,
        factor_max_weight=0.15,
        n_interaction_top=10,
        n_mc_samples=300,
    )

    inp = AnalyzerInput(
        factor_returns=factor_returns,
        portfolio_returns=port_returns,
        factor_labels=list(factor_returns.columns),
        config=cfg,
    )

    pipeline = AnalysisPipeline(inp)
    report = pipeline.run_all()

    # 6. 保存报告
    print("\n[5] 保存报告...")
    report.to_json(str(OUTPUT_DIR / "report.json"))

    # 7. 生成自定义图表
    print("\n[6] 生成图表...")
    generate_custom_charts(report, factor_returns, port_returns, df)

    # 8. 打印关键指标
    print("\n" + "=" * 60)
    print("关键指标汇总")
    print("=" * 60)
    for label, m in report.portfolio_metrics.items():
        print(f"\n  [{label}]")
        print(f"    Sharpe: {m['sharpe']:.3f}")
        print(f"    年化收益: {m['ann_ret_pct']:.2f}%")
        print(f"    年化波动: {m['ann_vol_pct']:.2f}%")
        print(f"    最大回撤: {m['mdd_pct']:.2f}%")
        print(f"    Calmar: {m['calmar']:.3f}")
        print(f"    胜率: {m['win_rate']*100:.1f}%")

    print(f"\n  [DSR (Deflated Sharpe Ratio)]")
    for label, dsr in report.dsr_results.items():
        print(f"    {label}: observed={dsr['observed_sharpe']:.3f}, "
              f"deflated={dsr['deflated_sharpe']:.3f}, "
              f"p(overfit)={1-dsr['dsr_prob']:.4f}")

    if report.random_stats:
        rs = report.random_stats
        print(f"\n  [随机策略分布]")
        print(f"    均值 Sharpe: {rs.get('mean', 0):.3f}")
        print(f"    95分位 Sharpe: {rs.get('p95', 0):.3f}")
        print(f"    99分位 Sharpe: {rs.get('p99', 0):.3f}")

    print(f"\n  [Markowitz L2 优化]")
    mvo = report.mvo_summary
    print(f"    Sharpe: {mvo['sharpe']:.3f}")
    print(f"    年化收益: {mvo['ann_ret_pct']:.2f}%")
    print(f"    年化波动: {mvo['ann_vol_pct']:.2f}%")
    print(f"    最大回撤: {mvo['mdd_pct']:.2f}%")

    print(f"\n  [因子归因 (Marginal Contribution)]")
    mc = report.mc_attribution
    if mc:
        sorted_mc = sorted(mc.items(), key=lambda x: x[1], reverse=True)
        for name, contrib in sorted_mc[:10]:
            bar = "█" * max(1, int(abs(contrib) * 50))
            print(f"    {name:30s} {contrib:+.4f} {bar}")

    print(f"\n  [Shapley 值]")
    shap = report.shapley
    if shap:
        sorted_shap = sorted(shap.items(), key=lambda x: x[1], reverse=True)
        for name, val in sorted_shap[:10]:
            bar = "█" * max(1, int(abs(val) * 50))
            print(f"    {name:30s} {val:+.4f} {bar}")

    print(f"\n  [因子交互效应 Top 5]")
    for inter in report.interactions[:5]:
        print(f"    {inter['f1']} × {inter['f2']}: "
              f"improvement={inter.get('improvement', 0):.4f}")

    print(f"\n  [压力测试]")
    for label, st in report.stress_tests.items():
        print(f"    {label}: Sharpe={st['sharpe']:.3f}, "
              f"收益={st['ann_ret_pct']:.2f}%, MDD={st['mdd_pct']:.2f}%")

    print(f"\n  [逐年绩效]")
    for label, yearly in report.yearly.items():
        print(f"\n  {label}:")
        for yr, m in sorted(yearly.items()):
            print(f"    {yr}: Sharpe={m['sharpe']:.3f}, "
                  f"收益={m['ann_ret_pct']:.2f}%, MDD={m['mdd_pct']:.2f}%")

    print(f"\n{'='*60}")
    print(f"报告: {OUTPUT_DIR / 'report.json'}")
    print(f"图表: {CHART_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
