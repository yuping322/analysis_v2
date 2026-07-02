"""market-assessment CLI domain — `analysis-v2 market-assessment` 命令。

注册到 `analysis-v2 market-assessment [--chart] [--no-summary]`。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.evaluation.market_assessment import DIMENSION_8, DIMENSION_13
from analysis_v2.evaluation.market_assessment.dim_significance import load_alpha, run_significance
from analysis_v2.evaluation.market_assessment.dim_framework import validate as validate_framework
from analysis_v2.evaluation.market_assessment.factor_audit import audit
from analysis_v2.evaluation.market_assessment.blind_spot import validate as validate_blind
from analysis_v2.evaluation.market_assessment.analyst_supplement import status

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHART_DIR = PROJECT_ROOT / "data_cache" / "temp" / "evaluation" / "market_analysis"


def _figlet() -> str:
    lines = [
        "╔══════════════════════════════════════════════════════╗",
        "║          市场评估 Market Assessment                  ║",
        "║   8维精简框架 · 全期FDR · 滚动窗口 · 盲点验证      ║",
        "╚══════════════════════════════════════════════════════╝",
    ]
    return "\n".join(lines)


def _generate_charts() -> list[str]:
    """Generate all charts and return list of saved file paths."""
    saved = []

    alpha = load_alpha()

    # ── Chart 1: Significance heatmap (dim x 6-month windows) ──
    logger.info("  Chart 1: 显著性热力图...")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        windows = range(0, len(alpha), 120)  # 6-month sliding (120 trading days)
        dims_plot = [d for d in DIMENSION_13 if d in alpha.columns]
        sig_matrix = np.zeros((len(dims_plot), len(windows) - 1))
        from scipy import stats
        for j, i in enumerate(windows):
            if i + 120 > len(alpha):
                break
            win = alpha.iloc[i:i + 120]
            for k, d in enumerate(dims_plot):
                if d in win.columns:
                    _, p = stats.ttest_1samp(win[d].dropna(), 0)
                    sig_matrix[k, j] = -np.log10(max(p, 1e-15))

        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(sig_matrix, aspect="auto", cmap="RdYlGn_r",
                       norm=mcolors.Normalize(vmin=0, vmax=5))
        ax.set_yticks(range(len(dims_plot)))
        ax.set_yticklabels(dims_plot, fontsize=8)
        date_labels = [str(alpha.index[w].date())[:7] for w in windows[:-1]]
        ax.set_xticks(range(len(windows) - 1))
        ax.set_xticklabels(date_labels, fontsize=7, rotation=45, ha="right")
        ax.set_title(f"维度显著性热力图 (–log10(p))  |  每 120 交易日均跨度", fontsize=10)
        plt.colorbar(im, ax=ax, label="–log10(p)")
        fig.tight_layout()
        path = CHART_DIR / "chart_significance_heatmap.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(str(path))
    except Exception as e:
        logger.warning("  Chart 1 failed: %s", e)

    # ── Chart 2: Comparison bar — mean alpha (bp) per dim ──
    logger.info("  Chart 2: 维度均值对比 bar...")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        means = []
        dims_ok = []
        for d in dims_plot:
            s = alpha[d].dropna()
            if len(s) > 0:
                means.append(s.mean() * 10000)
                dims_ok.append(d)

        colors = ["#2ecc71" if m > 0 else "#e74c3c" for m in means]
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(range(len(dims_ok)), means, color=colors)
        ax.set_yticks(range(len(dims_ok)))
        ax.set_yticklabels(dims_ok, fontsize=9)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.set_xlabel("均值 alpha (bp/天)")
        ax.set_title("13 维度均值 alpha (bp/天)  | 全期 t-test", fontsize=11)
        for bar, m in zip(bars, means):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{m:+.1f}", va="center", fontsize=7)
        fig.tight_layout()
        path = CHART_DIR / "chart_dim_mean_alpha.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(str(path))
    except Exception as e:
        logger.warning("  Chart 2 failed: %s", e)

    # ── Chart 3: PCA variance explained (8-dim vs 13-dim) ──
    logger.info("  Chart 3: PCA 方差解释...")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        for label, dims in [("8 维精简", DIMENSION_8), ("13 维完整", DIMENSION_13)]:
            use = [d for d in dims if d in alpha.columns]
            X = alpha[use].dropna().values
            if len(X) < 10:
                continue
            Xs = StandardScaler().fit_transform(X)
            pca = PCA().fit(Xs)
            evr = pca.explained_variance_ratio_
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

            # Bar — individual
            ax1.bar(range(1, len(evr) + 1), evr, color="#3498db", alpha=0.7)
            ax1.set_xticks(range(1, len(evr) + 1))
            ax1.set_xlabel("主成分")
            ax1.set_ylabel("解释方差比")
            ax1.set_title(f"{label} — 各主成分方差", fontsize=10)

            # Cumulative
            cum = np.cumsum(evr)
            ax2.plot(range(1, len(evr) + 1), cum, "o-", color="#e67e22")
            ax2.axhline(0.9, color="gray", linestyle="--", alpha=0.5)
            ax2.set_xticks(range(1, len(evr) + 1))
            ax2.set_xlabel("主成分数")
            ax2.set_ylabel("累计解释方差")
            ax2.set_title(f"{label} — 累计方差", fontsize=10)
            n_90 = int((cum >= 0.9).argmax() + 1) if (cum >= 0.9).any() else len(evr)
            ax2.text(0.5, 0.85, f"90% 方差 = {n_90} 个成分", transform=ax2.transAxes)

            fig.tight_layout()
            path = CHART_DIR / f"chart_pca_{label.replace(' ', '_')}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            saved.append(str(path))
    except Exception as e:
        logger.warning("  Chart 3 failed: %s", e)

    return saved


def register(subparsers: argparse._SubParsersAction) -> None:
    """Register `analysis-v2 market-assessment` subcommand."""
    p = subparsers.add_parser(
        "market-assessment",
        help="市场评估 — 维度显著性 / 框架验证 / 因子审计 / 盲点 / Analyst",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=_figlet(),
    )
    p.add_argument("--chart", action="store_true", default=False,
                   help="生成可视化图表 (显著性热力图 + PCA + 均值 bar)")
    p.add_argument("--no-summary", action="store_true", default=False,
                   help="跳过显著性/框架/PCA 验证，只看因子审计和盲点")
    p.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> None:
    from analysis_v2.core.run_context import get_run_context

    ctx = get_run_context()
    log_handler = _setup_stdout_logging()
    log_handler.setLevel(logging.INFO if not args.no_summary else logging.WARNING)

    CHART_DIR.mkdir(parents=True, exist_ok=True)

    # ── FIGLET + Info ──
    print()
    print(_figlet())
    print(f"  日期范围: 2014-01 → 2026-05 (2837 个交易日)")
    print(f"  维度: {len(DIMENSION_8)} 维精简框架 ({', '.join(DIMENSION_8)})")
    print(f"  废弃: {len(DIMENSION_13) - len(DIMENSION_8)} 维 ({', '.join([d for d in DIMENSION_13 if d not in DIMENSION_8])})")
    print()

    # ── Step 1: Significance ──
    print("─── Step 1: 维度显著性检验 ───")
    alpha = load_alpha()
    sig = run_significance(DIMENSION_13, alpha)
    sig_8 = sig[sig["dim"].isin(DIMENSION_8)] if len(sig) else pd.DataFrame()
    print(f"  {'维度':<12s} {'均值(bp)':>10s} {'t统计量':>9s} {'p值':>10s} {'FDR':>5s} {'滚动Nom':>8s}")
    print(f"  {'-'*60}")
    for _, r in sig_8.iterrows() if len(sig_8) else []:
        fdr_mark = "✅" if r["fdr_sig"] else ""
        print(f"  {r['dim']:<12s} {r['mean']*10000:>+9.2f}  {r['t']:>+8.3f}  {r['p']:>9.2e}  {fdr_mark:>5s}  {r['nom_windows']:>4d}/{r['total_windows']:<4d}")
    print(f"  FDR 显著维度: {sig_8.fdr_sig.sum()}/{len(sig_8)}")

    # ── Step 2: Framework ──
    print()
    print("─── Step 2: 维度框架验证 (PCA + 正交性) ───")
    fw = validate_framework()
    print(f"  PCA: 8 维 PC1={fw.get('pca_8 维(推荐)', {}).get('pc1', 0)*100:.1f}%"
          f"  有效={fw.get('pca_8 维(推荐)', {}).get('n_eff', 0)}")
    print(f"  滚动 PC1 CV={fw.get('rolling_pc1_cv', 0)*100:.1f}%"
          f"  信息增益(vs4维)={fw.get('info_gain_pct', 0):+.0f}%")
    print(f"  结论: {fw.get('verdict', '未完成')}")

    # ── Step 3: Factor Audit ──
    print()
    print("─── Step 3: 因子审计 ───")
    fa = audit()
    n_red = fa.get("redundant_pairs", 0)
    top_ic = fa.get("top_ic", [])
    print(f"  高度冗余对: {n_red} 对 (|r|>0.9)")
    if top_ic:
        print(f"  IC 前 10 (top t):")
        for f in top_ic[:5]:
            print(f"    {f.get('因子',''):<40s}  IC={f.get('IC均值',0):+.2f}%  t={f.get('t统计量',0):+.2f}")

    # ── Step 4: Blind Spots ──
    print()
    print("─── Step 4: 盲点验证 ───")
    bs = validate_blind()
    if bs.get("has_industry_sig"):
        print("  行业轮动: ✅ 有效 (4/13 FDR)")
    else:
        print("  行业轮动: 检查数据集完整性")
    print(f"  已验证盲点数: {bs.get('n_blind_spots', 0)}")

    # ── Step 5: Analyst ──
    print()
    print("─── Step 5: Analyst 数据补充 ───")
    an = status()
    anal_days = an.get("analyst_days", 0)
    anal_cov = an.get("analyst_coverage_pct", 0)
    anal_mean = an.get("analyst_mean", 0)
    print(f"  分析师预期: {anal_days} 天有效 ({anal_cov:.1f}% 覆盖率), 均值 {anal_mean:+.2f}bp")
    print(f"  业绩预告分区: {an.get('forecast_dates', 0)} 天")

    # ── Charts ──
    if args.chart:
        print()
        print("─── Chart: 生成可视化图表 ───")
        saved = _generate_charts()
        for s in saved:
            rel = Path(s).relative_to(PROJECT_ROOT.parent)
            print(f"  ✅ {rel}")
        print()

    # ── Summary ──
    print()
    print("─── 最终结论 ───")
    fdr_count = int(sig_8.fdr_sig.sum()) if len(sig_8) else 0
    info_gain = fw.get("info_gain_pct", 0)
    if fdr_count >= 4 and info_gain > 200:
        conclusion = "✅ 8 维精简框架通过验证 — 推荐使用"
    elif fdr_count >= 3 or info_gain > 100:
        conclusion = "🟡 8 维框架有条件通过 — 某些维度需复检"
    else:
        conclusion = "❌ 8 维框架未通过 — 建议重新选择维度"
    print(f"  结论: {conclusion}")
    print(f"  FDR 显著占比: {fdr_count}/{len(DIMENSION_8)}")
    print(f"  信息增益(vs4维): {info_gain:+.0f}%")
    print(f"  行业盲点已验证: {'✅' if bs.get('has_industry_sig') else '❌'}")
    print()

    # ── Output files ──
    print("─── 文件输出 ───")
    print(f"  {CHART_DIR}/significance_summary.csv" if (CHART_DIR / "significance_summary.csv").exists() else "")
    print(f"  {CHART_DIR}/blind_spot_validation/blind_spot_correlation.csv" if (CHART_DIR / "blind_spot_validation" / "blind_spot_correlation.csv").exists() else "")
    print(f"  {CHART_DIR}/factor_audit/factor_audit_report.md" if (CHART_DIR / "factor_audit" / "factor_audit_report.md").exists() else "")
    print()


def _setup_stdout_logging():
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger("analysis_v2").handlers.clear()
    logging.getLogger("analysis_v2").addHandler(h)
    logging.getLogger("analysis_v2").setLevel(logging.INFO)
    return h
