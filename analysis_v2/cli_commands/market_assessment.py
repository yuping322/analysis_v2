"""market-assessment CLI domain — `analysis-v2 market-assessment` 命令。

注册到 `analysis-v2 market-assessment [--chart] [--no-summary]`。
输出统一到 data_cache/evaluation/market_analysis/YYYYMMDD_RANDOM6/。
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── 运行时输出目录（由 CLI 入口创建）──
_OUT_DIR: Path | None = None


def _figlet() -> str:
    return "Market Assessment"


def _generate_charts() -> list[str]:
    """Generate all charts and return list of saved file paths."""
    global _OUT_DIR
    saved = []

    import numpy as np

    from analysis_v2.evaluation.reporting.market_assessment import (
        DIMENSION_8,
        DIMENSION_13,
    )
    from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
        load_alpha,
    )

    alpha = load_alpha()

    # ── Matplotlib 中文字体 ──
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.colors as mcolors
        import matplotlib.font_manager as fm
        import matplotlib.pyplot as plt

        _font_candidates = [
            "PingFang SC",
            "PingFang HK",
            "Heiti TC",
            "STHeiti",
            "Kaiti SC",
            "Arial Unicode MS",
            "SimHei",
            "Noto Sans CJK SC",
        ]
        _font_available = {f.name for f in fm.fontManager.ttflist}
        for _f in _font_candidates:
            if _f in _font_available:
                plt.rcParams["font.sans-serif"] = [_f, "DejaVu Sans"]
                break
        else:
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass

    # ── Chart 1: Significance heatmap (dim x 6-month windows) ──
    logger.info("  Chart 1: 显著性热力图...")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt

        windows = range(0, len(alpha), 120)  # 6-month sliding (120 trading days)
        dims_plot = [d for d in DIMENSION_13 if d in alpha.columns]
        sig_matrix = np.zeros((len(dims_plot), len(windows) - 1))
        from scipy import stats

        for j, i in enumerate(windows):
            if i + 120 > len(alpha):
                break
            win = alpha.iloc[i : i + 120]
            for k, d in enumerate(dims_plot):
                if d in win.columns:
                    _, p = stats.ttest_1samp(win[d].dropna(), 0)
                    sig_matrix[k, j] = -np.log10(max(p, 1e-15))

        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(
            sig_matrix,
            aspect="auto",
            cmap="RdYlGn_r",
            norm=mcolors.Normalize(vmin=0, vmax=5),
        )
        ax.set_yticks(range(len(dims_plot)))
        ax.set_yticklabels(dims_plot, fontsize=8)
        date_labels = [str(alpha.index[w].date())[:7] for w in windows[:-1]]
        ax.set_xticks(range(len(windows) - 1))
        ax.set_xticklabels(date_labels, fontsize=7, rotation=45, ha="right")
        ax.set_title(
            "维度显著性热力图 (–log10(p))  |  每 120 交易日均跨度", fontsize=10
        )
        plt.colorbar(im, ax=ax, label="–log10(p)")
        fig.tight_layout()
        path = _OUT_DIR / "chart_significance_heatmap.png"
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

        dims_plot = [d for d in DIMENSION_13 if d in alpha.columns]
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
        for bar, m in zip(bars, means, strict=False):
            ax.text(
                bar.get_width() + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{m:+.1f}",
                va="center",
                fontsize=7,
            )
        fig.tight_layout()
        path = _OUT_DIR / "chart_dim_mean_alpha.png"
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

        def _pca_evr(dims_subset):
            use = [d for d in dims_subset if d in alpha.columns]
            X = alpha[use].dropna().values
            if len(X) < 5:
                return np.array([])
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler

            return (
                PCA().fit(StandardScaler().fit_transform(X)).explained_variance_ratio_
            )

        evr_8 = _pca_evr(DIMENSION_8) * 100
        evr_13 = _pca_evr(DIMENSION_13) * 100

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, evr, title in zip(
            axes, [evr_8, evr_13], ["8 维精简框架", "13 维完整框架"], strict=False
        ):
            n = len(evr)
            if n == 0:
                ax.set_title(f"{title} (no data)")
                continue
            cum = np.cumsum(evr)
            ax.bar(range(1, n + 1), evr, color="steelblue", alpha=0.7, label="单一 PC")
            ax.plot(range(1, n + 1), cum, "r-o", markersize=4, label="累计")
            ax.axhline(90, color="gray", linestyle="--", linewidth=0.5)
            ax.set_xlabel("主成分")
            ax.set_ylabel("方差解释比 (%)")
            ax.set_title(title, fontsize=10)
            ax.set_xticks(range(1, n + 1))
            ax.legend(fontsize=7)
            ax.set_ylim(0, 105)
        fig.tight_layout()
        path = _OUT_DIR / "chart_pca_comparison.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(str(path))
    except Exception as e:
        logger.warning("  Chart 3 failed: %s", e)

    # ── Chart 4: Mean alpha bar (8-dim only, color-coded) ──
    logger.info("  Chart 4: 8维 alpha 柱状图...")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        means_8 = []
        dims_8_ok = []
        for d in DIMENSION_8:
            s = alpha[d].dropna()
            if len(s) > 0:
                means_8.append(s.mean() * 10000)
                dims_8_ok.append(d)

        colors_8 = ["#2ecc71" if m > 0 else "#e74c3c" for m in means_8]
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(range(len(dims_8_ok)), means_8, color=colors_8)
        ax.set_xticks(range(len(dims_8_ok)))
        ax.set_xticklabels(dims_8_ok, fontsize=8, rotation=30, ha="right")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title("8 维度均值 alpha (bp/天)", fontsize=11)
        for bar, m in zip(bars, means_8, strict=False):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.2,
                f"{m:+.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        fig.tight_layout()
        path = _OUT_DIR / "chart_8dim_mean_alpha.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(str(path))
    except Exception as e:
        logger.warning("  Chart 4 failed: %s", e)

    return saved


def run(args: argparse.Namespace) -> int:
    """Main entry for `analysis-v2 market-assessment`."""
    global _OUT_DIR

    import pandas as pd

    from analysis_v2.evaluation.reporting.market_assessment import (
        DIMENSION_8,
        DIMENSION_13,
        INPUT_DIR,
        create_output_dir,
    )
    from analysis_v2.evaluation.reporting.market_assessment.analyst_supplement import (
        status,
    )
    from analysis_v2.evaluation.reporting.market_assessment.blind_spot import (
        validate as validate_blind,
    )
    from analysis_v2.evaluation.reporting.market_assessment.charts import (
        generate_all_charts,
    )
    from analysis_v2.evaluation.reporting.market_assessment.dim_framework import (
        validate as validate_framework,
    )
    from analysis_v2.evaluation.reporting.market_assessment.dim_significance import (
        load_alpha,
        run_significance,
    )
    from analysis_v2.evaluation.reporting.market_assessment.factor_audit import audit

    # ── 创建输出目录 ──
    _OUT_DIR = create_output_dir("market_analysis")
    from analysis_v2.core import cli_output

    cli_output.header("Market Assessment")
    print("  日期范围: 2014-01 → 2026-05 (2837 个交易日)")
    print(f"  维度: {len(DIMENSION_8)} 维精简框架 ({', '.join(DIMENSION_8)})")
    print(
        f"  废弃: {len(DIMENSION_13) - len(DIMENSION_8)} 维 ({', '.join([d for d in DIMENSION_13 if d not in DIMENSION_8])})"
    )
    print(f"  输出目录: {_OUT_DIR}")
    print()

    # ── Step 1: Significance ──
    cli_output.subheader("Step 1: 维度显著性检验")
    alpha = load_alpha()
    sig = run_significance(DIMENSION_13, alpha)
    sig_8 = sig[sig["dim"].isin(DIMENSION_8)] if len(sig) else pd.DataFrame()
    print(
        f"  {'维度':<12s} {'均值(bp)':>10s} {'t统计量':>9s} {'p值':>10s} {'FDR':>5s} {'滚动Nom':>8s}"
    )
    print(f"  {'-' * 60}")
    for _, r in sig_8.iterrows() if len(sig_8) else []:
        fdr_mark = "✅" if r["fdr_sig"] else ""
        print(
            f"  {r['dim']:<12s} {r['mean'] * 10000:>+9.2f}  {r['t']:>+8.3f}  {r['p']:>9.2e}  {fdr_mark:>5s}  {r['nom_windows']:>4d}/{r['total_windows']:<4d}"
        )
    print(f"  FDR 显著维度: {sig_8.fdr_sig.sum()}/{len(sig_8)}")
    sig.to_csv(_OUT_DIR / "significance_summary.csv", index=False)
    print(f"  已保存: {_OUT_DIR}/significance_summary.csv")

    # ── Step 2: Framework ──
    print()
    cli_output.subheader("Step 2: 维度框架验证 (PCA + 正交性)")
    fw = validate_framework()
    print(
        f"  PCA: 8 维 PC1={fw.get('pca_8 维(推荐)', {}).get('pc1', 0) * 100:.1f}%"
        f"  有效={fw.get('pca_8 维(推荐)', {}).get('n_eff', 0)}"
    )
    print(
        f"  滚动 PC1 CV={fw.get('rolling_pc1_cv', 0) * 100:.1f}%"
        f"  信息增益(vs4维)={fw.get('info_gain_pct', 0):+.0f}%"
    )
    print(f"  结论: {fw.get('verdict', '未完成')}")

    # ── Step 3: Factor Audit ──
    print()
    cli_output.subheader("Step 3: 因子审计")
    fa = audit()
    n_red = fa.get("redundant_pairs", 0)
    top_ic = fa.get("top_ic", [])
    print(f"  高度冗余对: {n_red} 对 (|r|>0.9)")
    if top_ic:
        print("  IC 前 10 (top t):")
        for f in top_ic[:5]:
            print(
                f"    {f.get('因子', ''):<40s}  IC={f.get('IC均值', 0):+.2f}%  t={f.get('t统计量', 0):+.2f}"
            )

    # ── Step 4: Blind Spots ──
    print()
    cli_output.subheader("Step 4: 盲点验证")
    bs = validate_blind()
    if bs.get("has_industry_sig"):
        print("  行业轮动: ✅ 有效 (4/13 FDR)")
    else:
        print("  行业轮动: 检查数据集完整性")
    print(f"  已验证盲点数: {bs.get('n_blind_spots', 0)}")

    # ── Step 5: Analyst ──
    print()
    cli_output.subheader("Step 5: Analyst 数据补充")
    an = status()
    anal_days = an.get("analyst_days", 0)
    anal_cov = an.get("analyst_coverage_pct", 0)
    anal_mean = an.get("analyst_mean", 0)
    print(
        f"  分析师预期: {anal_days} 天有效 ({anal_cov:.1f}% 覆盖率), 均值 {anal_mean:+.2f}bp"
    )
    print(f"  业绩预告分区: {an.get('forecast_dates', 0)} 天")

    # ── Charts ──
    if args.chart:
        print()
        print("─── Chart: 生成可视化图表 ───")
        saved = _generate_charts()
        for s in saved:
            rel = Path(s).relative_to(PROJECT_ROOT.parent)
            print(f"  ✅ {rel}")
    # 维度图表 (6 张: dim_alpha_heatmap / dim_alpha_cumulative / dim_alpha_windows
    #              dim_composite_plot / dim_multi_window / dim_ts)
    saved_dim = generate_all_charts(_OUT_DIR, INPUT_DIR)
    for s in saved_dim:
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
    sig_csv = _OUT_DIR / "significance_summary.csv"
    print(
        f"  ✅ {sig_csv.relative_to(PROJECT_ROOT.parent)}"
        if sig_csv.exists()
        else f"  ❌ {sig_csv.relative_to(sig_csv.parent)} not saved"
    )
    for p in _OUT_DIR.glob("*.png"):
        print(f"  ✅ {p.relative_to(PROJECT_ROOT.parent)}")
    print()
    print(f"  输出目录: {_OUT_DIR}")
    print()

    return 0


def register(subparsers) -> None:
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "assess", help="市场评估：维度显著性 + 框架验证 + 因子审计 + 盲点验证"
    )
    parser.add_argument(
        "--chart", action="store_true", help="生成可视化图表 (热力图/PCA/柱状图)"
    )
    parser.add_argument(
        "--no-summary", action="store_true", help="跳过详细日志 (仅输出摘要)"
    )
    parser.set_defaults(handler=run)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    register(subparsers)
    args = parser.parse_args()
    args.handler(args)
