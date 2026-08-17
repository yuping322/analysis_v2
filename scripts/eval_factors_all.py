"""
全量因子评估脚本 — 对 data_cache/ml_data/factors_all 下所有因子进行全面评估。

评估流程:
  Phase 1: 加载数据 → 构建因子面板 dict (增量加载，避免 OOM)
  Phase 2: enhanced_metrics 全量快速扫描 (IC, decay, 分组收益, 评分)
  Phase 3: factor_returns 多空组合收益
  Phase 4: factor_correlation Top 因子相关性
  Phase 5: Top N 因子深度评估 (QualityGate + FDR + overfitting + adversarial)
  Phase 6: 综合报告输出

用法:
    python scripts/eval_factors_all.py
    python scripts/eval_factors_all.py --top-n 30 --skip-deep
    python scripts/eval_factors_all.py --years 2025,2026
    python scripts/eval_factors_all.py --years 2026 --skip-correlation --skip-deep
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.evaluation.statistics.factor_correlation import (
    compute_factor_correlation,
)
from analysis_v2.evaluation.statistics.factor_returns import (
    compute_factor_returns,
    print_returns_report,
)

from analysis_v2.evaluation.statistics.enhanced_metrics import compute_enhanced_metrics

logger = logging.getLogger(__name__)

META_COLS = [
    "instrument",
    "trade_date",
    "close",
    "open",
    "high",
    "low",
    "volume",
    "amount",
    "price_no_fq",
    "is_suspended",
    "is_st",
    "risk_flag",
    "is_limit",
    "future_return_1d",
]

DATA_ROOT = (
    Path(__file__).resolve().parent.parent / "data_cache" / "ml_data" / "factors_all"
)
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output" / "factor_eval"


def _load_year(year_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one year of data and return (close_panel, factor_panels dict)."""
    csv_files = sorted(year_dir.glob("factors_*.csv"))
    if not csv_files:
        return pd.DataFrame(), {}

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            if len(df) > 0:
                dfs.append(df)
        except Exception:
            logger.warning("Failed to read %s", f)

    if not dfs:
        return pd.DataFrame(), {}

    full = pd.concat(dfs, ignore_index=True)
    del dfs
    gc.collect()

    full["trade_date"] = pd.to_datetime(full["trade_date"])
    full = full.set_index(["trade_date", "instrument"]).sort_index()

    factor_cols = [c for c in full.columns if c not in META_COLS]
    close_panel = full["close"].unstack("instrument")

    factor_panels: dict[str, pd.DataFrame] = {}
    for col in factor_cols:
        panel = full[col].unstack("instrument")
        panel = panel.dropna(how="all", axis=0).dropna(how="all", axis=1)
        if panel.shape[0] >= 10 and panel.shape[1] >= 10:
            factor_panels[col] = panel

    del full
    gc.collect()
    return close_panel, factor_panels


def _merge_panels(
    existing: dict[str, list[pd.DataFrame]],
    new_panels: dict[str, pd.DataFrame],
) -> dict[str, list[pd.DataFrame]]:
    """Accumulate panels across years (list of DataFrames per factor)."""
    for name, panel in new_panels.items():
        if name not in existing:
            existing[name] = []
        existing[name].append(panel)
    return existing


def _concat_panels(
    accumulated: dict[str, list[pd.DataFrame]],
) -> dict[str, pd.DataFrame]:
    """Concatenate accumulated panel lists into single DataFrames."""
    result: dict[str, pd.DataFrame] = {}
    for name, panels in accumulated.items():
        if len(panels) == 1:
            result[name] = panels[0]
        else:
            combined = pd.concat(panels, axis=0)
            combined = combined[~combined.index.duplicated(keep="last")]
            combined = combined.sort_index()
            result[name] = combined
    return result


def load_all_data(
    years: list[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load all CSV files year-by-year, building factor panels incrementally.

    Returns:
        factor_panels: {factor_name: date x symbol DataFrame}
        close_panel: date x symbol close prices
    """
    if years is None:
        years = ["2024", "2025", "2026"]

    accumulated: dict[str, list[pd.DataFrame]] = {}
    close_panels = []

    for year in years:
        year_dir = DATA_ROOT / year
        if not year_dir.exists():
            logger.warning("Year directory not found: %s", year_dir)
            continue

        csv_files = sorted(year_dir.glob("factors_*.csv"))
        logger.info("Loading %d files from %s...", len(csv_files), year)
        t0 = time.time()

        close_p, factor_ps = _load_year(year_dir)
        if not close_p.empty:
            close_panels.append(close_p)
        accumulated = _merge_panels(accumulated, factor_ps)
        logger.info("  %s: %d factors, %.1fs", year, len(factor_ps), time.time() - t0)

    if not accumulated:
        raise FileNotFoundError(f"No data found in {DATA_ROOT}")

    factor_panels = _concat_panels(accumulated)
    del accumulated
    gc.collect()

    close_panel = pd.concat(close_panels, axis=0)
    close_panel = close_panel[~close_panel.index.duplicated(keep="last")].sort_index()

    logger.info(
        "Total: %d factor panels, close %s", len(factor_panels), close_panel.shape
    )
    return factor_panels, close_panel


def phase1_quick_scan(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
) -> pd.DataFrame:
    """Phase 1: enhanced_metrics 全量快速扫描。"""
    logger.info("=== Phase 1: Enhanced Metrics Quick Scan ===")
    t0 = time.time()
    result = compute_enhanced_metrics(
        factor_panels=factor_panels,
        close_panel=close_panel,
        min_dates=15,
        min_stocks=30,
        quantiles=5,
    )
    elapsed = time.time() - t0
    logger.info("Scanned %d factors in %.1fs", len(result), elapsed)
    return result


def phase2_factor_returns(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
) -> pd.DataFrame:
    """Phase 2: 多空组合收益分析。"""
    logger.info("=== Phase 2: Factor Long-Short Returns ===")
    t0 = time.time()
    returns_panel = close_panel.pct_change(fill_method=None).shift(-1)
    result = compute_factor_returns(
        factor_panels=factor_panels,
        returns_panel=returns_panel,
        n_quantiles=5,
        min_dates=30,
        min_stocks=30,
    )
    elapsed = time.time() - t0
    logger.info("Computed returns for %d factors in %.1fs", len(result), elapsed)
    return result


def phase3_correlation(
    factor_panels: dict[str, pd.DataFrame],
    top_factors: list[str],
) -> dict:
    """Phase 3: Top 因子相关性分析。"""
    logger.info("=== Phase 3: Factor Correlation (top %d) ===", len(top_factors))
    top_panels = {k: factor_panels[k] for k in top_factors if k in factor_panels}

    result = compute_factor_correlation(top_panels, method="spearman")
    logger.info(
        "Correlation: ENB=%.1f, condition_number=%.1f, near_collinear=%d",
        result.effective_number_of_bets,
        result.condition_number,
        len(result.near_collinear_pairs),
    )
    return {
        "enb": result.effective_number_of_bets,
        "condition_number": result.condition_number,
        "near_collinear_pairs": result.near_collinear_pairs,
        "correlation_matrix": result.correlation_matrix,
    }


def phase4_deep_eval(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    top_n: int = 20,
    scan_result: pd.DataFrame | None = None,
) -> list[dict]:
    """Phase 4: Top N 因子深度评估。"""
    logger.info("=== Phase 4: Deep Evaluation (top %d) ===", top_n)

    if scan_result is not None and not scan_result.empty:
        top_factors = scan_result.head(top_n)["factor"].tolist()
    else:
        top_factors = list(factor_panels.keys())[:top_n]

    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(do_backtest=False, export_json=False, export_html=False)
    )
    results = []

    for i, fname in enumerate(top_factors):
        if fname not in factor_panels:
            continue
        logger.info("[%d/%d] Deep evaluating: %s", i + 1, len(top_factors), fname)
        try:
            fp = factor_panels[fname]
            cert = evaluator.evaluate(
                FactorSpec(name=fname, panel=fp), close_data=close_panel
            )
            qg = cert.quality_gate_result
            info = {
                "factor": fname,
                "status": qg.status if qg else "ERROR",
                "ic_mean": qg.ic_analysis.ic_mean if qg else None,
                "ic_ir": qg.ic_analysis.ic_ir if qg else None,
                "ic_positive_ratio": qg.ic_analysis.ic_positive_ratio if qg else None,
                "ic_half_life": qg.ic_analysis.ic_half_life if qg else None,
                "spread_return": qg.group_analysis.spread_return if qg else None,
                "annualized_spread": qg.group_analysis.annualized_spread
                if qg
                else None,
                "monotonicity": qg.group_analysis.monotonicity if qg else None,
                "turnover_ratio": (
                    qg.stability_analysis.turnover_ratio
                    if qg and qg.stability_analysis
                    else None
                ),
                "capacity_coverage": (
                    qg.capacity_analysis.coverage_ratio
                    if qg and qg.capacity_analysis
                    else None
                ),
                "score": cert.score if cert.score_result else None,
                "grade": cert.grade if cert.score_result else None,
                "overfitting_confidence": (
                    cert.overfitting_result.score if cert.overfitting_result else None
                ),
                "adversarial_score": (
                    cert.adversarial_result.score if cert.adversarial_result else None
                ),
                "anti_overfit_score": (
                    cert.anti_overfit_result.score if cert.anti_overfit_result else None
                ),
                "warnings": qg.warnings if qg else [],
                "recommendations": qg.recommendations if qg else [],
            }
            results.append(info)
        except Exception as e:
            logger.error("Deep eval failed for %s: %s", fname, e)
            results.append({"factor": fname, "status": "ERROR", "error": str(e)})

    return results


def generate_report(
    scan_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    corr_result: dict,
    deep_results: list[dict],
    output_dir: Path,
) -> None:
    """Generate comprehensive markdown + CSV reports."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not scan_df.empty:
        scan_df.to_csv(output_dir / "factor_scan.csv", index=False)
    if not returns_df.empty:
        returns_df.to_csv(output_dir / "factor_returns.csv", index=False)
    if deep_results:
        pd.DataFrame(deep_results).to_csv(output_dir / "deep_eval.csv", index=False)

    lines = []
    lines.append("# 因子评估报告")
    lines.append(f"\n生成时间: {pd.Timestamp.now().isoformat()}")
    lines.append("\n数据范围: 2024-01-02 ~ 2026-06-04")
    lines.append(f"因子总数: {len(scan_df)}")

    lines.append("\n---")
    lines.append("\n## 1. Top 30 因子 (综合评分)")
    if not scan_df.empty:
        top30 = scan_df.head(30)
        lines.append(
            top30[
                [
                    "factor",
                    "total_score",
                    "grade",
                    "ic_mean",
                    "ic_ir",
                    "ann_spread",
                    "monotonicity",
                    "ic_half_life",
                    "turnover",
                ]
            ].to_markdown(index=False)
        )

    lines.append("\n---")
    lines.append("\n## 2. 多空组合收益 Top 20")
    if not returns_df.empty:
        top20 = returns_df.head(20)
        lines.append(
            top20[
                [
                    "factor",
                    "annualized_spread",
                    "sharpe_ratio",
                    "max_drawdown",
                    "win_rate",
                    "spread_t_stat",
                ]
            ].to_markdown(index=False)
        )

    lines.append("\n---")
    lines.append("\n## 3. 因子相关性")
    lines.append(f"- 有效因子数 (ENB): {corr_result.get('enb', 'N/A'):.1f}")
    lines.append(f"- 条件数: {corr_result.get('condition_number', 'N/A'):.1f}")
    near = corr_result.get("near_collinear_pairs", [])
    if near:
        lines.append(f"- 高相关因子对 ({len(near)} 对):")
        for pair in near[:20]:
            lines.append(f"  - {pair[0]} ↔ {pair[1]} (corr={pair[2]:.3f})")

    lines.append("\n---")
    lines.append("\n## 4. 深度评估结果")
    if deep_results:
        deep_df = pd.DataFrame(deep_results)
        cols = [
            "factor",
            "status",
            "score",
            "grade",
            "ic_mean",
            "ic_ir",
            "annualized_spread",
            "monotonicity",
            "overfitting_confidence",
            "adversarial_score",
            "anti_overfit_score",
        ]
        available = [c for c in cols if c in deep_df.columns]
        lines.append(deep_df[available].to_markdown(index=False))

    lines.append("\n---")
    lines.append("\n## 5. 评分分布")
    if not scan_df.empty and "grade" in scan_df.columns:
        grade_dist = scan_df["grade"].value_counts().sort_index()
        lines.append(grade_dist.to_markdown())

    lines.append("\n---")
    lines.append("\n## 6. 因子分类统计")
    try:
        from analysis_v2.evaluation.statistics.scoring.family_map import (
            build_auto_family_map,
        )

        all_factors = scan_df["factor"].tolist() if not scan_df.empty else []
        family_map = build_auto_family_map(all_factors)
        for fam, count in sorted(
            ((f, len(v)) for f, v in family_map.items()), key=lambda x: -x[1]
        ):
            lines.append(f"- {fam}: {count} 个因子")
    except Exception:
        pass

    report_path = output_dir / "factor_eval_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report saved to %s", report_path)


def main():
    parser = argparse.ArgumentParser(description="全量因子评估")
    parser.add_argument(
        "--years",
        type=str,
        default="2024,2025,2026",
        help="评估年份，逗号分隔",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="深度评估的 Top N 因子数",
    )
    parser.add_argument("--skip-deep", action="store_true", help="跳过深度评估")
    parser.add_argument(
        "--skip-correlation", action="store_true", help="跳过相关性分析"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_DIR),
        help="输出目录",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    years = [y.strip() for y in args.years.split(",")]
    output_dir = Path(args.output)

    logger.info("=" * 60)
    logger.info("Loading data...")
    t0 = time.time()
    factor_panels, close_panel = load_all_data(years)
    logger.info(
        "Data loaded in %.1fs: %d factors, close %s",
        time.time() - t0,
        len(factor_panels),
        close_panel.shape,
    )

    scan_df = phase1_quick_scan(factor_panels, close_panel)
    if not scan_df.empty:
        logger.info(
            "Top 10 by score:\n%s",
            scan_df.head(10)[
                ["factor", "total_score", "grade", "ic_mean", "ic_ir"]
            ].to_string(),
        )

    returns_df = phase2_factor_returns(factor_panels, close_panel)
    if not returns_df.empty:
        print_returns_report(returns_df, top_n=20)

    corr_result: dict = {}
    if not args.skip_correlation and not scan_df.empty:
        top_factors = scan_df.head(min(50, len(scan_df)))["factor"].tolist()
        corr_result = phase3_correlation(factor_panels, top_factors)

    deep_results: list[dict] = []
    if not args.skip_deep:
        deep_results = phase4_deep_eval(
            factor_panels,
            close_panel,
            top_n=args.top_n,
            scan_result=scan_df,
        )

    generate_report(scan_df, returns_df, corr_result, deep_results, output_dir)

    logger.info("=" * 60)
    logger.info("Done! Reports saved to %s", output_dir)
    if not scan_df.empty:
        logger.info("Top 5 factors: %s", scan_df.head(5)["factor"].tolist())


if __name__ == "__main__":
    main()
