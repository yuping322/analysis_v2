"""持仓因子分析 — 用 fund_portfolio 数据构建集中度因子并评估

用法:
    uv run python scripts/debug/fund_portfolio_analysis.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

PF_DIR = Path("data_cache/market_data/daily/fund_portfolio")


def load_portfolio() -> pd.DataFrame:
    """读取 fund_portfolio parquet"""
    files = sorted(PF_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # market_value 是唯一有数据的列，weight 和 shares 全空
    return raw


def compute_concentration_factors(
    pf: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """构建集中度因子面板（date×fund_code）"""
    # 按 fund + date 分组
    groups = pf.groupby(["fund_code", "date"])
    records = []
    for (fund, dt), grp in groups:
        mv = grp["market_value"].dropna()
        total_mv = mv.sum()
        if total_mv == 0:
            continue
        weights = mv / total_mv
        sorted_w = weights.sort_values(ascending=False)
        n = len(sorted_w)
        w2 = sorted_w**2
        records.append(
            {
                "fund_code": fund,
                "date": dt,
                "top1_pct": sorted_w.iloc[0] if n >= 1 else 0,
                "top3_pct": sorted_w.iloc[:3].sum() if n >= 3 else sorted_w.sum(),
                "top5_pct": sorted_w.iloc[:5].sum() if n >= 5 else sorted_w.sum(),
                "top10_pct": sorted_w.iloc[:10].sum() if n >= 10 else sorted_w.sum(),
                "herfindahl": w2.sum(),
                "holding_count": n,
                "avg_position_pct": 1.0 / n if n > 0 else 0,
            }
        )
    conc = pd.DataFrame(records)
    logger.info("Concentration records: %d", len(conc))

    # 透视成 date×fund 面板
    factors = {}
    for col in (
        "top1_pct",
        "top3_pct",
        "top5_pct",
        "top10_pct",
        "herfindahl",
        "holding_count",
        "avg_position_pct",
    ):
        panel = conc.pivot_table(
            index="date", columns="fund_code", values=col, aggfunc="first"
        ).sort_index()
        factors[col] = panel
    return factors


def load_nav_panel() -> pd.DataFrame:
    """读取 NAV 面板，作为收益基准"""
    nav_dir = Path("data_cache/market_data/daily/fund_nav")
    files = sorted(nav_dir.rglob("*.parquet"))
    if not files:
        logger.warning("No NAV data found")
        return pd.DataFrame()
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return raw.pivot_table(
        index="date", columns="fund_code", values="nav", aggfunc="first"
    ).sort_index()


def main():
    logger.info("Loading portfolio data...")
    pf = load_portfolio()
    logger.info(
        "Portfolio: %d rows, funds=%d, dates=%d",
        len(pf),
        pf["fund_code"].nunique(),
        pf["date"].nunique(),
    )

    logger.info("Computing concentration factors...")
    factors = compute_concentration_factors(pf)
    for name, panel in factors.items():
        logger.info("  %s: %s (dates x funds)", name, panel.shape)

    # 读取 NAV 作为收益面板
    nav = load_nav_panel()
    if nav.empty:
        logger.warning("No NAV data — cannot evaluate portfolio factors")
        return
    logger.info("NAV panel: %s", nav.shape)

    # 因子和 NAV 只取共同基金
    common_funds = set()
    for panel in factors.values():
        common_funds.update(panel.columns)
    common_funds &= set(nav.columns)
    nav = nav[sorted(common_funds)]
    aligned = {}
    for name, panel in factors.items():
        common = sorted(set(panel.columns) & set(nav.columns))
        if len(common) < 5:
            logger.warning("  %s: only %d common funds, skipping", name, len(common))
            continue
        # forward-fill 到日频（先 ffill 去掉原面板中因其他基金报告产生的 NaN 间隙）
        filled = panel[common].reindex(nav.index).ffill()
        aligned[name] = filled

    logger.info("Aligned %d factors with NAV panel", len(aligned))

    # 评估
    sys.path.insert(0, ".")

    from analysis_v2.evaluation.statistics.enhanced_metrics import compute_enhanced_metrics
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator, FactorSpec, UnifiedConfig

    logger.info("Running enhanced metrics scan...")
    scan_df = compute_enhanced_metrics(
        factor_panels=aligned,
        close_panel=nav,
        min_dates=5,
        min_stocks=10,
        quantiles=5,
    )
    if scan_df.empty:
        logger.warning("Enhanced metrics scan returned no valid factors")
        logger.info("Checking factor coverage...")
        for name, panel in aligned.items():
            valid = panel.notna().sum(axis=1)
            logger.info("  %s: dates_with_data=%d, avg_funds_per_date=%.1f",
                        name, (valid > 0).sum(), valid[valid > 0].mean())
        return scan_df

    logger.info(
        "Scan done:\n%s",
        scan_df[["factor", "ic_mean", "ic_ir", "ann_spread", "total_score", "grade"]]
        .to_string(),
    )

    top_n = min(5, len(scan_df))
    top_names = scan_df.head(top_n)["factor"].tolist()
    if top_names:
        logger.info("Deep evaluating top %d: %s", top_n, top_names)
        evaluator = UnifiedEvaluator(
            config=UnifiedConfig(do_backtest=False, export_json=False, export_html=False)
        )
        deep_results = {}
        for name in top_names:
            try:
                cert = evaluator.evaluate(
                    FactorSpec(name=name, panel=aligned[name]),
                    close_data=nav,
                )
                deep_results[name] = cert
            except Exception as exc:
                logger.warning('Factor "%s" evaluation failed: %s', name, exc)
                deep_results[name] = None
        rows = []
        for name, er in deep_results.items():
            qg = er.quality_gate
            if qg and qg.ic_analysis:
                rows.append(
                    {
                        "factor": name,
                        "ic_mean": qg.ic_analysis.ic_mean,
                        "ic_ir": qg.ic_analysis.ic_ir,
                        "ann_spread": (
                            qg.group_analysis.annualized_spread
                            if qg.group_analysis
                            else None
                        ),
                        "monotonicity": (
                            qg.group_analysis.monotonicity
                            if qg.group_analysis
                            else None
                        ),
                        "grade": er.score_result.grade if er.score_result else None,
                        "total_score": er.score_result.total_score if er.score_result else None,
                    }
                )
        deep_df = pd.DataFrame(rows).sort_values("total_score", ascending=False)
        logger.info("Deep evaluation results:\n%s", deep_df.to_string())
    else:
        logger.warning("No factors passed the scan")

    logger.info("Done.")


if __name__ == "__main__":
    main()
