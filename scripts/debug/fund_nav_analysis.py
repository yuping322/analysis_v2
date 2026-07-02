"""净值因子分析 — 用 fund_nav 数据构建收益率/波动率/回撤因子并评估 IC

用法:
    uv run python scripts/debug/fund_nav_analysis.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path("data_cache/market_data/daily/fund_nav")


def load_nav_panel() -> pd.DataFrame:
    """读取 fund_nav parquet，构建 date×fund 净值面板"""
    files = sorted(DATA_DIR.rglob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    nav = raw.pivot_table(
        index="date", columns="fund_code", values="nav", aggfunc="first"
    ).sort_index()
    return nav


def compute_nav_factors(nav: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """基于净值序列的因子"""
    ret = nav.pct_change()
    factors = {}

    # 收益率因子
    for n in (1, 5, 10, 20):
        factors[f"nav_ret_{n}d"] = nav.pct_change(n)

    # 波动率因子
    for n in (5, 10, 20):
        factors[f"nav_vol_{n}d"] = ret.rolling(n).std()
        down = ret.where(ret < 0, 0)
        factors[f"nav_down_vol_{n}d"] = down.rolling(n).std()

    # 滚动夏普 (年化)
    for n in (10, 20):
        mu = ret.rolling(n).mean() * 252
        sigma = ret.rolling(n).std() * np.sqrt(252)
        factors[f"nav_sharpe_{n}d"] = mu / (sigma + 1e-10)

    # 回撤因子
    wealth = (1 + ret.fillna(0)).cumprod()
    running_max = wealth.expanding().max()
    drawdown = wealth / running_max - 1
    for n in (5, 10, 20):
        factors[f"nav_dd_{n}d"] = drawdown.rolling(n).min()
    factors["nav_dd_current"] = drawdown

    # 动量加速 (ret_5 - ret_20，即短期 vs 长期)
    factors["nav_momentum_accel"] = nav.pct_change(5) - nav.pct_change(20)

    return factors


def evaluate_nav_factors(
    factors: dict[str, pd.DataFrame], nav: pd.DataFrame
) -> pd.DataFrame:
    """评估净值因子"""
    sys.path.insert(0, ".")

    from analysis_v2.evaluation.statistics.enhanced_metrics import compute_enhanced_metrics
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator, FactorSpec, UnifiedConfig

    logger.info("Running enhanced metrics scan on %d NAV factors...", len(factors))
    scan_df = compute_enhanced_metrics(
        factor_panels=factors,
        close_panel=nav,
        min_dates=10,
        min_stocks=20,
        quantiles=5,
    )
    logger.info(
        "Scan done:\n%s",
        scan_df[["factor", "ic_mean", "ic_ir", "ann_spread", "total_score", "grade"]]
        .to_string(),
    )

    top_n = min(10, len(scan_df))
    top_names = scan_df.head(top_n)["factor"].tolist()
    logger.info("Deep evaluating top %d: %s", top_n, top_names)

    evaluator = UnifiedEvaluator(
        config=UnifiedConfig(do_backtest=False, export_json=False, export_html=False)
    )
    deep_results = {}
    for name in top_names:
        try:
            cert = evaluator.evaluate(
                FactorSpec(name=name, panel=factors[name]),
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
                    "ic_std": qg.ic_analysis.ic_std,
                    "ann_spread": (
                        qg.group_analysis.annualized_spread
                        if qg.group_analysis
                        else None
                    ),
                    "monotonicity": (
                        qg.group_analysis.monotonicity if qg.group_analysis else None
                    ),
                    "grade": er.score_result.grade if er.score_result else None,
                    "total_score": er.score_result.total_score if er.score_result else None,
                }
            )
    deep_df = pd.DataFrame(rows).sort_values("total_score", ascending=False)
    logger.info("Deep evaluation results:\n%s", deep_df.to_string())
    return scan_df


def main():
    logger.info("Loading NAV data...")
    nav = load_nav_panel()
    logger.info("NAV panel: %s (dates x funds)", nav.shape)

    logger.info("Computing NAV factors...")
    factors = compute_nav_factors(nav)

    valid = {}
    for name, panel in factors.items():
        panel = panel.replace([np.inf, -np.inf], np.nan)
        n_cols = panel.notna().sum().sum()
        if n_cols > len(panel) * 3:
            valid[name] = panel
    logger.info("Valid factors: %d / %d", len(valid), len(factors))

    evaluate_nav_factors(valid, nav)
    logger.info("Done.")


if __name__ == "__main__":
    main()
