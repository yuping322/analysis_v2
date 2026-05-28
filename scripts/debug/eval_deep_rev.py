"""deep_rev 因子完整评估 + 双向回测"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.backtesting import BacktestRunner
from analysis_v2.backtesting.types import BacktestConfig
from analysis_v2.evaluation import QualityGate, FactorScorer
from analysis_v2.evaluation.panel_utils import build_factor_panel, build_returns_panel
from analysis_v2.factors.expression.evaluator import evaluate_panel_expression as eval_expr
from analysis_v2.evaluation.cli.loader import DataLoader
from analysis_v2.evaluation.cli.config import EvaluationConfig

EXPR = "rank(-ts_delta(close, 5) * 0.35 + -ts_delta(close, 20) * 0.35 + -ts_delta(close, 60) * 0.3)"
FACTOR_NAME = "deep_rev"
POOL_NAMES = ["HS300", "ZZ500", "ZZ1000"]
START = "2025-01-01"
END = "2026-05-27"

def main():
    config = EvaluationConfig.defaults()
    loader = DataLoader(factor_dir=config.data.factor_dir, market_dir=config.data.market_dir)

    print("=" * 70)
    print(f"因子: {FACTOR_NAME}")
    print(f"表达式: {EXPR}")
    print(f"区间: {START} ~ {END}")
    print("=" * 70)

    # 1. 加载行情（用 extended panel 来填充 _raw_columns）
    print(f"\n[1] 加载行情...")
    ext_panel = loader.load_extended_panel(start_date=START, end_date=END)
    close_panel = loader.load_close_panel(start_date=START, end_date=END)
    raw_columns = getattr(loader, "_raw_columns", {})
    print(f"    全市场: {close_panel.shape[0]}天 x {close_panel.shape[1]}股")
    print(f"    扩展字段: {list(raw_columns.keys())}")

    # 2. 计算因子（全市场）- 用 ext_panel 作为 panel, raw_columns 提供 close/open/...
    print(f"\n[2] 计算因子...")
    series = eval_expr(EXPR, ext_panel, raw_columns)
    if isinstance(series.index, pd.MultiIndex):
        factor_full = series.unstack("symbol")
    else:
        factor_full = series.to_frame(FACTOR_NAME).T
    print(f"    全市场因子: {factor_full.shape}")

    # 3. 逐股票池评估+回测
    for pool_name in POOL_NAMES:
        print(f"\n{'='*70}")
        print(f"股票池: {pool_name}")
        print(f"{'='*70}")

        pool_syms = {s.lower() for s in _get_pool_symbols(pool_name, END)}
        fc_cols = {c.lower(): c for c in factor_full.columns}
        cp_cols = {c.lower(): c for c in close_panel.columns}
        common_lc = pool_syms & set(fc_cols.keys()) & set(cp_cols.keys())
        common = {fc_cols[s] for s in common_lc}
        if len(common) < 10:
            print(f"    池中仅有 {len(common)} 只股票可用，跳过")
            continue
        print(f"    有效股票: {len(common)}")

        fp = factor_full[list(common)].copy()
        cp = close_panel[list(common)].copy()

        # QualityGate 评估
        rp = build_returns_panel(cp, periods=[1, 5, 10, 20])
        fpanel = build_factor_panel(fp, FACTOR_NAME)
        qg = QualityGate()
        qg_result = qg.validate_factor(fpanel, rp, factor_name=FACTOR_NAME)
        _print_qg(qg_result)

        scorer = FactorScorer()
        score = scorer.score(qg_result)
        print(f"    [评分] {score.total_score:.1f} → {score.grade}")
        for k, v in score.dimension_scores.items():
            print(f"      {k}: {v:.1f}")

        # 回测: 反转方向 (long Q1 + short Q5)
        _run_single_bt(cp, fp, pool_name, "反转方向", "both")

        # 回测: 动量方向 (long Q5 + short Q1 = 取反因子)
        inv_fp = fp.mul(-1)
        _run_single_bt(cp, inv_fp, pool_name, "动量方向", "both")

    print(f"\n{'='*70}")
    print("完成! ✅")


def _get_pool_symbols(name: str, date: str) -> set:
    from analysis_v2.core.symbols import get_stock_pool
    return set(get_stock_pool(name, date))


def _run_single_bt(
    close: pd.DataFrame,
    factor_df: pd.DataFrame,
    pool_name: str,
    label: str,
    direction: str,
):
    """运行回测"""
    ohlcv = _build_ohlcv(close)
    bm_series = close.get("000300.SH", close.mean(axis=1))
    if isinstance(bm_series, pd.DataFrame):
        bm_series = bm_series.iloc[:, 0]

    cfg = BacktestConfig(
        initial_capital=10_000_000,
        commission=0.0003,
    )
    runner = BacktestRunner(cfg)
    result = runner.run(
        ohlcv=ohlcv,
        factor=factor_df,
        n_quantiles=5,
        benchmark=bm_series,
    )
    print(f"    [{label}] {pool_name}")
    print(f"      总收益:  {result.total_return:>8.4f} ({result.total_return*100:.2f}%)")
    print(f"      年化收益: {result.annual_return:>8.4f}")
    print(f"      年化波动: {result.volatility:>8.4f}")
    print(f"      夏普:     {result.sharpe_ratio:>8.2f}")
    print(f"      最大回撤: {result.max_drawdown:>8.4f}")
    print(f"      胜率:     {result.win_rate:>8.2%}")
    return result


def _build_ohlcv(close: pd.DataFrame) -> pd.DataFrame:
    """OHLCV wide format (dates × symbols) — treated as close prices directly."""
    return close.ffill().dropna(axis=1, how="all")


def _print_qg(r):
    print(f"    [QualityGate] 状态: {r.status}")
    ic = r.ic_analysis
    gr = r.group_analysis
    print(f"      IC mean={ic.ic_mean:.4f}, std={ic.ic_std:.4f}, IR={ic.ic_ir:.2f}")
    print(f"      IC t-stat={ic.ic_nw_t_stat:.2f}, p={ic.ic_significance:.2e}")
    print(f"      正向比例: {ic.ic_positive_ratio:.1%}")
    print(f"      IC 半衰期: {ic.ic_half_life:.1f}天 衰减: {ic.ic_decay:.3f}")
    print(f"      Q1={gr.q1_return:.4f}, Q5={gr.q5_return:.4f}")
    print(f"      价差={gr.spread_return:.4f}, t-stat={gr.spread_t_stat:.2f}")
    print(f"      年化价差={gr.annualized_spread:.2f}")
    print(f"      单调性={gr.monotonicity:.3f}")


if __name__ == "__main__":
    main()
