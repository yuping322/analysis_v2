"""s5_single_factor_baseline.py — 单因子基线策略（用于对照）

每个单因子独立跑 long-only top N，展示因子本身的 alpha 能力（无 regime、无合成）。

供对比的最佳单因子（来自 analysis_v2 研究用户复现）：
- momentum（动量，signal 最强的量价因子之一）
- residual_volatility（低波，跨市场最稳健）
- f_score（财务健康最优基本面因子）
- reversal_1y（长期反转）
- reversal_2y
- accumulative（收益累积，Barra 风格）
- value（价值）
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified import FactorEval

from backtest import vectorized_backtest, BacktestConfig
from data_loader import load_factor_panels, zscore_cross_section

warnings.filterwarnings("ignore", category=FutureWarning)

BASELINE_FACTORS = [
    "momentum",
    "f_score",
    "residual_volatility",
    "reversal_1y",
    "reversal_2y",
    "eps",
    "sp",
    "beta",
    "mom_1y",
    "grossprofitability",
    "gross_profit_margin",
    "liquidity_amihud",
    "rank_1m",
    "roe",
    "roic",
    "book_to_price",
]


def run(
    factor_cache: FactorCache | None = None,
    start: str = "2024-01-01",
    end: str = "2025-12-31",
    top_n: int = 30,
    hold_days: int = 5,
    rebalance_days: int = 5,
) -> dict:
    print("  [s5] Loading single-factor baselines...")
    avail = set(FactorCache().list_available(start, end))
    usable = [f for f in BASELINE_FACTORS if f in avail]
    if not usable:
        return {"error": "No baseline factors available", "strategy_name": "s5_baselines"}
    print(f"  [s5] Evaluating {len(usable)} single factors...")

    factor_panels, returns = load_factor_panels(usable, start, end)
    common_dates = factor_panels[usable[0]].index.intersection(returns.index)
    returns_aligned = returns.reindex(common_dates)

    # 每个因子独立回测
    results = {}
    evalu = FactorEval()
    ic_summaries = {}
    for fname in usable:
        fp = factor_panels[fname].reindex(common_dates)
        if len(fp) < 10:
            continue
        if fname in ("residual_volatility", "beta", "liquidity_amihud"):
            fp_signal = -fp  # 反转方向
        else:
            fp_signal = fp.copy()

        # IC summary
        try:
            ic = evalu.ic(fp_signal, returns_aligned, method="rank", min_stocks=30)
            ic_summaries[fname] = evalu.ic_summary(ic)
        except Exception:
            ic_summaries[fname] = {"mean_ic": 0.0, "ir": 0.0, "t_stat": 0.0, "p_value": 1.0, "n_days": 0}

        # Backtest
        signal = zscore_cross_section(fp_signal)
        cfg = BacktestConfig(rebalance_days=rebalance_days, top_n=top_n)
        bt = vectorized_backtest(
            signal=signal,
            returns=returns_aligned,
            cfg=cfg,
            strategy_name=f"Single: {fname}",
        )
        results[fname] = bt

    # 汇总
    summary_rows = []
    for fname in usable:
        if fname not in results:
            continue
        bt = results[fname]
        m = bt.metrics
        ic = ic_summaries.get(fname, {})
        summary_rows.append({
            "factor": fname,
            "sharpe": m.get("sharpe_ratio", 0),
            "annual_return": m.get("annual_return", 0),
            "max_dd": m.get("max_drawdown", 0),
            "win_rate": m.get("win_rate", 0),
            "ic": ic.get("mean_ic", 0),
            "ir": ic.get("ir", 0),
            "t_stat": ic.get("t_stat", 0),
            "n_days": m.get("n_days", 0),
        })

    # 打印排名
    if summary_rows:
        rank = sorted(summary_rows, key=lambda r: r["sharpe"], reverse=True)
        print(f"  [s5] Single factor ranking by Sharpe:")
        for r in rank[:10]:
            print(f"      {r['factor']:30s} Sharpe={r['sharpe']:.3f} "
                  f"AnnRet={r['annual_return']:.3%} DD={r['max_dd']:.3%} "
                  f"IC={r['ic']:+.4f}")

    return {
        "strategy_name": "Single Factor Baselines",
        "single_factor_results": results,
        "ic_summaries": ic_summaries,
        "summary_rows": summary_rows,
        "forward_ret": returns,
    }
