"""s3_fscore_quality.py — F-Score + 质量 + 价值合成因子策略

用户分析"最该深挖方向③"——补齐 F-Score / SUE / 长期反转等零成本缺口。

核心单因子合成：
综合 = f_score + roa_q + accrual_reverse + profit_margin + book_to_price

使用 analysis_v2 已有的 f_score 因子 + 财务质量因子的 z-score 合成。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

from backtest import vectorized_backtest, BacktestConfig
from data_loader import (
    load_factor_panels,
    winsorize_cross_section,
    zscore_cross_section,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# F-Score 家族的核心因子
FSCORE_FACTORS = [
    "f_score",
    "roa_q",
    "roa_ttm",
    "accrual",
    "gross_profitability",
    "grossprofitability",
    "grossprofit",
    "book_to_price",
    "debt_to_equity_ratio",
    "current_ratio",
    "roe",
    "roic",
    "earnings_yield",
]


def run(
    factor_cache: FactorCache | None = None,
    start: str = "2024-01-01",
    end: str = "2025-12-31",
    top_n: int = 30,
    hold_days: int = 5,
    rebalance_days: int = 5,
) -> dict:
    print("  [s3] Loading factor panels...")
    avail = set(FactorCache().list_available(start, end))

    # 先选在 avail 中的
    usable = [f for f in FSCORE_FACTORS if f in avail]
    if not usable:
        return {"error": "No usable F-Score factors available", "strategy_name": "s3_fscore_quality"}

    print(f"  [s3] Using factors: {usable}")
    factor_panels, returns = load_factor_panels(usable, start, end)
    common_dates = factor_panels[usable[0]].index.intersection(returns.index)

    # 横截面标准化，然后等权合成
    signal = pd.DataFrame(0.0, index=common_dates, columns=returns.columns)
    for d in common_dates:
        scores = []
        for fname in usable:
            fp = factor_panels[fname]
            if d not in fp.index:
                continue
            fv = fp.loc[d].dropna()
            if len(fv) < 10:
                continue
            # 反转方向：accrual（越高越差），debt_to_equity（越高越差）
            if fname in ("accrual", "debt_to_equity_ratio"):
                fv = -fv
            # z-score
            fv = (fv - fv.mean()) / (fv.std() + 1e-10)
            scores.append(fv)

        if len(scores) == 0:
            continue
        composite = pd.concat(scores, axis=1).mean(axis=1)
        sig_reindex = composite.reindex(returns.columns).fillna(0.0)
        signal.loc[d] = sig_reindex.values

    print(f"  [s3] Running backtest (top_n={top_n})...")
    cfg = BacktestConfig(rebalance_days=rebalance_days, top_n=top_n)
    bt_result = vectorized_backtest(
        signal=signal,
        returns=returns.reindex(common_dates),
        cfg=cfg,
        strategy_name="F-Score + Quality 价值合成",
    )
    metrics = bt_result.metrics
    print(f"      Sharpe={metrics.get('sharpe_ratio', 0):.3f} "
          f"AnnRet={metrics.get('annual_return', 0):.3%} "
          f"MaxDD={metrics.get('max_drawdown', 0):.3%}")

    return {
        "strategy_name": "F-Score + Quality 价值合成",
        "bt": bt_result,
        "signal": signal,
        "forward_ret": returns,
    }
