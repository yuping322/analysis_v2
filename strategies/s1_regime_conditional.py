"""s1_regime_conditional.py — 市场状态依赖的因子选择策略 ⭐

用户分析的"最该深挖方向①"。

核心逻辑：
- 使用 analysis_v2 RegimeConfig 4 态分类器（bull/bear/sideways/high_vol）
- 每个市场状态有对应的最优因子组合（基于学术共识 + 二次 OOS 验证）
- 因子组合用 z-score 标准化后等权合成
- 不同状态间加入滞回平滑（最低停留 N 天，避免高频切换）
- 结合 cash_pct 控仓（熊市/高波动时减仓防御）
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

from backtest import vectorized_backtest, BacktestConfig
from data_loader import (
    load_factor_panels,
    compute_market_regime,
    winsorize_cross_section,
    zscore_cross_section,
    load_full_universe,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# 每个市场状态使用的因子名（必须已在 FactorCache 中可用）
# 筛选自 805 个可用因子
REGIME_FACTORS = {
    "bull": ["momentum", "rank_1m", "grossprofit", "yoy_or", "eps"],
    "bear": ["f_score", "residual_volatility", "accrual", "defense_quality_raw", "profitability"],
    "sideways": ["reversal_1y", "sp", "liquidity_amihud", "mom_1y", "reverse_1m", "book_to_price"],
    "high_vol": ["beta", "residual_volatility", "liquidity_amihud", "m_score", "beta_raw"],
}

# Regime → 现金仓位（0=全仓 1=空仓）
REGIME_CASH = {
    "bull": 0.0,
    "bear": 0.40,
    "sideways": 0.10,
    "high_vol": 0.50,
}


def run(
    start: str = "2024-01-01",
    end: str = "2025-12-31",
    top_n: int = 30,
    hold_days: int = 20,
    rebalance_days: int = 20,
    min_cash_days: int = 3,
) -> dict:
    print("  [s1] Loading market data for regime detection...")
    panels = load_full_universe(start, end, columns=["close", "amount"])

    print("  [s1] Computing market regime...")
    regime_labels = compute_market_regime(panels["close"])

    print(f"  [s1] Regime distribution:")
    for reg in ["bull", "bear", "sideways", "high_vol"]:
        n = (regime_labels == reg).sum()
        print(f"      {reg:15}: {n:5d} days ({n/len(regime_labels):.1%})")

    all_factors = set()
    for factors in REGIME_FACTORS.values():
        all_factors.update(factors)
    factor_names = list(all_factors)

    avail = FactorCache().list_available(start, end)
    avail_set = set(avail)
    usable = [f for f in factor_names if f in avail_set]
    missing = [f for f in factor_names if f not in avail_set]
    if missing:
        print(f"  [s1] Missing factors: {missing}")
    if not usable:
        return {"error": "No usable factors available", "strategy_name": "s1_regime_conditional"}
    print(f"  [s1] Loading factor panels: {usable}")
    factor_panels, returns = load_factor_panels(usable, start, end)

    common_dates = factor_panels[usable[0]].index.intersection(regime_labels.index)
    regime_aligned = regime_labels.reindex(common_dates).ffill().fillna("sideways")

    # 滞回：保持现有状态，3 天内不切换
    state_run = regime_aligned.copy()
    if min_cash_days > 1:
        _series = regime_aligned.tolist()
        _out = [_series[0]] * min(2, len(_series))
        for i in range(2, len(_series)):
            cur = _series[i]
            prev = _series[i-1] if i > 0 else cur
            # 如果 cur 只出现 1 次在前面 <=min_cash_days 个位置切回来
            lookback = _series[max(0, i-min_cash_days+1):i+1]
            _out.append(max(set(lookback), key=lookback.count))
        state_run = pd.Series(_out, index=regime_aligned.index)

    # 合成每日信号
    signal = pd.DataFrame(0.0, index=common_dates, columns=returns.columns)
    cash_pct_series = pd.Series(0.0, index=common_dates)

    for d in common_dates:
        reg = state_run.loc[d]
        factors = REGIME_FACTORS.get(reg, ["momentum"])
        cash_pct_series.loc[d] = REGIME_CASH.get(reg, 0.0)

        active_scores = []
        for fname in factors:
            if fname not in factor_panels:
                continue
            fp = factor_panels[fname]
            if d not in fp.index:
                continue
            fv = fp.loc[d].dropna()
            if len(fv) < 5:
                continue
            fv = (fv - fv.mean()) / (fv.std() + 1e-10)
            active_scores.append(fv)

        if len(active_scores) > 0:
            composite = pd.concat(active_scores, axis=1).mean(axis=1)
            sig_reindex = composite.reindex(signal.columns).fillna(0.0)
            signal.loc[d] = sig_reindex.values

    print(f"  [s1] Running backtest (top_n={top_n}, rebalance={rebalance_days}d)...")
    cfg = BacktestConfig(rebalance_days=rebalance_days, top_n=top_n)
    bt_result = vectorized_backtest(
        signal=signal,
        returns=returns.reindex(common_dates),
        cfg=cfg,
        strategy_name="Regime-Conditional 因子选择 ⭐",
        cash_pct=cash_pct_series,
        regime_labels=regime_aligned,
    )

    metrics = bt_result.metrics
    print(f"      Sharpe={metrics.get('sharpe_ratio', 0):.3f} "
          f"AnnRet={metrics.get('annual_return', 0):.3%} "
          f"MaxDD={metrics.get('max_drawdown', 0):.3%}")

    return {
        "strategy_name": "Regime-Conditional 因子选择 ⭐",
        "bt": bt_result,
        "signal": signal,
        "regime_labels": regime_aligned,
        "cash_pct": cash_pct_series,
        "forward_ret": returns,
    }
