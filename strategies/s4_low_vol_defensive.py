"""s4_low_vol_defensive.py — 低波 + 反转 + 动量 跨家族防御策略

用户分析第二梯队——防御底仓 + 跨市场家族。

策略：用低波和长期反转做底仓，加入动量择时。
- residual_volatility（低波核心，regime-stable）
- beta（低 Beta）
- reversal_1y（长期反转，DeBondt-Thaler）
- reversal_2y（长期反转）
- momentum（趋势修正）
- 当市场状态：LOW_VOL→全仓 RISK_OFF→全部空仓
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

from backtest import vectorized_backtest, BacktestConfig
from data_loader import (
    load_factor_panels,
    load_full_universe,
    compute_market_regime,
    zscore_cross_section,
)

warnings.filterwarnings("ignore", category=FutureWarning)

DEFENSIVE_FACTORS = [
    "residual_volatility",
    "beta",
    "reversal_1y",
    "reversal_2y",
    "momentum",
    "beta_raw",
    "mom_1y",
    "reverse_1m",
]


def run(
    factor_cache: FactorCache | None = None,
    start: str = "2024-01-01",
    end: str = "2025-12-31",
    top_n: int = 30,
    hold_days: int = 5,
    rebalance_days: int = 5,
) -> dict:
    print("  [s4] Loading factor panels...")
    avail = set(FactorCache().list_available(start, end))
    usable = [f for f in DEFENSIVE_FACTORS if f in avail]
    if not usable:
        return {"error": f"No usable defensive factors", "strategy_name": "s4_low_vol_defensive"}
    print(f"  [s4] Using: {usable}")

    factor_panels, returns = load_factor_panels(usable, start, end)
    common_dates = factor_panels[usable[0]].index.intersection(returns.index)

    # Load market regime for risk-off
    print("  [s4] Computing market regime for risk-off control...")
    panels = load_full_universe(start, end, columns=["close"])
    regime_labels = compute_market_regime(panels["close"]).reindex(common_dates).ffill().fillna("sideways")

    # Signal: equally-weighted z-scores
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
            # 反转 volatility & beta & reversal（值越小越好）
            # momentum 不反转
            if fname in ("residual_volatility", "beta", "beta_raw"):
                fv = -fv
            if fname in ("reversal_1y", "reversal_2y", "reverse_1m"):
                fv = -fv  # 反转因子：跌得多（值小）的多头
            # z-score
            fv = (fv - fv.mean()) / (fv.std() + 1e-10)
            scores.append(fv)

        if len(scores) == 0:
            continue
        composite = pd.concat(scores, axis=1).mean(axis=1)
        sig_reindex = composite.reindex(returns.columns).fillna(0.0)
        signal.loc[d] = sig_reindex.values

    # Risk-off cash control: bear & high_vol 模式下减仓
    cash_pct = pd.Series(0.0, index=common_dates)
    for d in common_dates:
        reg = regime_labels.loc[d]
        if reg == "bear":
            cash_pct.loc[d] = 0.50  # 熊市 50% 现金
        elif reg == "high_vol":
            cash_pct.loc[d] = 0.40
        elif reg == "sideways":
            cash_pct.loc[d] = 0.0
        else:  # bull
            cash_pct.loc[d] = 0.0

    print(f"  [s4] Backtest with regime-based cash control...")
    cfg = BacktestConfig(rebalance_days=rebalance_days, top_n=top_n)
    bt_result = vectorized_backtest(
        signal=signal,
        returns=returns.reindex(common_dates),
        cfg=cfg,
        strategy_name="Low-Vol Defensive",
        cash_pct=cash_pct,
        regime_labels=regime_labels,
    )

    metrics = bt_result.metrics
    print(f"      Sharpe={metrics.get('sharpe_ratio', 0):.3f} "
          f"AnnRet={metrics.get('annual_return', 0):.3%} "
          f"MaxDD={metrics.get('max_drawdown', 0):.3%}")
    return {
        "strategy_name": "Low-Vol Defensive",
        "bt": bt_result,
        "signal": signal,
        "cash_pct": cash_pct,
        "regime_labels": regime_labels,
        "forward_ret": returns,
    }
