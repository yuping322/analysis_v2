"""s2_dynamic_weights.py — AlphaForge 动态因子权重策略 ⭐

用户分析的"最该深挖方向②"——免费 IC 翻倍。

思路（来源 research_gap_analysis B 方向，论文级证据）：
- 静态等权 IC 2.43% → 动态 IR 加权 IC 4.40%（翻倍）
- 60 天滚动窗口算每个因子每日 IC → 转成 IR (IC_mean / IC_std)
- 因子权重正比于其滚动 IR：好因子权重大，差因子权重小（甚至为负做空）

策略选择 5 个跨家族稳定因子（也是第一梯队的子集）：
- residual_volatility （低波）
- momentum                    （动量）
- grossprofitability         （质量）
- liquidity_amihud          （流动性溢价）
- f_score                    （财务健康）

合成 = sum_i  ( IR_i × zscore_i(factor_i) )
回测同 s1。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified import FactorEval

from backtest import vectorized_backtest, BacktestConfig
from data_loader import (
    load_factor_panels,
    winsorize_cross_section,
    zscore_cross_section,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# 跨家族稳定因子
DYNAMIC_WEIGHT_FACTORS = [
    "residual_volatility",
    "momentum",
    "grossprofitability",
    "liquidity_amihud",
    "f_score",
]

IC_WINDOW = 60  # 滚动 IC 窗口
MIN_IC_DAYS = 30  # 最短历史窗口，避免冷启动


def run(
    factor_cache: FactorCache | None = None,
    start: str = "2024-01-01",
    end: str = "2025-12-31",
    top_n: int = 30,
    hold_days: int = 5,
    rebalance_days: int = 5,
) -> dict:
    print("  [s2] Loading factor panels...")
    avail = FactorCache().list_available(start, end)
    usable = [f for f in DYNAMIC_WEIGHT_FACTORS if f in avail]
    if not usable:
        return {"error": "No usable factors", "strategy_name": "s2_dynamic_weights"}

    factor_panels, returns = load_factor_panels(usable, start, end)
    common_dates = factor_panels[usable[0]].index.intersection(returns.index)

    print(f"  [s2] Loading {len(usable)} factors, {len(common_dates)} trading days")

    # 1. Z-score 标准化每个因子
    zscore_panels = {}
    for fname in usable:
        fp = factor_panels[fname].reindex(common_dates)
        # 反转 volatility / amihud（值越小越好）
        if fname in ("residual_volatility", "liquidity_amihud"):
            fp = -fp
        zscore_panels[fname] = zscore_cross_section(fp)

    # 2. 计算每个因子每日的 forward IC（T 日截面 IC vs T+1 截面 cross-sectional mean returns）
    # 用 FactorEval.ic() 一次性算出来
    evalu = FactorEval()
    ic_series_dict = {}
    for fname, fp_z in zscore_panels.items():
        fp_raw = factor_panels[fname].reindex(common_dates)
        if fname in ("residual_volatility", "liquidity_amihud"):
            fp_raw = -fp_raw
        ic = evalu.ic(fp_raw, returns.reindex(common_dates), method="rank", min_stocks=30)
        ic_series_dict[fname] = ic

    # 3. 滚动 IR：60 天 IC 均值 / 标准差
    ir_dicts = {}
    for fname, ic in ic_series_dict.items():
        ic_mean = ic.rolling(IC_WINDOW, min_periods=MIN_IC_DAYS).mean()
        ic_std = ic.rolling(IC_WINDOW, min_periods=MIN_IC_DAYS).std()
        ir = (ic_mean / ic_std.replace(0, np.nan)).fillna(0.0)
        ir_dicts[fname] = ir

    # 4. 每日按 IR 给因赋权，合成信号
    signal = pd.DataFrame(0.0, index=common_dates, columns=returns.columns)
    for d in common_dates:
        irs = [ir_dicts[fname].get(d, 0.0) for fname in usable]
        abs_ir_sum = sum(abs(x) for x in irs)
        if abs_ir_sum < 1e-6:
            continue
        # 归一化权重：sum(|w_i|) = 1
        weights = [x / abs_ir_sum for x in irs]

        composite = pd.Series(0.0, index=returns.columns)
        for w, fname in zip(weights, usable):
            z = zscore_panels[fname]
            if d not in z.index:
                continue
            row = z.loc[d]
            composite = composite.add(w * row.reindex(returns.columns).fillna(0.0), fill_value=0.0)
        signal.loc[d] = composite.values

    # 5. 回测
    print(f"  [s2] Backtest (top_n={top_n})...")
    cfg = BacktestConfig(rebalance_days=rebalance_days, top_n=top_n)
    bt_result = vectorized_backtest(
        signal=signal,
        returns=returns.reindex(common_dates),
        cfg=cfg,
        strategy_name="Dynamic Weight (AlphaForge) ⭐",
    )
    metrics = bt_result.metrics
    print(f"      Sharpe={metrics.get('sharpe_ratio', 0):.3f} "
          f"AnnRet={metrics.get('annual_return', 0):.3%} "
          f"MaxDD={metrics.get('max_drawdown', 0):.3%}")

    # 6. 因子最终权重（最后一个调仓日）
    final_weights = {}
    for fname in usable:
        ir = ir_dicts[fname]
        if len(ir) > 0:
            final_weights[fname] = float(ir.iloc[-1])

    return {
        "strategy_name": "Dynamic Weight (AlphaForge) ⭐",
        "bt": bt_result,
        "signal": signal,
        "factor_weights_at_end": final_weights,
        "ic_series": {f: ic_series_dict[f] for f in usable},
        "forward_ret": returns,
    }
