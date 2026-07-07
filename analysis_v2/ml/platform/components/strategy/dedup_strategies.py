"""Dedup Research 策略注册 — 三类去重策略的 StrategyMeta 定义。

来源: data_cache/temp/backtest/dedup_phase3_20260705_134102/report.md
工作流: Phase 1 IC 去重 → Phase 2 单类别回测 → Phase 3 跨类别比较

依赖: analysis_v2.factors.composite.dedup_research（因子列表和权重）
"""

from __future__ import annotations

from analysis_v2.factors.composite.dedup_research import (
    GROWTH_FACTORS_T09,
    RSI_GROWTH_FACTORS,
    RSI_OSC_FACTORS_T07,
    EQUAL_WEIGHTS_MLProxy,
    EQUAL_WEIGHTS_RsiGrowth,
    EQUAL_WEIGHTS_RsiOsc,
)
from analysis_v2.ml.platform.components.strategy.config import StrategyMeta

DEDUP_STRATEGIES: dict[str, StrategyMeta] = {}

# ── 5 个单类 RSI/Osc 因子等权组合 ──

_DESC_A = (
    "Dedup Research Phase 3 Best — RSI/Osc 类内 IC 去重阈值 0.7, "
    "5 个保留震荡指标因子等权组合.\n\n"
    "因子: rsi_14, willr14, talib_rsi_21, aroon_down, aroon_up_25\n\n"
    "回测 (2018-01 ~ 2026-07, top-30 long-only, weekly rebalance, 8bp/leg):\n"
    "  AnnRet: 44.3%  Sharpe: 1.23  MDD: -38.96%  Vol: 34.72%\n"
    "  IC: 0.0102  IR: 1.58  LS Sharpe: 1.03\n\n"
    "特征: 高弹性回测之王. 靠高波动换收益, IC IR 仅 1.58 (噪声大).\n"
    "适合作为进攻仓位, 不适合作为底仓.\n"
    "Source: scripts/research/dedup_strategy_comparison.py, /tmp/dedup_phase3_v2.py"
)

DEDUP_STRATEGIES["A_RsiOsc_t07"] = StrategyMeta(
    name="A_RsiOsc_t07",
    display="RSI/Osc 综合 (t=0.7, 5 震荡因子, 高弹性)",
    group="dedup_research",
    weights=EQUAL_WEIGHTS_RsiOsc,
    description=_DESC_A,
    factors_needed=RSI_OSC_FACTORS_T07,
    holding_periods=["5d", "10d"],
)

_DESC_B = (
    "Dedup Research — 成长类 IC 去重阈值 0.9, 3 个 YoY 成长因子等权组合.\n\n"
    "因子: yoy_or_q, yoy_roe, yoy_bps\n\n"
    "回测 (2018-01 ~ 2026-07, top-30, weekly, 8bp/leg):\n"
    "  AnnRet: 18.76%  Sharpe: 0.807  MDD: -38.0%\n"
    "  IC: 0.0048  IR: 3.39  LS Sharpe: 1.63\n\n"
    "特征: 纯基本面成长, IR 较高 (3.39) 信号稳定, 适合作为底仓.\n"
    "Source: scripts/research/dedup_strategy_comparison.py"
)

DEDUP_STRATEGIES["B_Growth_t09"] = StrategyMeta(
    name="B_Growth_t09",
    display="成长综合 (t=0.9, 3 YoY 因子)",
    group="dedup_research",
    weights={f: 1.0 / len(GROWTH_FACTORS_T09) for f in GROWTH_FACTORS_T09},
    description=_DESC_B,
    factors_needed=GROWTH_FACTORS_T09,
    holding_periods=["10d", "20d"],
)

_DESC_C = (
    "Dedup Research 最佳折衷 — RSI/Osc (5 因子) + 成长 (3 因子) "
    "合并为 8 因子等权组合.\n\n"
    "因子: rsi_14, willr14, talib_rsi_21, aroon_down, aroon_up_25, "
    "yoy_or_q, yoy_roe, yoy_bps\n\n"
    "回测 (2018-01 ~ 2026-07, top-30, weekly, 8bp/leg):\n"
    "  AnnRet: 21.33%  Sharpe: 0.893  MDD: -38.0%  Vol: 25.26%\n"
    "  IC: 0.0057  IR: 3.94  LS Sharpe: 1.82\n\n"
    "特征: IC 信号最稳定 (IR 3.94), Sharpe 优于 P1 集中 V1 (0.847).\n"
    "技术面 (RSI/Osc) + 基本面 (YoY 成长) 双引擎互补, 适合核心持仓.\n"
    "Source: scripts/research/dedup_strategy_comparison.py, /tmp/dedup_phase3_v2.py"
)

DEDUP_STRATEGIES["C_RsiGrowth"] = StrategyMeta(
    name="C_RsiGrowth",
    display="RSI + 成长双引擎 (8 因子, 最佳折衷)",
    group="dedup_research",
    weights=EQUAL_WEIGHTS_RsiGrowth,
    description=_DESC_C,
    factors_needed=RSI_GROWTH_FACTORS,
    holding_periods=["10d", "20d"],
)

_DESC_H = (
    "Dedup Research — ML v3 Ridge 策略的简化代理, "
    "7 个类别全部去重选择 (~25 去重后因子) 等权组合.\n\n"
    "因子: rsi_14, willr14, talib_rsi_21, aroon_down, aroon_up_25, "
    "yoy_or_q, yoy_roe, yoy_bps, mom5, mom10, mom20, log_return_5, "
    "volatility_20, volume_1m, ln_volume_mean_1m, turnover_mean_1m, "
    "var_95_20, tvstd_20, macdc, mac10, mac60, boll_down, "
    "mom60, log_return_1, momentum_acceleration\n\n"
    "回测 (2018-01 ~ 2026-07, top-30, weekly, 8bp/leg):\n"
    "  AnnRet: 18.4%  Sharpe: 0.834  MDD: -33.74%  Vol: 23.61%\n"
    "  IC: 0.0059  IR: 3.28  LS Sharpe: 1.16\n\n"
    "特征: 广撒网式多因子组合, Sharpe 接近 P4 最佳 V5 (0.811),\n"
    "MDD 全表最佳 (-33.74%), 适合作为低波动底仓参考.\n"
    "Source: scripts/research/dedup_strategy_comparison.py, /tmp/dedup_phase3_v2.py"
)

DEDUP_STRATEGIES["H_ML_Proxy"] = StrategyMeta(
    name="H_ML_Proxy",
    display="ML v3 代理 (全类别 ~28 因子, 低 MDD)",
    group="dedup_research",
    weights=EQUAL_WEIGHTS_MLProxy,
    description=_DESC_H,
    factors_needed=list(EQUAL_WEIGHTS_MLProxy.keys()),
    holding_periods=["10d", "20d"],
)

__all__ = ["DEDUP_STRATEGIES"]
