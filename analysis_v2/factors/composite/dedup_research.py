"""Dedup Research 策略因子组 — 因子列表和等权权重。

所有因子（rsi_14, willr14, talib_rsi_21, yoy_* 等）已在 FactorRegistry 注册，
本文件只做列表声明，供 StrategyMeta / strategy_compose 使用。

回测绩效 (2018-01 ~ 2026-07, top-30, weekly rebalance, 8bp):
  A_RsiOsc_t07:  Sharpe 1.23  AnnRet 44.3%  MDD -38.96%
  C_RsiGrowth:   Sharpe 0.89  AnnRet 21.3%  MDD -38.0%
  H_ML_Proxy:    Sharpe 0.83  AnnRet 18.4%  MDD -33.74%

来源: data_cache/temp/backtest/dedup_phase3_20260705_134102/report.md
"""

from __future__ import annotations

# ── 策略因子列表 ────────────────────────────────────────────

RSI_OSC_FACTORS: list[str] = [
    "rsi_14",
    "willr14",
    "talib_rsi_21",
    "aroon_down",
    "aroon_up_25",
]
GROWTH_FACTORS: list[str] = ["yoy_or_q", "yoy_roe", "yoy_bps"]
MOM_VOL_FACTORS: list[str] = [
    "mom5",
    "mom10",
    "mom20",
    "log_return_5",
    "volatility_20",
]
VOLUME_FACTORS: list[str] = [
    "volume_1m",
    "ln_volume_mean_1m",
    "turnover_mean_1m",
]
VOLATILITY_FACTORS: list[str] = ["var_95_20", "tvstd_20"]
TECHNICAL_FACTORS: list[str] = ["macdc", "mac10", "mac60", "boll_down"]
MOMENTUM_FACTORS_EXTRA: list[str] = [
    "mom60",
    "log_return_1",
    "momentum_acceleration",
]

# ── 组合策略因子列表 ──────────────────────────────────────────

A_FACTORS: list[str] = RSI_OSC_FACTORS
B_FACTORS: list[str] = GROWTH_FACTORS
C_FACTORS: list[str] = RSI_OSC_FACTORS + GROWTH_FACTORS
H_FACTORS: list[str] = (
    RSI_OSC_FACTORS
    + GROWTH_FACTORS
    + MOM_VOL_FACTORS
    + VOLUME_FACTORS
    + VOLATILITY_FACTORS
    + TECHNICAL_FACTORS
    + MOMENTUM_FACTORS_EXTRA
)

# ── 等权权重 ────────────────────────────────────────────


def _equal_weights(factors: list[str]) -> dict[str, float]:
    unique = list(dict.fromkeys(factors))
    return {f: 1.0 / len(unique) for f in unique}


A_WEIGHTS = _equal_weights(A_FACTORS)
B_WEIGHTS = _equal_weights(B_FACTORS)
C_WEIGHTS = _equal_weights(C_FACTORS)
H_WEIGHTS = _equal_weights(H_FACTORS)

__all__ = [
    "A_FACTORS",
    "A_WEIGHTS",
    "B_FACTORS",
    "B_WEIGHTS",
    "C_FACTORS",
    "C_WEIGHTS",
    "GROWTH_FACTORS",
    "GROWTH_FACTORS_T09",
    "H_FACTORS",
    "H_WEIGHTS",
    "ML_PROXY_FACTORS",
    "MOMENTUM_FACTORS_EXTRA",
    "MOM_VOL_FACTORS",
    "RSI_GROWTH_FACTORS",
    "RSI_OSC_FACTORS",
    "RSI_OSC_FACTORS_T07",
    "TECHNICAL_FACTORS",
    "VOLATILITY_FACTORS",
    "VOLUME_FACTORS",
    "EQUAL_WEIGHTS_MLProxy",
    "EQUAL_WEIGHTS_RsiGrowth",
    "EQUAL_WEIGHTS_RsiOsc",
]

# ── Backward-compat aliases (production_strategies.py still imports these) ──
EQUAL_WEIGHTS_RsiGrowth = C_WEIGHTS
EQUAL_WEIGHTS_RsiOsc = A_WEIGHTS
EQUAL_WEIGHTS_MLProxy = H_WEIGHTS
GROWTH_FACTORS_T09 = GROWTH_FACTORS
RSI_GROWTH_FACTORS = C_FACTORS
RSI_OSC_FACTORS_T07 = A_FACTORS
ML_PROXY_FACTORS = H_FACTORS
