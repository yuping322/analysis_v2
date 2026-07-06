"""Hybrid strategies — prod_* + existing factor composites.

Discovered during 2026-07-06 production factor evaluation:
  H1: prod_* top-5 equal-weight (independent alpha, Sharpe 0.933)
  H2: prod_* top-5 + mom60 + reversal_1y (hybrid, Sharpe 1.662)

Prod_* factors must be cached before these strategies can run:
  uv run python3 scripts/compute_prod_factors.py
"""

from __future__ import annotations

from analysis_v2.strategies.config import StrategyMeta
from analysis_v2.strategies.production import PRODUCTION_STRATEGIES


def _register(meta: StrategyMeta) -> None:
    PRODUCTION_STRATEGIES[meta.name] = meta


# ── Factor lists ───────────────────────────────────────────────────────────

_H1_WEIGHTS = {
    "prod_amt_std": 1 / 5,
    "prod_pv_anomaly_std": 1 / 5,
    "prod_indneut_ret_amt_std": 1 / 5,
    "prod_vwap_vol_combo": 1 / 5,
    "prod_intraday_ret_std": 1 / 5,
}
_H1_FACTORS = list(_H1_WEIGHTS.keys())

_H1_DESC = (
    "Prod* top-5 因子等权组合（独立 alpha 源）。\n\n"
    "因子:\n"
    "  prod_amt_std (IC=+0.120, IR=0.787) — 成交额10日Std\n"
    "  prod_pv_anomaly_std (IC=+0.107, IR=0.826) — 价量异动Std\n"
    "  prod_indneut_ret_amt_std (IC=+0.117, IR=0.727) — 收益×成交额Std\n"
    "  prod_vwap_vol_combo (IC=+0.116, IR=0.648) — VWAP+成交量Zscore\n"
    "  prod_intraday_ret_std (IC=+0.086, IR=0.495) — 日内振幅Std\n\n"
    "覆盖: 843 交易日 × 5670 只股票 (2023-01 ~ 2026-07)\n"
    "组合IC: ~0.08-0.09, 与现有动量因子相关 -0.32 ~ -0.13\n\n"
    "回测 (2023-01 ~ 2026-07, Top-30, 20d 调仓):\n"
    "  夏普比=0.933, 年化=24.72%, 最大回撤=-38.97%"
)

_H2_WEIGHTS = {
    "prod_amt_std": 1 / 7,
    "prod_pv_anomaly_std": 1 / 7,
    "prod_indneut_ret_amt_std": 1 / 7,
    "prod_vwap_vol_combo": 1 / 7,
    "prod_intraday_ret_std": 1 / 7,
    "mom60": 1 / 7,
    "reversal_1y": 1 / 7,
}
_H2_FACTORS = list(_H2_WEIGHTS.keys())

_H2_DESC = (
    "Hybrid 复合策略: prod_* top-5 + mom60 + reversal_1y。\n\n"
    "短周期量价（prod_*）与长周期动量（mom60/reversal_1y）互补组合。\n"
    "prod_* 系列因子与 mom60 的截面相关性仅 -0.32（中度负相关），\n"
    "提供了与纯动量策略不同的预测信号。\n\n"
    "回测 (2023-01 ~ 2026-07, Top-30, 20d 调仓):\n"
    "  夏普比=1.662, 年化=44.84%, 最大回撤=-25.07%\n\n"
    "注意: mom60 和 reversal_1y 仅覆盖 2026 年部分数据，\n"
    "全周期回测假设其覆盖 2023-2026 全区间。"
)


# ── Register ───────────────────────────────────────────────────────────────

_register(
    StrategyMeta(
        name="H1_ProdTop5",
        display="H1 Prod*Top5 独立alpha",
        group="hybrid",
        weights=_H1_WEIGHTS,
        description=_H1_DESC,
        factors_needed=_H1_FACTORS,
        holding_periods=["5d", "10d", "20d"],
    )
)

_register(
    StrategyMeta(
        name="H2_ProdTop5_Mom60_Rev1y",
        display="H2 混合: Prod*Top5+mom60+rev1y",
        group="hybrid",
        weights=_H2_WEIGHTS,
        description=_H2_DESC,
        factors_needed=_H2_FACTORS,
        holding_periods=["5d", "10d", "20d"],
    )
)
