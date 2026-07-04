"""QuantGPT — production strategy definitions ported from /Users/fengzhi/Downloads/git2/QuantGPT/production/.

These strategies were originally defined as alpha-expression-format portfolio configs
(portfolio_config*.json, concentrated_v*_config.json) in a separate codebase.
They have been ported to analysis_v2/ml as StrategyMeta entries for discovery,
backtesting, and evaluation within the analysis_v2 framework.

Expression Integration Notes
----------------------------
The original quantgpt expression functions can be mapped to analysis_v2 equivalents:

  quantgpt name       -> analysis_v2 equivalent
  -----------------------------------------------------
  ts_std(x, w)         ->  std(x, w)          (core.transform.safe_std)
  rank(x)              ->  rank(x)            (core.transform.safe_rank)
  zscore(x)            ->  zscore(x)          (core.transform.safe_zscore)
  negate(x)            ->  neg(x)             (core.transform.safe_negate)
  ts_mean(x, w)        ->  sma(x, w)          (core.transform.safe_sma)
  ts_sum(x, w)         ->  rsum(x, w)         (needs add -- rolling sum wrapper)
  ts_delta(x, w)       ->  delta(x, w)        (core.transform.safe_delta)
  ts_corr(x, y, w)     ->  corr(x, y, w)      (factors.expression.evaluator has _panel_ts_corr)
  decay_linear(x, w)   ->  decay_linear(x, w)  (factors.expression.evaluator has _panel_decay_linear)
  ts_rank(x, w)        ->  rolling_rank(x, w)  (needs add)
  indneutralize(x, g)  ->  group_neutralize(x, g) (factors.expression.panel_phase2.panel_group_neutralize)
  ts_av_diff(a, b)     ->  sma(a, b) - sma(a, b*2)  (composition)
  Vari(x, w)           ->  std(x, w)**2       (variance = std squared)
  adv{60}              ->  column: adv60 (60d avg daily volume)
"""

from __future__ import annotations

from typing import Dict

from analysis_v2.ml.platform.components.strategy.config import StrategyMeta


# -- Production Strategies --------------------------------------------------

PRODUCTION_STRATEGIES: Dict[str, StrategyMeta] = {}


def _register(meta: StrategyMeta) -> None:
    PRODUCTION_STRATEGIES[meta.name] = meta


# ============================================================================
# P1 -- CONCENTRATED V1/V2 (6 short-vol factors, equal-weight)
# ============================================================================

_P1_WEIGHTS = {
    "prod_amt_std":             1 / 6,  # 成交额Std
    "prod_pv_anomaly_std":      1 / 6,  # 价量异动Std
    "prod_vol_mean_decline":    1 / 6,  # 成交量均值下降
    "prod_close_rank_std":      1 / 6,  # 收盘价排名Std
    "prod_amp_vol_std":         1 / 6,  # 振幅成交额Std
    "prod_indneut_ret_amt_std": 1 / 6,  # IndNeut收益额Std
}

_P1_FACTORS = list(_P1_WEIGHTS.keys())

_P1_EXPRESSIONS = {
    "prod_amt_std":             "成交额Std: -1 * rank(ts_std(amount, 10))",
    "prod_pv_anomaly_std":      "价量异动Std: -1 * ts_std(negate(zscore(close/open-1)+zscore(close)), 15)",
    "prod_vol_mean_decline":    "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))",
    "prod_close_rank_std":      "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "prod_amp_vol_std":         "振幅成交额Std: -1 * ts_std(negate(zscore(volume)+zscore(close)), 13)",
    "prod_indneut_ret_amt_std": "IndNeut收益额Std: rank(indneutralize(-ts_std(ret*amount, 10), industry))",
}

_P1_DESC = (
    "CONCENTRATED V1/V2: 6 validated short-vol factors on CSI1000, "
    "top 20 equal-weight. OOS composite IC=0.043, LS Sharpe=1.92.\n"
    "Source: concentrated_strategy.py, concentrated_v1_config.json, concentrated_v2_config.json.\n\n"
    "Expressions:\n" +
    "\n".join(f"  {k}: {v}" for k, v in _P1_EXPRESSIONS.items()) +
    "\n\nRisk Management: stop_loss=-0.15, dd_cash_start=-0.08, dd_cash_peak=-0.15, "
    "max_cash=0.5, position_limit=20, max_single_weight=0.10. "
    "Rebalance: every 20 trading days, VWAP over first 30 min, slippage=0.2%/side."
)

_register(StrategyMeta(
    name="P1_ConcentratedV1",
    display="集中V1 (6短波因子等权)",
    group="production",
    weights=_P1_WEIGHTS,
    description=_P1_DESC,
    factors_needed=_P1_FACTORS,
    holding_periods=["5d", "10d", "20d"],
))

_register(StrategyMeta(
    name="P2_ConcentratedV2",
    display="集中V2 (6短波因子+风控)",
    group="production",
    weights=_P1_WEIGHTS,
    description=_P1_DESC + (
        "\n\nV2 extends V1 with: paper trading checklist (8 items), "
        "live_trading_criteria. Backtest: 22.6% ann, 0.76 Sharpe, -66% MDD."
    ),
    factors_needed=_P1_FACTORS,
    holding_periods=["5d", "10d", "20d"],
))


# ============================================================================
# P3 -- CONCENTRATED V3 (6 short-vol + 2 non-vol factors)
# ============================================================================

_P3_WEIGHTS = {
    "prod_amt_std":              0.14167,  # 成交额Std
    "prod_pv_anomaly_std":       0.14167,  # 价量异动Std
    "prod_vol_mean_decline":     0.14167,  # 成交量均值下降
    "prod_close_rank_std":       0.14167,  # 收盘价排名Std
    "prod_amp_vol_std":          0.14167,  # 振幅成交额Std
    "prod_indneut_ret_amt_std":  0.14167,  # IndNeut收益额Std
    "prod_reversal_5d":          0.07500,  # 反转事件_5d (non-vol)
    "prod_low_turnover_20d":     0.07500,  # 低换手率_20d (non-vol)
}

_P3_FACTORS = list(_P3_WEIGHTS.keys())

_P3_EXPRESSIONS = dict(_P1_EXPRESSIONS)
_P3_EXPRESSIONS.update({
    "prod_reversal_5d":      "反转事件_5d: rank(-1 * ts_sum(returns, 5))",
    "prod_low_turnover_20d": "低换手率_20d: rank(-1 * ts_mean(volume / adv20, 20))",
})

_P3_DESC = (
    "CONCENTRATED V3: 8 factors (6 short-vol + 2 non-vol) on CSI1000, "
    "top 20 equal-weight. Non-vol diversification: 反转事件_5d IC=0.064, "
    "低换手率_20d IC=0.036.\n"
    "Source: concentrated_v3_config.json.\n\n"
    "Expressions:\n" +
    "\n".join(f"  {k}: {v}" for k, v in _P3_EXPRESSIONS.items())
)

_register(StrategyMeta(
    name="P3_ConcentratedV3",
    display="集中V3 (6短波+2非短波因子)",
    group="production",
    weights=_P3_WEIGHTS,
    description=_P3_DESC,
    factors_needed=_P3_FACTORS,
    holding_periods=["5d", "10d", "20d"],
))


# ============================================================================
# P4 -- BEST_V5 (24 factors, mixed weight 0.04/0.06)
# ============================================================================

_P4_WEIGHTS = {
    "prod_amt_std":                 0.04,
    "prod_pv_anomaly_std":          0.04,
    "prod_vol_mean_decline":        0.04,
    "prod_close_rank_std":          0.04,
    "prod_vwap_price_std":          0.04,
    "prod_pv_neg_corr_10d":         0.04,
    "prod_amp_vol_std":             0.04,
    "prod_delta_pv_neg_corr":       0.04,
    "prod_indneut_ret_amt_std":     0.04,
    "prod_close_std":               0.04,
    "prod_ret_amt_std":             0.04,
    "prod_intraday_ret_std":        0.04,
    "prod_rel_volume_momentum":     0.04,
    "prod_vwap_deviation_decay":    0.04,
    "prod_low_close_var":           0.04,
    "prod_low_volume_var":          0.04,
    "prod_volume_amplitude":        0.04,
    "prod_ret_vol_combo":           0.04,
    "prod_vwap_vol_combo":          0.04,
    "prod_indneut_pv_neg_corr":     0.04,
    "prod_indneut_price_momentum":  0.04,
    "prod_indneut_ret_vol":         0.04,
    "prod_vol_exchange_ratio":      0.06,
    "prod_fund_flow_corr":          0.06,
}

_P4_FACTORS = list(_P4_WEIGHTS.keys())

_P4_EXPRESSIONS = {
    "prod_amt_std":                "成交额Std: -1 * rank(ts_std(amount, 10))",
    "prod_pv_anomaly_std":         "价量异动Std: -1 * ts_std(negate(zscore(close/open-1)+zscore(close)), 15)",
    "prod_vol_mean_decline":       "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))",
    "prod_close_rank_std":         "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "prod_vwap_price_std":         "VWAP价Std: -1 * ts_std(rank(vwap*close), 15)",
    "prod_pv_neg_corr_10d":        "价量负相关10d: rank(negate(ts_corr(close, volume, 10)))",
    "prod_amp_vol_std":            "振幅成交额Std: -1 * ts_std(negate(zscore(volume)+zscore(close)), 13)",
    "prod_delta_pv_neg_corr":      "Delta价量负相关: rank(negate(ts_corr(ts_delta(close,5), ts_delta(volume,5), 15)))",
    "prod_indneut_ret_amt_std":    "IndNeut收益额Std: rank(indneutralize(-ts_std(ret*amount,10), industry))",
    "prod_close_std":              "收盘价Std: -1 * rank(ts_std(close, 15))",
    "prod_ret_amt_std":            "收益额Std: -1 * rank(ts_std(ret*amount, 10))",
    "prod_intraday_ret_std":       "日内收益Std: -1 * rank(ts_std(close/open-1, 15))",
    "prod_rel_volume_momentum":    "相对成交额动量: rank(decay_linear(amount/ts_mean(amount,20), 5))",
    "prod_vwap_deviation_decay":   "VWAP偏离衰减: rank(-1 * decay_linear(close/vwap, 5))",
    "prod_low_close_var":          "低收盘价方差: rank(-1 * Vari(close, 20))",
    "prod_low_volume_var":         "低成交量方差: rank(-1 * Vari(volume, 20))",
    "prod_volume_amplitude":       "成交额振幅: -1 * ts_std(negate(zscore(amount)+zscore(close)), 13)",
    "prod_ret_vol_combo":          "收益量组合波动: -1 * ts_std(negate(zscore(ret)+zscore(volume)), 10)",
    "prod_vwap_vol_combo":         "VWAP量组合波动: -1 * ts_std(negate(zscore(vwap)+zscore(volume)), 13)",
    "prod_indneut_pv_neg_corr":    "IndNeut价量负相关: rank(indneutralize(negate(ts_corr(close,volume,10)), industry))",
    "prod_indneut_price_momentum": "IndNeut价格动量: rank(indneutralize(ts_delta(close,20), industry))",
    "prod_indneut_ret_vol":        "IndNeut收益波动: rank(indneutralize(-ts_std(ret,10), industry))",
    "prod_vol_exchange_ratio":     "量换比率: rank(amount / ts_std(volume, 20))",
    "prod_fund_flow_corr":         "资金流相关性: rank(ts_corr(close, amount, 60))",
}

_P4_DESC = (
    "BEST_V5: 24 factors (12 V4 core + 4 single-instance + 3 zscore + 3 indneut + 2 h=60). "
    "22 factors horizon=5 (weight 0.04), 2 factors horizon=60 (weight 0.06). "
    "Pool=csi1000.\n"
    "Source: portfolio_config.json (BEST_V5).\n\n"
    "Expressions:\n" +
    "\n".join(f"  {k}: {v}" for k, v in _P4_EXPRESSIONS.items())
)

_register(StrategyMeta(
    name="P4_BestV5",
    display="最佳V5 (24因子混合权重)",
    group="production",
    weights=_P4_WEIGHTS,
    description=_P4_DESC,
    factors_needed=_P4_FACTORS,
    holding_periods=["5d", "20d"],
))


# ============================================================================
# P5 -- CLEAN_V1 (10 diversified factors from BEST_V5 dedup)
# ============================================================================

_P5_WEIGHTS = {
    "prod_amt_std":                 0.10,
    "prod_ret_vol_combo":           0.10,
    "prod_pv_neg_corr_10d":         0.10,
    "prod_close_rank_std":          0.10,
    "prod_indneut_ret_vol":         0.10,
    "prod_low_volume_var":          0.10,
    "prod_vol_mean_decline":        0.10,
    "prod_indneut_price_momentum":  0.10,
    "prod_rel_volume_momentum":     0.10,
    "prod_fund_flow_corr":          0.10,
}

_P5_FACTORS = list(_P5_WEIGHTS.keys())

_P5_EXPRESSIONS = {
    "prod_amt_std":                "成交额Std: -1 * rank(ts_std(amount, 10))",
    "prod_ret_vol_combo":          "收益量组合波动: -1 * ts_std(negate(zscore(ret)+zscore(volume)), 10)",
    "prod_pv_neg_corr_10d":        "价量负相关10d: rank(negate(ts_corr(close, volume, 10)))",
    "prod_close_rank_std":         "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "prod_indneut_ret_vol":        "IndNeut收益波动: rank(indneutralize(-ts_std(ret,10), industry))",
    "prod_low_volume_var":         "低成交量方差: rank(-1 * Vari(volume, 20))",
    "prod_vol_mean_decline":       "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))",
    "prod_indneut_price_momentum": "IndNeut价格动量: -1 * rank(indneutralize(ts_delta(close,20), industry))",
    "prod_rel_volume_momentum":    "相对成交额动量: -1 * rank(decay_linear(amount/ts_mean(amount,20), 5))",
    "prod_fund_flow_corr":         "资金流相关性: -1 * rank(ts_corr(close, amount, 60))",
}

_P5_DESC = (
    "CLEAN_V1: 10 diversified factors from BEST_V5 deduplication (dropped 14 redundant/zero-IC "
    "factors, flipped 3 negative-IC factors). Equal weight 0.10. "
    "Pool=csi1000, horizon=5.\n"
    "Source: portfolio_config_clean.json.\n\n"
    "Expressions:\n" +
    "\n".join(f"  {k}: {v}" for k, v in _P5_EXPRESSIONS.items())
)

_register(StrategyMeta(
    name="P5_CleanV1",
    display="精简V1 (10去冗余因子等权)",
    group="production",
    weights=_P5_WEIGHTS,
    description=_P5_DESC,
    factors_needed=_P5_FACTORS,
    holding_periods=["5d", "10d", "20d"],
))


# ============================================================================
# ============================================================================
# ============================================================================
# P6 -- SECOND SALARY V1 (4 stable factors, 2% take-profit)
# ============================================================================

_P6_WEIGHTS = {
    "prod_low_close_var":      0.30,
    "prod_low_volume_var":     0.25,
    "prod_low_turnover_20d":   0.25,
    "prod_close_rank_std":     0.20,
}

_P6_FACTORS = list(_P6_WEIGHTS.keys())

_P6_EXPRESSIONS = {
    "prod_low_close_var":      "\u4f4e\u6536\u76d8\u4ef7\u65b9\u5dee: rank(-1 * Vari(close, 20))",
    "prod_low_volume_var":     "\u4f4e\u6210\u4ea4\u91cf\u65b9\u5dee: rank(-1 * Vari(volume, 20))",
    "prod_low_turnover_20d":   "\u4f4e\u6362\u624b\u7387_20d: rank(-1 * ts_mean(volume / adv20, 20))",
    "prod_close_rank_std":     "\u6536\u76d8\u4ef7\u6392\u540dStd: -1 * rank(ts_std(rank(close), 15))",
}

_P6_DESC = (
    "SECOND SALARY V1: months when you expect positive returns. "
    "4 stable factors on CSI1000, top-30 equal-weight. "
    "No stop-loss \u2014 buy the dip like DCA. "
    "2% take-profit \u2014 lock in gains automatically.\n"
    "Source: second_salary_config.json, run_second_salary.py.\n\n"
    "Expressions:\n" +
    "\n".join(f"  {k}: {v}" for k, v in _P6_EXPRESSIONS.items()) +
    "\n\nRisk Management: stop_loss=null, take_profit=0.02, dd_cash_start=-0.12, "
    "dd_cash_peak=-0.20, max_cash=0.30, position_limit=30, max_single_weight=0.05. "
    "Rebalance: every 20 trading days. Pool=csi1000."
)

_register(StrategyMeta(
    name="P6_SecondSalaryV1",
    display="\u7b2c\u4e8c\u5de5\u8d44V1 (4\u7a33\u5b9a\u56e0\u5b50+2%\u6b62\u76c8)",
    group="production",
    weights=_P6_WEIGHTS,
    description=_P6_DESC,
    factors_needed=_P6_FACTORS,
    holding_periods=["20d"],
))






# ============================================================================
# C1 -- VOLUME FILTER CHAMPION (volume-only, no factors needed)
# ============================================================================

_C1_DESC = (
    "VOLUME FILTER CHAMPION: Regime-adaptive volume filter strategy.\n"
    "Uses NO factors - filters universe by volume percentile based on market regime.\n"
    "Validated OOS 2018-2024: 37/37 walk-forward windows with positive excess.\n"
    "Sharpe=1.365 (2025-2026), Excess vs EW=+11.00%.\n\n"
    "Architecture:\n"
    "  Layer 1: Price filter (min 2 CNY, ST-excluded)\n"
    "  Layer 2: Regime-adaptive volume filter (bull 5% / normal 15% / bear 40%)\n"
    "  Layer 3: 20d rebalance, equal-weight, cost-aware (0.40% round-trip)\n\n"
    "Structural alpha root cause: low-volume A-shares are disproportionately\n"
    "shell companies, name-lending stocks, and zombie structures.\n"
    "Source: analysis_v2/output/strategy/best/"
)

_register(StrategyMeta(
    name="C1_VolumeFilter",
    display="成交量过滤择时 (Champion)",
    group="production",
    weights={},
    description=_C1_DESC,
    factors_needed=[],
    holding_periods=["20d"],
))


def get_production_strategies() -> Dict[str, StrategyMeta]:
    """Get all production strategies (alias of PRODUCTION_STRATEGIES)."""
    return dict(PRODUCTION_STRATEGIES)


def get_production_factor_expressions() -> Dict[str, str]:
    """Get the QuantGPT alpha expressions for all production factors.

    Returns mapping of internal factor name -> expression string.
    """
    all_exprs: Dict[str, str] = {}
    for block in [_P1_EXPRESSIONS, _P3_EXPRESSIONS, _P4_EXPRESSIONS, _P5_EXPRESSIONS, _P6_EXPRESSIONS]:
        all_exprs.update(block)
    return dict(sorted(all_exprs.items()))


__all__ = [
    "PRODUCTION_STRATEGIES",
    "get_production_factor_expressions",
    "get_production_strategies",
]
