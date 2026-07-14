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

from analysis_v2.backtesting.risk_stop_loss import StopLossConfig
from analysis_v2.ml.platform.components.strategy.config import StrategyMeta

# stop_loss configs translated from each strategy's description block
# (`Risk Management: stop_loss=...`); keyed by strategy name.
_STOP_LOSS_BY_NAME: dict[str, StopLossConfig] = {
    "P1_ConcentratedV1": StopLossConfig(position_stop_loss_pct=0.15, portfolio_max_drawdown_pct=0.15),
    "P2_ConcentratedV2": StopLossConfig(position_stop_loss_pct=0.15, portfolio_max_drawdown_pct=0.15),
    "P3_ConcentratedV3": StopLossConfig(position_stop_loss_pct=0.15, portfolio_max_drawdown_pct=0.15),
    "P4_BestV5": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "P5_CleanV1": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "P6_SecondSalaryV1": StopLossConfig(position_stop_loss_pct=0.15, portfolio_max_drawdown_pct=0.20),
    "P6v2_V5RiskControl": StopLossConfig(position_stop_loss_pct=0.08, portfolio_max_drawdown_pct=0.30),
    "P7_SizePremium": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "P10_QualityValue": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.20),
    "P11_DividendLowVol": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "P12_GrowthDefenseOpt": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.20),
    "P14_IntGrowthV1": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.20),
    "P14a_IntGrowthV1_LowFreq": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.20),
    "P14b_IntGrowthV1_Trend": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.20),
    "C1_VolumeFilter": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "C2_EnhancedRegime": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "C3_VFFactor": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "C4_RegimeFactor": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "C5_RegimeAlphaForge": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "C6_CompositeAlpha": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "C7_RegimeAdaptiveAlpha": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "C7_Adaptive": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
    "C7_Adaptive_IC": StopLossConfig(position_stop_loss_pct=0.10, portfolio_max_drawdown_pct=0.15),
}


# -- Production Strategies --------------------------------------------------

PRODUCTION_STRATEGIES: dict[str, StrategyMeta] = {}


def _register(meta: StrategyMeta) -> None:
    PRODUCTION_STRATEGIES[meta.name] = meta


# ============================================================================
# P1 -- CONCENTRATED V1/V2 (6 short-vol factors, equal-weight)
# ============================================================================

_P1_WEIGHTS = {
    "prod_amt_std": 1 / 6,  # 成交额Std
    "prod_pv_anomaly_std": 1 / 6,  # 价量异动Std
    "prod_vol_mean_decline": 1 / 6,  # 成交量均值下降
    "prod_close_rank_std": 1 / 6,  # 收盘价排名Std
    "prod_amp_vol_std": 1 / 6,  # 振幅成交额Std
    "prod_indneut_ret_amt_std": 1 / 6,  # IndNeut收益额Std
}

_P1_FACTORS = list(_P1_WEIGHTS.keys())

_P1_EXPRESSIONS = {
    "prod_amt_std": "成交额Std: -1 * rank(ts_std(amount, 10))",
    "prod_pv_anomaly_std": "价量异动Std: -1 * ts_std(negate(zscore(close/open-1)+zscore(close)), 15)",
    "prod_vol_mean_decline": "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))",
    "prod_close_rank_std": "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "prod_amp_vol_std": "振幅成交额Std: -1 * ts_std(negate(zscore(volume)+zscore(close)), 13)",
    "prod_indneut_ret_amt_std": "IndNeut收益额Std: rank(indneutralize(-ts_std(ret*amount, 10), industry))",
}

_P1_DESC = (
    "CONCENTRATED V1/V2: 6 validated short-vol factors on CSI1000, "
    "top 20 equal-weight. OOS composite IC=0.043, LS Sharpe=1.92.\n"
    "Source: concentrated_strategy.py, concentrated_v1_config.json, concentrated_v2_config.json.\n\n"
    "Expressions:\n"
    + "\n".join(f"  {k}: {v}" for k, v in _P1_EXPRESSIONS.items())
    + "\n\nRisk Management: stop_loss=-0.15, dd_cash_start=-0.08, dd_cash_peak=-0.15, "
    "max_cash=0.5, position_limit=20, max_single_weight=0.10. "
    "Rebalance: every 20 trading days, VWAP over first 30 min, slippage=0.2%/side."
)

_register(
    StrategyMeta(
        name="P1_ConcentratedV1",
        display="集中V1 (6短波因子等权)",
        group="production",
        weights=_P1_WEIGHTS,
        description=_P1_DESC,
        factors_needed=_P1_FACTORS,
        holding_periods=["5d", "10d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P1_ConcentratedV1"],
    )
)


_register(
    StrategyMeta(
        name="P2_ConcentratedV2",
        display="集中V2 (6短波因子+风控)",
        group="production",
        weights=_P1_WEIGHTS,
        description=_P1_DESC
        + (
            "\n\nV2 extends V1 with: paper trading checklist (8 items), "
            "live_trading_criteria. Backtest: 22.6% ann, 0.76 Sharpe, -66% MDD."
        ),
        factors_needed=_P1_FACTORS,
        holding_periods=["5d", "10d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P2_ConcentratedV2"],
    )
)


# ============================================================================
# P3 -- CONCENTRATED V3 (6 short-vol + 2 non-vol factors)
# ============================================================================

_P3_WEIGHTS = {
    "prod_amt_std": 0.14167,  # 成交额Std
    "prod_pv_anomaly_std": 0.14167,  # 价量异动Std
    "prod_vol_mean_decline": 0.14167,  # 成交量均值下降
    "prod_close_rank_std": 0.14167,  # 收盘价排名Std
    "prod_amp_vol_std": 0.14167,  # 振幅成交额Std
    "prod_indneut_ret_amt_std": 0.14167,  # IndNeut收益额Std
    "prod_reversal_5d": 0.07500,  # 反转事件_5d (non-vol)
    "prod_low_turnover_20d": 0.07500,  # 低换手率_20d (non-vol)
}

_P3_FACTORS = list(_P3_WEIGHTS.keys())

_P3_EXPRESSIONS = dict(_P1_EXPRESSIONS)
_P3_EXPRESSIONS.update(
    {
        "prod_reversal_5d": "反转事件_5d: rank(-1 * ts_sum(returns, 5))",
        "prod_low_turnover_20d": "低换手率_20d: rank(-1 * ts_mean(volume / adv20, 20))",
    }
)

_P3_DESC = (
    "CONCENTRATED V3: 8 factors (6 short-vol + 2 non-vol) on CSI1000, "
    "top 20 equal-weight. Non-vol diversification: 反转事件_5d IC=0.064, "
    "低换手率_20d IC=0.036.\n"
    "Source: concentrated_v3_config.json.\n\n"
    "Expressions:\n" + "\n".join(f"  {k}: {v}" for k, v in _P3_EXPRESSIONS.items())
)

_register(
    StrategyMeta(
        name="P3_ConcentratedV3",
        display="集中V3 (6短波+2非短波因子)",
        group="production",
        weights=_P3_WEIGHTS,
        description=_P3_DESC,
        factors_needed=_P3_FACTORS,
        holding_periods=["5d", "10d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P3_ConcentratedV3"],
    )
)


# ============================================================================
# P4 -- BEST_V5 (24 factors, mixed weight 0.04/0.06)
# ============================================================================

_P4_WEIGHTS = {
    "prod_amt_std": 0.04,
    "prod_pv_anomaly_std": 0.04,
    "prod_vol_mean_decline": 0.04,
    "prod_close_rank_std": 0.04,
    "prod_vwap_price_std": 0.04,
    "prod_pv_neg_corr_10d": 0.04,
    "prod_amp_vol_std": 0.04,
    "prod_delta_pv_neg_corr": 0.04,
    "prod_indneut_ret_amt_std": 0.04,
    "prod_close_std": 0.04,
    "prod_ret_amt_std": 0.04,
    "prod_intraday_ret_std": 0.04,
    "prod_rel_volume_momentum_pos": 0.04,
    "prod_vwap_deviation_decay": 0.04,
    "prod_low_close_var": 0.04,
    "prod_low_volume_var": 0.04,
    "prod_volume_amplitude": 0.04,
    "prod_ret_vol_combo": 0.04,
    "prod_vwap_vol_combo": 0.04,
    "prod_indneut_pv_neg_corr": 0.04,
    "prod_indneut_price_momentum_pos": 0.04,
    "prod_indneut_ret_vol": 0.04,
    "prod_vol_exchange_ratio": 0.06,
    "prod_fund_flow_corr_pos": 0.06,
}

_P4_FACTORS = list(_P4_WEIGHTS.keys())

_P4_EXPRESSIONS = {
    "prod_amt_std": "成交额Std: -1 * rank(ts_std(amount, 10))",
    "prod_pv_anomaly_std": "价量异动Std: -1 * ts_std(negate(zscore(close/open-1)+zscore(close)), 15)",
    "prod_vol_mean_decline": "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))",
    "prod_close_rank_std": "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "prod_vwap_price_std": "VWAP价Std: -1 * ts_std(rank(vwap*close), 15)",
    "prod_pv_neg_corr_10d": "价量负相关10d: rank(negate(ts_corr(close, volume, 10)))",
    "prod_amp_vol_std": "振幅成交额Std: -1 * ts_std(negate(zscore(volume)+zscore(close)), 13)",
    "prod_delta_pv_neg_corr": "Delta价量负相关: rank(negate(ts_corr(ts_delta(close,5), ts_delta(volume,5), 15)))",
    "prod_indneut_ret_amt_std": "IndNeut收益额Std: rank(indneutralize(-ts_std(ret*amount,10), industry))",
    "prod_close_std": "收盘价Std: -1 * rank(ts_std(close, 15))",
    "prod_ret_amt_std": "收益额Std: -1 * rank(ts_std(ret*amount, 10))",
    "prod_intraday_ret_std": "日内收益Std: -1 * rank(ts_std(close/open-1, 15))",
    "prod_rel_volume_momentum_pos": "相对成交额动量: rank(decay_linear(amount/ts_mean(amount,20), 5))",
    "prod_vwap_deviation_decay": "VWAP偏离衰减: rank(-1 * decay_linear(close/vwap, 5))",
    "prod_low_close_var": "低收盘价方差: rank(-1 * Vari(close, 20))",
    "prod_low_volume_var": "低成交量方差: rank(-1 * Vari(volume, 20))",
    "prod_volume_amplitude": "成交额振幅: -1 * ts_std(negate(zscore(amount)+zscore(close)), 13)",
    "prod_ret_vol_combo": "收益量组合波动: -1 * ts_std(negate(zscore(ret)+zscore(volume)), 10)",
    "prod_vwap_vol_combo": "VWAP量组合波动: -1 * ts_std(negate(zscore(vwap)+zscore(volume)), 13)",
    "prod_indneut_pv_neg_corr": "IndNeut价量负相关: rank(indneutralize(negate(ts_corr(close,volume,10)), industry))",
    "prod_indneut_price_momentum_pos": "IndNeut价格动量: rank(indneutralize(ts_delta(close,20), industry))",
    "prod_indneut_ret_vol": "IndNeut收益波动: rank(indneutralize(-ts_std(ret,10), industry))",
    "prod_vol_exchange_ratio": "量换比率: rank(amount / ts_std(volume, 20))",
    "prod_fund_flow_corr_pos": "资金流相关性: rank(ts_corr(close, amount, 60))",
}

_P4_DESC = (
    "BEST_V5: 24 factors (12 V4 core + 4 single-instance + 3 zscore + 3 indneut + 2 h=60). "
    "22 factors horizon=5 (weight 0.04), 2 factors horizon=60 (weight 0.06). "
    "Pool=csi1000.\n"
    "Source: portfolio_config.json (BEST_V5).\n\n"
    "Expressions:\n" + "\n".join(f"  {k}: {v}" for k, v in _P4_EXPRESSIONS.items())
)

_register(
    StrategyMeta(
        name="P4_BestV5",
        display="最佳V5 (24因子混合权重)",
        group="production",
        weights=_P4_WEIGHTS,
        description=_P4_DESC,
        factors_needed=_P4_FACTORS,
        holding_periods=["5d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P4_BestV5"],
    )
)


# ============================================================================
# P5 -- CLEAN_V1 (10 diversified factors from BEST_V5 dedup)
# ============================================================================

_P5_WEIGHTS = {
    "prod_amt_std": 0.10,
    "prod_ret_vol_combo": 0.10,
    "prod_pv_neg_corr_10d": 0.10,
    "prod_close_rank_std": 0.10,
    "prod_indneut_ret_vol": 0.10,
    "prod_low_volume_var": 0.10,
    "prod_vol_mean_decline": 0.10,
    "prod_indneut_price_momentum": 0.10,
    "prod_rel_volume_momentum": 0.10,
    "prod_fund_flow_corr": 0.10,
}

_P5_FACTORS = list(_P5_WEIGHTS.keys())

_P5_EXPRESSIONS = {
    "prod_amt_std": "成交额Std: -1 * rank(ts_std(amount, 10))",
    "prod_ret_vol_combo": "收益量组合波动: -1 * ts_std(negate(zscore(ret)+zscore(volume)), 10)",
    "prod_pv_neg_corr_10d": "价量负相关10d: rank(negate(ts_corr(close, volume, 10)))",
    "prod_close_rank_std": "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "prod_indneut_ret_vol": "IndNeut收益波动: rank(indneutralize(-ts_std(ret,10), industry))",
    "prod_low_volume_var": "低成交量方差: rank(-1 * Vari(volume, 20))",
    "prod_vol_mean_decline": "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))",
    "prod_indneut_price_momentum": "IndNeut价格动量: -1 * rank(indneutralize(ts_delta(close,20), industry))",
    "prod_rel_volume_momentum": "相对成交额动量: -1 * rank(decay_linear(amount/ts_mean(amount,20), 5))",
    "prod_fund_flow_corr": "资金流相关性: -1 * rank(ts_corr(close, amount, 60))",
}

_P5_DESC = (
    "CLEAN_V1: 10 diversified factors from BEST_V5 deduplication (dropped 14 redundant/zero-IC "
    "factors, flipped 3 negative-IC factors). Equal weight 0.10. "
    "Pool=csi1000, horizon=5.\n"
    "Source: portfolio_config_clean.json.\n\n"
    "Expressions:\n" + "\n".join(f"  {k}: {v}" for k, v in _P5_EXPRESSIONS.items())
)

_register(
    StrategyMeta(
        name="P5_CleanV1",
        display="精简V1 (10去冗余因子等权)",
        group="production",
        weights=_P5_WEIGHTS,
        description=_P5_DESC,
        factors_needed=_P5_FACTORS,
        holding_periods=["5d", "10d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P5_CleanV1"],
    )
)


# ============================================================================
# ============================================================================
# ============================================================================
# P6 -- SECOND SALARY V1 (4 stable factors, 2% take-profit)
# ============================================================================

_P6_WEIGHTS = {
    "prod_low_close_var": 0.30,
    "prod_low_volume_var": 0.25,
    "prod_low_turnover_20d": 0.25,
    "prod_close_rank_std": 0.20,
}

_P6_FACTORS = list(_P6_WEIGHTS.keys())

_P6_EXPRESSIONS = {
    "prod_low_close_var": "\u4f4e\u6536\u76d8\u4ef7\u65b9\u5dee: rank(-1 * Vari(close, 20))",
    "prod_low_volume_var": "\u4f4e\u6210\u4ea4\u91cf\u65b9\u5dee: rank(-1 * Vari(volume, 20))",
    "prod_low_turnover_20d": "\u4f4e\u6362\u624b\u7387_20d: rank(-1 * ts_mean(volume / adv20, 20))",
    "prod_close_rank_std": "\u6536\u76d8\u4ef7\u6392\u540dStd: -1 * rank(ts_std(rank(close), 15))",
}

_P6_DESC = (
    "SECOND SALARY V1: months when you expect positive returns. "
    "4 stable factors on CSI1000, top-30 equal-weight. "
    "No stop-loss \u2014 buy the dip like DCA. "
    "2% take-profit \u2014 lock in gains automatically.\n"
    "Source: second_salary_config.json, run_second_salary.py.\n\n"
    "Expressions:\n"
    + "\n".join(f"  {k}: {v}" for k, v in _P6_EXPRESSIONS.items())
    + "\n\nRisk Management: stop_loss=null, take_profit=0.02, dd_cash_start=-0.12, "
    "dd_cash_peak=-0.20, max_cash=0.30, position_limit=30, max_single_weight=0.05. "
    "Rebalance: every 20 trading days. Pool=csi1000."
)

_register(
    StrategyMeta(
        name="P6_SecondSalaryV1",
        display="\u7b2c\u4e8c\u5de5\u8d44V1 (4\u7a33\u5b9a\u56e0\u5b50+2%\u6b62\u76c8)",
        group="production",
        weights=_P6_WEIGHTS,
        description=_P6_DESC,
        factors_needed=_P6_FACTORS,
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P6_SecondSalaryV1"],
    )
)

_register(
    StrategyMeta(
        name="P6v2_V5RiskControl",
        display="第二工资V2 (P6+V5风控层)",
        group="production",
        weights=_P6_WEIGHTS,
        description=(
            "SECOND SALARY V2: P6 base + V5-style risk control overlay.\n\n"
            "Adds 3 risk layers on top of P6's 4 stable factors:\n"
            "  Layer 1 (breadth filter): when market breadth < 0.35 → reduce position to 60%.\n"
            "    Validated: Sharpe 1.68→1.90, MDD -38.8%→-30.1% on 2023-2026.\n"
            "  Layer 2 (stop-loss): individual position stop at -8%.\n"
            "  Layer 3 (take-profit): 2% take-profit (inherited from P6).\n\n"
            "Risk config: stop_loss=-0.08, take_profit=0.02, breadth_min=0.35, breadth_cash=0.40\n"
            "Source: validate_v5_risk_control.py (2026-07-05 validation)\n\n"
            "Expressions:\n"
            + "\n".join(f"  {k}: {v}" for k, v in _P6_EXPRESSIONS.items())
        ),
        factors_needed=_P6_FACTORS,
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P6v2_V5RiskControl"],
    )
)


# ============================================================================
# P7 -- MARKET CAP SIZE PREMIUM + CALENDAR TIMING
# ============================================================================

_P7_WEIGHTS = {
    "prod_market_cap_inv": 1.0,
}

_P7_FACTORS = list(_P7_WEIGHTS.keys())

_P7_DESC = (
    "MARKET CAP SIZE PREMIUM: Pure size factor with calendar timing.\n\n"
    "Factor: prod_market_cap_inv = rank(-1 * circulating_market_cap)\n"
    "  — IC=+0.0114, hit rate=54.4% on 2023-2026.\n"
    "  — Near-zero correlation with P1-P6 technical factors.\n\n"
    "Calendar timing (from JQ #47562 '1/4月空仓'):\n"
    "  — January: small-cap spread +0.08%/day (empirical)\n"
    "  — April: small-cap spread +0.05%/day (empirical)\n"
    "  — On both months: switch to cash (银华日利 511880 proxy)\n\n"
    "Risk Management: position_limit=10, max_single_weight=0.20, "
    "calendar_cash_months=[1,4]. "
    "Rebalance: weekly (every Tuesday). Pool=all-A (ex-ST/ex-688).\n"
    "Source: validate_p7_market_cap.py (2026-07-05 validation)"
)

_register(
    StrategyMeta(
        name="P7_SizePremium",
        display="市值因子P7 (小市值+1/4月空仓)",
        group="production",
        weights=_P7_WEIGHTS,
        description=_P7_DESC,
        factors_needed=_P7_FACTORS,
        holding_periods=["5d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P7_SizePremium"],
    )
)

# ============================================================================
# P10 -- QUALITY + VALUE COMBO (RFScore7-style F_SCORE + PB filter)
# ============================================================================

_P10_WEIGHTS = {
    "f_score": 0.50,
    "prod_pb_inv": 0.50,
}

_P10_FACTORS = list(_P10_WEIGHTS.keys())

_P10_DESC = (
    "QUALITY + VALUE COMBO: RFScore7-style F_SCORE top-decile + PB-bottom-decile screen.\n\n"
    "Validated 2023-2026 (validate_rfscore7_quality.py):\n"
    "  — F_SCORE top10% + PB bottom10%: 21.68% ann, 1.04 Sharpe\n"
    "  — Beats universe by +7.79% annualised\n"
    "  — F_SCORE IC=+0.035 (IR=9.70, p<0.001)\n"
    "  — -PB IC=+0.066 (IR=11.90) — value filter adds significant alpha\n\n"
    "Mechanism:\n"
    "  Step 1: Rank all stocks by F_SCORE (Piotroski 0-13, higher = quality)\n"
    "  Step 2: Keep only top decile (highest quality)\n"
    "  Step 3: Within those, rank by PB ratio ascending (cheapest = best)\n"
    "  Step 4: Take bottom decile of PB = final portfolio\n\n"
    "Risk Management: stop_loss=-0.10, position_limit=20, "
    "max_single_weight=0.08. "
    "Rebalance: monthly (first trading day). Pool=csi800.\n"
    "Source: validate_rfscore7_quality.py (2026-07-05 validation)"
)

_register(
    StrategyMeta(
        name="P10_QualityValue",
        display="质量+价值P10 (F_SCORE+PB筛选)",
        group="production",
        weights=_P10_WEIGHTS,
        description=_P10_DESC,
        factors_needed=_P10_FACTORS,
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P10_QualityValue"],
    )
)

# ============================================================================
# P11 -- DIVIDEND + LOW-VOL ORTHOGONAL ALPHA
# ============================================================================

# Dividend proxies (quality/value safety) + Low-vol (defensive)
# Validated 2023-2026 (validate_fundamental_strategy.py):
#   — Div+LowVol composite IC=+0.024, IR=5.96, LS Sharpe=2.61
#   — Cross-composite IC correlation with fundamental: 0.09 (near-zero)
#   — |IC corr| with P1-P6 technical strategies: 0.25 → orthogonal
#   — G5 quintile return: +0.157%/day, LS: +0.150%/day, Sharpe=2.84
#   — Factors: 7/8 loaded in FactorCache 2023-2026
#
# Construction: cross-sectional rank-standardize each factor per date,
# then equal-weight composite. No market timing — pure cross-sectional alpha.

_P11_WEIGHTS = {
    "f_score": 1 / 7,  # Piotroski F_SCORE (quality)
    "cfp": 1 / 7,  # Cash-flow/price (value+quality)
    "bps": 1 / 7,  # Book value per share (safety)
    "tata": 1 / 7,  # Total accruals/TA (earnings quality)
    "gs_ret_std_20": 1 / 7,  # 20d return std (low-vol)
    "beta_raw": 1 / 7,  # Market beta (systematic risk)
    "liquidity_amihud": 1 / 7,  # Amihud illiquidity (liquidity risk)
}

_P11_FACTORS = list(_P11_WEIGHTS.keys())

_P11_EXPRESSIONS = {
    "f_score": "Piotroski质量评分: F_SCORE (0-13, 高=好) — 9因子综合质量评估",
    "cfp": "现金流/价格比: operating_cf / market_cap — 价值+质量代理",
    "bps": "每股净资产: book_value / shares — 安全边际指标",
    "tata": "总应计利润/总资产: (Δ流动资产-Δ现金-Δ流动负债+Δ短期借款-折旧) / 总资产 — 盈余质量",
    "gs_ret_std_20": "20日收益波动率: ts_std(return, 20) — 低波因子",
    "beta_raw": "市场Beta: 60日收益率对市场收益率回归斜率 — 系统风险暴露",
    "liquidity_amihud": "Amihud非流动性: mean(|return| / volume) — 流动性风险溢价",
}

_P11_DESC = (
    "DIVIDEND + LOW-VOL ORTHOGONAL ALPHA: Pure cross-sectional factor composite "
    "with near-zero correlation to P1-P6 technical strategies.\n\n"
    "7 factors from 2 orthogonal families:\n"
    "  Dividend/Quality proxies (4): f_score + cfp + bps + tata\n"
    "  Low-Vol/Defensive (3): gs_ret_std_20 + beta_raw + liquidity_amihud\n\n"
    "Validated 2023-2026 (validate_fundamental_strategy.py):\n"
    "  — Mean IC: +0.024, IR: 5.96, t-stat: 5.84, p<0.001\n"
    "  — LS Sharpe: 2.61 (daily long-short), pos%: 59.9%\n"
    "  — |IC corr| with P1-P6: 0.25 → genuine orthogonal alpha source\n"
    "  — Cross-composite corr with fundamental: 0.09 → low overlap\n\n"
    "Construction:\n"
    "  Step 1: Cross-sectional rank-standardize each factor per date -> [0,1]\n"
    "  Step 2: Equal-weight composite across 7 factors\n"
    "  Step 3: Top-K equal-weight selection\n\n"
    "Risk Management: position_limit=20, max_single_weight=0.08.\n"
    "Rebalance: every 20 trading days. Pool=all-A (ex-ST/ex-688).\n"
    "Source: validate_fundamental_strategy.py (2026-07-05 validation)"
)

_register(
    StrategyMeta(
        name="P11_DividendLowVol",
        display="分红低波P11 (7因⼦等权, 正交alpha)",
        group="production",
        weights=_P11_WEIGHTS,
        description=_P11_DESC,
        factors_needed=_P11_FACTORS,
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P11_DividendLowVol"],
    )
)


# ============================================================================
# C2 -- ENHANCED REGIME (dual-lookback regime detection)
# ============================================================================

_C2_DESC = (
    "ENHANCED REGIME VOLUME FILTER: Same architecture as C1 but with improved "
    "regime detection (dual 10d/20d lookback) and adaptive volume thresholds.\n\n"
    "Improvements over C1:\n"
    "  - Dual lookback (10d + 20d consensus) for faster regime adaptation\n"
    "  - Softer bear filter (25% vs 40%) to avoid excessive exclusion in volatile markets\n"
    "  - Recovery mode: auto-relaxes filter when market rebounds after sharp decline\n"
    "  - Multi-window breadth confirmation reduces false regimes\n\n"
    "Architecture:\n"
    "  Layer 1: Price filter (min 2 CNY, ST-excluded)\n"
    "  Layer 2: Dual-lookback regime-adaptive volume filter\n"
    "  Layer 3: 20d rebalance, equal-weight, cost-aware (0.40% round-trip)\n"
    "Source: analysis_v2/scripts/strategy/compare_ml.py (backtest_vf_enhanced)"
)

_register(
    StrategyMeta(
        name="C2_EnhancedRegime",
        display="增强版成交量过滤 (双窗口择时)",
        group="production",
        weights={},
        description=_C2_DESC,
        factors_needed=[],
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["C2_EnhancedRegime"],
    )
)


# ============================================================================
# C3 -- COMPOSITE VF + FACTOR RANKING
# ============================================================================

_C3_WEIGHTS = {
    "corr_c10_amt20": 0.40,
    "val_pb_amt_corr": 0.35,
    "xa_qvix500_mom10_amt_corr": 0.20,
    "llr_low_corr_amt": 0.05,
}

_C3_FACTORS = list(_C3_WEIGHTS.keys())

_C3_DESC = (
    "COMPOSITE VOLUME FILTER + FACTOR RANKING: Combines the structural alpha of "
    "volume filtering (avoiding shell/low-quality stocks) with the smart beta of "
    "factor-based stock ranking.\n\n"
    "Architecture (4 layers):\n"
    "  Layer 1: Price filter (min 2 CNY, ST-excluded)\n"
    "  Layer 2: Regime-adaptive volume filter (C1-style, 5/15/40)\n"
    "  Layer 3: S4_Composite factor ranking within VF universe\n"
    "    weights: corr_c10_amt20(40%) + val_pb_amt_corr(35%) +\n"
    "             xa_qvix500_mom10_amt_corr(20%) + llr_low_corr_amt(5%)\n"
    "  Layer 4: Top-30 equal-weight, 20d rebalance, cost-aware\n\n"
    "Rationale:\n"
    "  - Volume filter removes structural losers (shell companies)\n"
    "  - Factor ranking selects best risk-adjusted stocks within safe universe\n"
    "  - Combined: higher Sharpe than either alone\n"
    "Source: analysis_v2/scripts/strategy/compare_ml.py (backtest_vf_factor)"
)

_register(
    StrategyMeta(
        name="C3_VFFactor",
        display="成交量过滤+因子排序复合",
        group="production",
        weights=_C3_WEIGHTS,
        description=_C3_DESC,
        factors_needed=_C3_FACTORS,
        holding_periods=["5d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["C3_VFFactor"],
    )
)


# ============================================================================
# C4 -- REGIME CONDITION FACTOR MODEL (dynamic factor selection by regime)
# ============================================================================

_C4_DESC = (
    "REGIME CONDITION FACTOR MODEL: Dynamic factor selection based on market regime.\n"
    "Uses 4-state classification: CLUSTER_UPSIDE → overweight momentum/value;\n"
    "ROTATION_SPECULATIVE → overweight quality/defense;\n"
    "RISK_OFF_DEFENSIVE → reduce exposure, use defense factors;\n"
    "CALM → use S4_Composite factor weights.\n"
    "Reference: analysis_v2/evaluation/statistics/regime/market_state.py"
)

_register(
    StrategyMeta(
        name="C4_RegimeFactor",
        display="市场状态条件因子模型",
        group="production",
        weights={},
        description=_C4_DESC,
        factors_needed=[],
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["C4_RegimeFactor"],
    )
)


# ============================================================================
# C5 -- REGIME CONDITION FACTOR MODEL WITH ALPHAFORGE DYNAMIC WEIGHTS
# ============================================================================

_C5_DESC = (
    "REGIME CONDITION FACTOR MODEL WITH ALPHAFORGE DYNAMIC WEIGHTS: "
    "The highest-priority strategy per the comprehensive Analysis V2 evaluation.\n\n"
    "Uses 5 verified alpha families (growth, value, quality, momentum, low-vol) "
    "with per-regime weight allocation. Regime states are sourced from "
    "market_state.py's pre-computed 4-state classification (cluster_upside, "
    "rotation_speculative, risk_off_defensive, calm), which has validated "
    "predictive power (HIGH_VOL 90.8%, QUIET 64.5% accuracy).\n\n"
    "AlphaForge dynamic weighting: at each rebalance, trailing 60-day IC "
    "is estimated for each factor and blended 70/30 with regime priors. "
    "Research shows dynamic weights can nearly double IC (2.43% -> 4.40%, "
    "ICIR 0.144 -> 0.368).\n\n"
    "Per-Regime Factor Weights:\n"
    "  CLUSTER_UPSIDE (bull): momentum(0.30)+growth(0.30)+value(0.20)"
    "+quality(0.10)+low-vol(0.10)\n"
    "  CALM (normal): equal-weight 0.20 across all 5 families\n"
    "  RISK_OFF (bear): quality(0.30)+low-vol(0.25)+value(0.15)"
    "+growth(0.10)+momentum(0.10)\n"
    "  ROTATION (rotation): quality(0.30)+value(0.25)+low-vol(0.20)"
    "+momentum(0.15)+growth(0.10)"
)

_C5_FACTORS = [
    "yoy_eps_q",
    "xa_qvix500_mom10_amt_corr",
    "val_pb_amt_corr",
    "dim_quality",
    "corr_c10_amt20",
]

_C5_WEIGHTS_BULL = {
    "xa_qvix500_mom10_amt_corr": 0.30,
    "yoy_eps_q": 0.30,
    "val_pb_amt_corr": 0.20,
    "dim_quality": 0.10,
    "corr_c10_amt20": 0.10,
}

_C5_WEIGHTS_NORMAL = {
    "yoy_eps_q": 0.20,
    "corr_c10_amt20": 0.20,
    "val_pb_amt_corr": 0.20,
    "xa_qvix500_mom10_amt_corr": 0.20,
    "dim_quality": 0.20,
}

_C5_WEIGHTS_BEAR = {
    "dim_quality": 0.30,
    "corr_c10_amt20": 0.25,
    "yoy_eps_q": 0.20,
    "val_pb_amt_corr": 0.15,
    "xa_qvix500_mom10_amt_corr": 0.10,
}

_C5_WEIGHTS_ROTATION = {
    "dim_quality": 0.30,
    "val_pb_amt_corr": 0.25,
    "corr_c10_amt20": 0.20,
    "xa_qvix500_mom10_amt_corr": 0.15,
    "yoy_eps_q": 0.10,
}

_register(
    StrategyMeta(
        name="C5_RegimeAlphaForge",
        display="\u5e02\u573a\u72b6\u6001\u6761\u4ef6\u56e0\u5b50+AlphaForge\u52a8\u6001\u6743\u91cd",
        group="production",
        weights={**_C5_WEIGHTS_NORMAL},
        description=_C5_DESC,
        factors_needed=_C5_FACTORS,
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["C5_RegimeAlphaForge"],
    )
)


# ============================================================================
# C6 -- COMPOSITE ALPHA (5-factor equal-weight baseline)
# ============================================================================

_C6_DESC = (
    "COMPOSITE ALPHA: 5-factor equal-weight baseline from five verified alpha families.\n\n"
    "Based on the Analysis V2 conclusion that five alpha families have "
    "30-year academic history + cross-30-country validation:\n"
    "  1. Growth/Earnings (yoy_eps_q)\n"
    "  2. Low-vol/Price-volume stability (corr_c10_amt20)\n"
    "  3. Value (val_pb_amt_corr)\n"
    "  4. Momentum/Cross-asset (xa_qvix500_mom10_amt_corr)\n"
    "  5. Quality (dim_quality)\n\n"
    "Simple equal-weight (0.20 each), top-30, 20d rebalance.\n"
    "Serves as the diversified 'no-regime-bet' baseline for comparing "
    "against the regime-adaptive C5_RegimeAlphaForge."
)

_C6_WEIGHTS = {
    "yoy_eps_q": 0.20,
    "corr_c10_amt20": 0.20,
    "val_pb_amt_corr": 0.20,
    "xa_qvix500_mom10_amt_corr": 0.20,
    "dim_quality": 0.20,
}

_C6_FACTORS = list(_C6_WEIGHTS.keys())

_register(
    StrategyMeta(
        name="C6_CompositeAlpha",
        display="\u590d\u5408Alpha (5\u56e0\u5b50\u7b49\u6743, 5\u5927alpha\u5bb6\u65cf)",
        group="production",
        weights=_C6_WEIGHTS,
        description=_C6_DESC,
        factors_needed=_C6_FACTORS,
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["C6_CompositeAlpha"],
    )
)


# ============================================================================

# ============================================================================
# C7 -- REGIME ADAPTIVE MULTI-FAMILY ALPHA (RAMA)
# ============================================================================

_C7_DESC = (
    "REGIME ADAPTIVE MULTI-FAMILY ALPHA (RAMA): The highest-priority strategy "
    "per the Analysis V2 comprehensive evaluation.\n\n"
    "Architecture (3-layer):\n"
    "  Layer 1 (daily): Regime detection from CSI800 index data\n"
    "    - Volatility axis: 60d realized vol vs 5-yr percentile (HIGH_VOL/QUIET)\n"
    "    - Trend axis: efficiency_ratio_20d (UP/DOWN/NORMAL)\n"
    "    - 4-state: QUIET_UP, QUIET_NORMAL, HIGH_VOL, BEAR\n"
    "  Layer 2 (rebalance): AlphaForge dynamic weight blending\n"
    "    - 70% trailing 60d IC + 30% regime prior per factor\n"
    "  Layer 3: Top-K equal-weight stock selection\n\n"
    "Five verified alpha families (30yr academic history + cross-market):\n"
    "  1. Low-Vol/Stability (corr_c10_amt20)\n"
    "  2. Quality (dim_quality)\n"
    "  3. Value (val_pb_amt_corr)\n"
    "  4. Momentum (xa_qvix500_mom10_amt_corr)\n"
    "  5. Reversal (c7_reversal) — computed from close prices: -1 × 5d return\n\n"
    "Per-Regime Weight Priors:\n"
    "  QUIET_UP:      momentum(0.30)+value(0.25)+low_vol(0.20)+quality(0.15)+reversal(0.10)\n"
    "  QUIET_NORMAL:  equal-weight(0.20) across all 5\n"
    "  HIGH_VOL:      quality(0.30)+low_vol(0.30)+value(0.20)+reversal(0.10)+momentum(0.10)\n"
    "  BEAR:          quality(0.35)+low_vol(0.35)+reversal(0.15)+value(0.10)+momentum(0.05)\n\n"
    "Engine module: analysis_v2/ml/platform/components/strategy/c7.py"
)

_C7_FACTORS = [
    "corr_c10_amt20",
    "dim_quality",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    # "c7_reversal" is computed from close prices, not stored
]

_C7_WEIGHTS_DEFAULT = {
    "corr_c10_amt20": 0.25,
    "dim_quality": 0.25,
    "val_pb_amt_corr": 0.25,
    "xa_qvix500_mom10_amt_corr": 0.25,
}

_register(
    StrategyMeta(
        name="C7_RegimeAdaptiveAlpha",
        display="自适应Alpha (5因子+状态+AlphaForge动态权重)",
        group="production",
        weights=_C7_WEIGHTS_DEFAULT,
        description=_C7_DESC,
        factors_needed=_C7_FACTORS,
        holding_periods=["5d", "10d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["C7_RegimeAdaptiveAlpha"],
    )
)


# C7 ADAPTIVE -- REGIME ADAPTIVE COMPOSITE (per-date, for time-series backtesting)
# Uses compute_regime_series() + build_adaptive_composite() for no-lookahead,
# per-date regime adaptation. See scripts/compare_c7_v3.py for validation.
#
# C7_Adaptive uses the same 5 alpha families and regime priors as C7_RegimeAdaptiveAlpha,
# but applies them per-date via build_adaptive_composite(). This is the correct
# approach for time-series backtesting with no lookahead bias.
# ============================================================================

_C7_ADAPTIVE_DESC = (
    "REGIME ADAPTIVE COMPOSITE (per-date): Time-series backtesting variant of C7.\n\n"
    "Same 5 families + 4-state regime priors, but applied per-date via\n"
    "compute_regime_series() + build_adaptive_composite() for no lookahead bias.\n\n"
    "Engine: analysis_v2/ml/platform/components/strategy/c7.py::build_adaptive_composite()\n"
    "Validation: scripts/compare_c7_v3.py (2024-2026, CSI300)\n"
    "Key finding: C7_Adaptive outperforms 5F_Equal in bull markets (2024H2: +238% vs +195% at 5d)\n"
    "due to QUIET_UP regime -> momentum(0.30) + value(0.25) overweight.\n"
    "In choppy/normal (82% of days) ~ 5F_Equal as QUIET_NORMAL == equal-weight.\n"
    "Limitation: CSI300 regime detection produces ~82% QUIET_NORMAL labels;\n"
    "CSI800 would show more HIGH_VOL/BEAR differentiation (data ends 2025-07-09).\n"
)

_register(
    StrategyMeta(
        name="C7_Adaptive",
        display="自适应Regime复合 (逐日)",
        group="production",
        weights=_C7_WEIGHTS_DEFAULT,
        description=_C7_ADAPTIVE_DESC,
        factors_needed=_C7_FACTORS,
        holding_periods=["5d", "10d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["C7_Adaptive"],
    )
)


# ============================================================================
# C7 ADAPTIVE IC -- REGIME ADAPTIVE COMPOSITE WITH ALPHAFORGE (IC-DYNAMIC WEIGHTS)
# Uses build_adaptive_composite_alphaforge() from c7.py to blend trailing IC
# with regime priors at each regime transition.
# ============================================================================

_C7_ADAPTIVE_IC_DESC = (
    "REGIME ADAPTIVE COMPOSITE WITH ALPHAFORGE IC (per-regime-cluster): "
    "Time-series backtesting variant of C7 with dynamic IC blending.\n\n"
    "Same 5 families + 4-state regime priors as C7_Adaptive, but at each "
    "regime transition, computes trailing 60d IC for each factor, blends "
    "70pct trailing IC + 30pct regime prior using softmax normalization.\n\n"
    "Engine: c7.py::build_adaptive_composite_alphaforge()\n"
    "Based on: research_gap_analysis B -- dynamic weights nearly double IC\n"
    "(2.43pct -> 4.40pct IC, 0.144 -> 0.368 ICIR).\n\n"
    "Advantage over C7_Adaptive:\n"
    "  1. IC-adaptive: factor weights change based on recent cross-sectional IC\n"
    "  2. Softmax blending: avoids binary regime-switch discontinuities\n"
    "  3. Minimum weight floor: prevents any factor from being fully excluded\n"
)

_register(
    StrategyMeta(
        name="C7_Adaptive_IC",
        display="自适应Regime+AlphaForge (逐日+IC动态权重)",
        group="production",
        weights=_C7_WEIGHTS_DEFAULT,
        description=_C7_ADAPTIVE_IC_DESC,
        factors_needed=_C7_FACTORS,
        holding_periods=["5d", "10d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["C7_Adaptive_IC"],
    )
)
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

_register(
    StrategyMeta(
        name="C1_VolumeFilter",
        display="成交量过滤择时 (Champion)",
        group="production",
        weights={},
        description=_C1_DESC,
        factors_needed=[],
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["C1_VolumeFilter"],
    )
)


# ============================================================================
# P12 -- GrowthDefenseOpt (Growth + Quality Defense 优化版)
# ============================================================================

_P12_DESC = (
    "GrowthDefenseOpt: 增长+质量防御复合因子优化版。\n\n"
    "因子构成:\n"
    "  - yoy_eps_q (60%) — EPS同比增长率（季频）\n"
    "  - dim_quality (40%) — 质量复合（正收益频率+低波动率+价格平稳性）\n\n"
    "构建方式：\n"
    "  两个因子各自截面 rank-pct 标准化后，按权重线性合成。\n\n"
    "回测表现 (2024-2026, 5日调仓Top-20, 千三成本, 全过滤):\n"
    "  - 年化收益: +26.2%\n"
    "  - Sharpe: 0.97\n"
    "  - MDD: -22.3%\n\n"
    "缺陷:\n"
    "  - 2025年信号退化明显\n"
    "  - yoy_eps_q 数据从 2024-01-08 起才有\n"
    "  - 纯 dim_quality 单因子负预期\n"
)

_P12_WEIGHTS = {
    "yoy_eps_q": 0.60,
    "dim_quality": 0.40,
}

_P12_FACTORS = list(_P12_WEIGHTS.keys())

_P12_EXPRESSIONS = {
    "yoy_eps_q": "EPS同比增长率 (季频财务因子, FactorRegistry注册)",
    "dim_quality": "质量复合: 正收益频率+低波动率+价格平稳性",
}

_register(
    StrategyMeta(
        name="P12_GrowthDefenseOpt",
        display="GrowthDefenseOpt (增长+质量防御优化版)",
        group="production",
        weights=_P12_WEIGHTS,
        description=_P12_DESC,
        factors_needed=_P12_FACTORS,
        holding_periods=["5d", "10d", "20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P12_GrowthDefenseOpt"],
    )
)


# ============================================================================
# P14 -- IntGrowthV1 (P6(1/3) + YoyOnly(1/3) + GrowthDefense(1/3))
# Triple orthogonal alpha families, equal-weight composition.
# Backtest (2018-2025, Top30, 20d, 3bp cost): Sharpe=1.272, AnnRet=+49.46%,
# MDD=-42.97%, WinRate=55.3%, AvgTurnover=35.3%
# Data note: yoy_eps_q/dim_quality/defense_profitability valid from 2024-01.
# ============================================================================

_P14_WEIGHTS = {
    "prod_low_close_var": 0.30 / 3,
    "prod_low_volume_var": 0.25 / 3,
    "prod_low_turnover_20d": 0.25 / 3,
    "prod_close_rank_std": 0.20 / 3,
    "yoy_eps_q": 1.0 / 3,
    "dim_quality": 0.5 / 3,
    "defense_profitability": 0.5 / 3,
}
_P14_FACTORS = list(_P14_WEIGHTS.keys())
_P14_EXPRESSIONS = {
    "prod_low_close_var": "低收盘价方差: rank(-1 * Vari(close, 20))",
    "prod_low_volume_var": "低成交量方差: rank(-1 * Vari(volume, 20))",
    "prod_low_turnover_20d": "低换手率_20d: rank(-1 * ts_mean(volume / adv20, 20))",
    "prod_close_rank_std": "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "yoy_eps_q": "EPS同比增长率 (季频财务因子, FactorRegistry注册)",
    "dim_quality": "质量复合: 正收益频率+低波动率+价格平稳性",
    "defense_profitability": "防御型盈利能力: 稳定盈利+低杠杆+低波动",
}
_P14_DESC = (
    "INTEGRATED TRIPLE CORE V1: P6 low-vol (1/3) + YoyOnly earnings growth (1/3) "
    "+ GrowthDefense quality (1/3) equal-weight composite.\n\n"
    "Three orthogonal alpha families:\n"
    "  1. P6 low-vol (4 factors): prod_low_close_var(0.30) + prod_low_volume_var(0.25)\n"
    "     + prod_low_turnover_20d(0.25) + prod_close_rank_std(0.20)\n"
    "  2. YoyOnly growth: yoy_eps_q(1.0)\n"
    "  3. GrowthDefense quality: dim_quality(0.5) + defense_profitability(0.5)\n\n"
    "Backtest (2018-2025, Top30, 20d, 3bp cost):\n"
    "  Sharpe=1.272, AnnRet=+49.46%, MDD=-42.97%, WinRate=55.3%\n"
    "  IC1d=0.041, IR=9.94, AvgTurnover=35.3%\n"
    "  Beats P4_BestV5 (Sharpe 1.214) and P6_SecondSalaryV1 (Sharpe 1.142)\n"
    "  in same window.\n\n"
    "Data coverage (IMPORTANT):\n"
    "  - yoy_eps_q/dim_quality/defense_profitability: valid from 2024-01-08\n"
    "  - prod_low_*/prod_close_rank_std: valid from 2023-01-03\n"
    "  - Pre-2023 period: composite is NaN, strategy holds cash by default\n"
    "  - True effective sample: 2024-01 to 2025-12 (2 years, bull market)\n"
    "  - Sharpe 1.272 reflects bull-market performance; not full 8-year alpha.\n"
    "Source: task07_integrated_portfolios, task08_integrated_evolved (2026-07)"
)

_register(
    StrategyMeta(
        name="P14_IntGrowthV1",
        display="三核集成版 P6+Yoy+Growth (等权20d)",
        group="integrated",
        weights=_P14_WEIGHTS,
        description=_P14_DESC,
        factors_needed=_P14_FACTORS,
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P14_IntGrowthV1"],
    )
)


# P14a — IntGrowthV1 low-freq variant (40d rebalance)
_register(
    StrategyMeta(
        name="P14a_IntGrowthV1_LowFreq",
        display="三核集成低频版 (40d调仓)",
        group="integrated",
        weights=_P14_WEIGHTS,
        description=(
            "INTEGRATED TRIPLE CORE LOW-FREQ: P14 base + 40d rebalance.\n\n"
            "Same 7 factors as P14_IntGrowthV1, but rebalanced every 40 trading days.\n\n"
            "Backtest (2018-2025, Top30, 40d, 3bp cost):\n"
            "  Sharpe=1.288, AnnRet=+50.71%, MDD=-42.97% — best in task08 variants.\n"
            "  Turnover reduced by ~50% vs 20d base.\n\n"
            "Source: task08_integrated_evolved variant C (2026-07)"
        ),
        factors_needed=_P14_FACTORS,
        holding_periods=["40d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P14a_IntGrowthV1_LowFreq"],
    )
)


# P14b — IntGrowthV1 trend-filtered variant (HS300 MA60 gating)
_register(
    StrategyMeta(
        name="P14b_IntGrowthV1_Trend",
        display="三核集成趋滤版 (HS300 MA60)",
        group="integrated",
        weights=_P14_WEIGHTS,
        description=(
            "INTEGRATED TRIPLE CORE TREND-FILTERED: P14 base + HS300 MA60 trend filter.\n\n"
            "Same 7 factors as P14_IntGrowthV1, but when HS300 closes below 60-day MA,\n"
            "position reduces to cash. Reduces MDD from -42.97% to -36.82% (-6.15pp).\n\n"
            "Backtest (2018-2025, Top30, 20d, 3bp cost):\n"
            "  Sharpe=1.254, AnnRet=+52.28%, MDD=-36.82%, WinRate=55.9%\n"
            "  Active days: 665/1798 (37%) — filter active 63% of time.\n\n"
            "Caveat: small active sample, may underperform in choppy markets.\n"
            "Source: task08_integrated_evolved variant A (2026-07)"
        ),
        factors_needed=_P14_FACTORS,
        holding_periods=["20d"],
        stop_loss_config=_STOP_LOSS_BY_NAME["P14b_IntGrowthV1_Trend"],
    )
)


def get_integrated_weights() -> dict[str, float]:
    """Get P14 integrated strategy weights (alias of _P14_WEIGHTS)."""
    return dict(_P14_WEIGHTS)


def get_integrated_factors() -> list[str]:
    """Get P14 integrated strategy factor list."""
    return list(_P14_FACTORS)


def get_integrated_expressions() -> dict[str, str]:
    """Get P14 integrated strategy factor expressions."""
    return dict(_P14_EXPRESSIONS)


def get_production_strategies() -> dict[str, StrategyMeta]:
    """Get all production strategies (alias of PRODUCTION_STRATEGIES)."""
    return dict(PRODUCTION_STRATEGIES)


def get_production_factor_expressions() -> dict[str, str]:
    """Get the QuantGPT alpha expressions for all production factors.

    Returns mapping of internal factor name -> expression string.
    """
    _P7_EXPRESSIONS = {  # noqa: N806
        "prod_market_cap_inv": "小市值因子: rank(-1 * circulating_market_cap)",
    }
    _P10_EXPRESSIONS = {  # noqa: N806
        "F_SCORE": "Piotroski质量评分: F_SCORE (0-13, 高=好)",
        "prod_pb_inv": "低PB筛选: rank(-1 * pb_ratio)",
    }
    all_exprs: dict[str, str] = {}
    for block in [
        _P1_EXPRESSIONS,
        _P3_EXPRESSIONS,
        _P4_EXPRESSIONS,
        _P5_EXPRESSIONS,
        _P6_EXPRESSIONS,
        _P7_EXPRESSIONS,
        _P10_EXPRESSIONS,
        _P11_EXPRESSIONS,
        _P12_EXPRESSIONS,
    ]:
        all_exprs.update(block)
    return dict(sorted(all_exprs.items()))


__all__ = [
    "PRODUCTION_STRATEGIES",
    "get_production_factor_expressions",
    "get_production_strategies",
]
