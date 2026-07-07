"""QuantGPT — production strategy definitions ported from /Users/fengzhi/Downloads/git2/QuantGPT/production/.

These strategies were originally defined as alpha-expression-format portfolio configs
(portfolio_config*.json, concentrated_v*_config.json) in a separate codebase.
They have been ported to analysis_v2/strategies as StrategyMeta entries for discovery,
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

FactorRegistry registration status (as of 2026-07-05):
  P7  prod_market_cap_inv — 已在 FactorRegistry 注册 (analysis_v2.factors.production.prod_market_cap_inv)
  P10 F_SCORE            — 已在 FactorRegistry 注册
  P10 prod_pb_inv        — 已在 FactorRegistry 注册 (analysis_v2.factors.production.prod_pb_inv)
  P11 f_score            — 已在 FactorRegistry 注册
  P11 liquidity_amihud   — 已在 FactorRegistry 注册
  P11 cfp, bps, tata, gs_ret_std_20, beta_raw — 未知，需用 FactorCache 加载
"""

from __future__ import annotations

from analysis_v2.strategies.config import StrategyMeta

# -- Production Strategies --------------------------------------------------

PRODUCTION_STRATEGIES: dict[str, StrategyMeta] = {}


def _register(meta: StrategyMeta) -> None:
    PRODUCTION_STRATEGIES[meta.name] = meta


# ============================================================================
# P1 -- CONCENTRATED V1/V2 (6 short-vol factors, equal-weight)
# ============================================================================

_P1_WEIGHTS = {
    "prod_pv_anomaly_std": 1 / 4,  # 价量异动Std
    "prod_vol_mean_decline": 1 / 4,  # 成交量均值下降
    "prod_close_rank_std": 1 / 4,  # 收盘价排名Std
    "prod_amp_vol_std": 1 / 4,  # 振幅成交额Std
}

_P1_FACTORS = list(_P1_WEIGHTS.keys())

_P1_EXPRESSIONS = {
    "prod_pv_anomaly_std": "价量异动Std: -1 * ts_std(negate(zscore(close/open-1)+zscore(close)), 15)",
    "prod_vol_mean_decline": "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))",
    "prod_close_rank_std": "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "prod_amp_vol_std": "振幅成交额Std: -1 * ts_std(negate(zscore(volume)+zscore(close)), 13)",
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
    )
)


# ============================================================================
# P3 -- CONCENTRATED V3 (6 short-vol + 2 non-vol factors)
# ============================================================================

_P3_WEIGHTS = {
    "prod_pv_anomaly_std": 1 / 6,  # 价量异动Std
    "prod_vol_mean_decline": 1 / 6,  # 成交量均值下降
    "prod_close_rank_std": 1 / 6,  # 收盘价排名Std
    "prod_amp_vol_std": 1 / 6,  # 振幅成交额Std
    "prod_reversal_5d": 1 / 6,  # 反转事件_5d (non-vol)
    "prod_low_turnover_20d": 1 / 6,  # 低换手率_20d (non-vol)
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
    "CONCENTRATED V3: 6 factors (4 short-vol + 2 non-vol) on CSI1000, "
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
    )
)


# ============================================================================
# P4 -- BEST_V5 (24 factors, mixed weight 0.04/0.06)
# ============================================================================

_P4_WEIGHTS = {
    "prod_pv_anomaly_std": 0.04,
    "prod_vol_mean_decline": 0.04,
    "prod_close_rank_std": 0.04,
    "prod_vwap_price_std": 0.04,
    "prod_pv_neg_corr_10d": 0.04,
    "prod_amp_vol_std": 0.04,
    "prod_delta_pv_neg_corr": 0.04,
    "prod_close_std": 0.04,
    "prod_ret_amt_std": 0.04,
    "prod_rel_volume_momentum": 0.04,
    "prod_vwap_deviation_decay": 0.04,
    "prod_low_close_var": 0.04,
    "prod_low_volume_var": 0.04,
    "prod_volume_amplitude": 0.04,
    "prod_ret_vol_combo": 0.04,
    "prod_vwap_vol_combo": 0.04,
    "prod_indneut_pv_neg_corr": 0.04,
    "prod_indneut_price_momentum": 0.04,
    "prod_indneut_ret_vol": 0.04,
    "prod_vol_exchange_ratio": 0.06,
    "prod_fund_flow_corr": 0.06,
}

_P4_FACTORS = list(_P4_WEIGHTS.keys())

_P4_EXPRESSIONS = {
    "prod_pv_anomaly_std": "价量异动Std: -1 * ts_std(negate(zscore(close/open-1)+zscore(close)), 15)",
    "prod_vol_mean_decline": "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))",
    "prod_close_rank_std": "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "prod_vwap_price_std": "VWAP价Std: -1 * ts_std(rank(vwap*close), 15)",
    "prod_pv_neg_corr_10d": "价量负相关10d: rank(negate(ts_corr(close, volume, 10)))",
    "prod_amp_vol_std": "振幅成交额Std: -1 * ts_std(negate(zscore(volume)+zscore(close)), 13)",
    "prod_delta_pv_neg_corr": "Delta价量负相关: rank(negate(ts_corr(ts_delta(close,5), ts_delta(volume,5), 15)))",
    "prod_close_std": "收盘价Std: -1 * rank(ts_std(close, 15))",
    "prod_ret_amt_std": "收益额Std: -1 * rank(ts_std(ret*amount, 10))",
    "prod_rel_volume_momentum": "相对成交额动量: rank(decay_linear(amount/ts_mean(amount,20), 5))",
    "prod_vwap_deviation_decay": "VWAP偏离衰减: rank(-1 * decay_linear(close/vwap, 5))",
    "prod_low_close_var": "低收盘价方差: rank(-1 * Vari(close, 20))",
    "prod_low_volume_var": "低成交量方差: rank(-1 * Vari(volume, 20))",
    "prod_volume_amplitude": "成交额振幅: -1 * ts_std(negate(zscore(amount)+zscore(close)), 13)",
    "prod_ret_vol_combo": "收益量组合波动: -1 * ts_std(negate(zscore(ret)+zscore(volume)), 10)",
    "prod_vwap_vol_combo": "VWAP量组合波动: -1 * ts_std(negate(zscore(vwap)+zscore(volume)), 13)",
    "prod_indneut_pv_neg_corr": "IndNeut价量负相关: rank(indneutralize(negate(ts_corr(close,volume,10)), industry))",
    "prod_indneut_price_momentum": "IndNeut价格动量: rank(indneutralize(ts_delta(close,20), industry))",
    "prod_indneut_ret_vol": "IndNeut收益波动: rank(indneutralize(-ts_std(ret,10), industry))",
    "prod_vol_exchange_ratio": "量换比率: rank(amount / ts_std(volume, 20))",
    "prod_fund_flow_corr": "资金流相关性: rank(ts_corr(close, amount, 60))",
}

_P4_DESC = (
    "BEST_V5: 21 factors (dropped 3 redundant: prod_amt_std, prod_indneut_ret_amt_std, prod_intraday_ret_std). "
    "19 factors horizon=5 (weight 0.04), 2 factors horizon=60 (weight 0.06). "
    "Pool=csi1000.\n"
    "Source: portfolio_config.json (BEST_V5), trimmed 2026-07-07.\n\n"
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
    )
)


# ============================================================================
# P5 -- CLEAN_V1 (10 diversified factors from BEST_V5 dedup)
# ============================================================================

_P5_WEIGHTS = {
    "prod_pv_anomaly_std": 0.10,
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
    "prod_pv_anomaly_std": "价量异动Std: -1 * ts_std(negate(zscore(close/open-1)+zscore(close)), 15)",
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
    "factors, flipped 3 negative-IC factors, replaced prod_amt_std with prod_pv_anomaly_std). Equal weight 0.10. "
    "Pool=csi1000, horizon=5.\n"
    "Source: portfolio_config_clean.json, trimmed 2026-07-07.\n\n"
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
    "prod_low_close_var": "低收盘价方差: rank(-1 * Vari(close, 20))",
    "prod_low_volume_var": "低成交量方差: rank(-1 * Vari(volume, 20))",
    "prod_low_turnover_20d": "低换手率_20d: rank(-1 * ts_mean(volume / adv20, 20))",
    "prod_close_rank_std": "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
}

_P6_DESC = (
    "SECOND SALARY V1: months when you expect positive returns. "
    "4 stable factors on CSI1000, top-30 equal-weight. "
    "No stop-loss — buy the dip like DCA. "
    "2% take-profit — lock in gains automatically.\n"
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
        display="第二工资V1 (4稳定因子+2%止盈)",
        group="production",
        weights=_P6_WEIGHTS,
        description=_P6_DESC,
        factors_needed=_P6_FACTORS,
        holding_periods=["20d"],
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
    "Factor: prod_market_cap_inv = rank(-1 * circ_mv)  [已在 FactorRegistry 注册]\n"
    "  — 实现见 analysis_v2.factors.production.prod_market_cap_inv (输入: circ_mv, market_cap)\n"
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
    )
)

# ============================================================================
# P10 -- QUALITY + VALUE COMBO (RFScore7-style F_SCORE + PB filter)
# ============================================================================

_P10_WEIGHTS = {
    "F_SCORE": 0.50,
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
        display="分红低波P11 (7因子等权, 正交alpha)",
        group="production",
        weights=_P11_WEIGHTS,
        description=_P11_DESC,
        factors_needed=_P11_FACTORS,
        holding_periods=["20d"],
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
        weights={"__volume_filter__": 1.0},
        description=_C2_DESC,
        factors_needed=[],
        holding_periods=["20d"],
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
        weights={"__regime_filter__": 1.0},
        description=_C4_DESC,
        factors_needed=[],
        holding_periods=["20d"],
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
        display="市场状态条件因子+AlphaForge动态权重",
        group="production",
        weights={**_C5_WEIGHTS_NORMAL},
        description=_C5_DESC,
        factors_needed=_C5_FACTORS,
        holding_periods=["20d"],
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
        display="复合Alpha (5因子等权, 5大alpha家族)",
        group="production",
        weights=_C6_WEIGHTS,
        description=_C6_DESC,
        factors_needed=_C6_FACTORS,
        holding_periods=["20d"],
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
    "Engine module: analysis_v2/strategies/production/c7.py"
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
    "Engine: analysis_v2/strategies/production/c7.py::build_adaptive_composite()\n"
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
    "Source: analysis_v2/output/strategy/best/\n\n"
    "Integration: Volume filter logic lives in scripts/strategy/compare_ml.py::backtest_vf().\n"
    "To stack C1 on any factor strategy, the backtest engine must first apply the volume\n"
    "filter universe, then run factor ranking within it (see C3_VFFactor for the pattern).\n"
    "This first-layer integration is not yet automated — tracked as future enhancement."
)

_register(
    StrategyMeta(
        name="C1_VolumeFilter",
        display="成交量过滤择时 (Champion)",
        group="production",
        weights={"__volume_filter__": 1.0},
        description=_C1_DESC,
        factors_needed=[],
        holding_periods=["20d"],
    )
)


# ============================================================================
# P12 -- GrowthDefenseOpt (Growth + Quality Defense 优化版)
# 因子: yoy_eps_q (60%) + dim_quality (40%),
#      截面 rank-pct 标准化后等权合成
# 来源: scripts/research/task01_walkforward_top4.py, mega_comparison.py
# 验证: /tmp/compare_v2.py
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
    "  - MDD: -22.3%\n"
    "  - 日换手: ~9.5% (5日换手 ~47%)\n\n"
    "缺陷:\n"
    "  - 2025年信号退化明显 (Sharpe 0.51 vs 2024年 0.97)\n"
    "  - yoy_eps_q 数据从 2024-01-08 起才有，2018-2023 无数据\n"
    "  - 纯 dim_quality 单因子负预期 (Sharpe -0.16)\n\n"
    "优化历史:\n"
    "  Part 1: 修复了 Sharpe 重复年化 Bug、ST/退市/涨跌停/流动性过滤\n"
    "  Part 2: 权重扫描发现 yoy:dq = 0.6:0.4 最优\n"
    "  Part 3: 调仓频率扫描发现 5日 > 10日 > 20日 > 1日\n"
    "  详细: /tmp/ml_s8_deep/\n"
)

_P12_WEIGHTS = {
    "yoy_eps_q": 0.60,
    "dim_quality": 0.40,
}

_P12_FACTORS = list(_P12_WEIGHTS.keys())

_P12_EXPRESSIONS = {
    "yoy_eps_q": "EPS同比增长率 (季频财务因子, FactorRegistry注册)",
    "dim_quality": "质量复合: defense_profitability + defense_quality_raw + defense_price_stability",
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
    )
)

# ============================================================================
# P13 — Growth+Quality+LowVol (成长质量低波, yoy_eps_q + dim_quality + prod*)
# ============================================================================
# 策略依据:
#   - yoy_eps_q (IC=0.038, IR=0.42) 与 prod* 因子截面相关性 ~0 (均 <0.04)
#   - yoy_eps_q 与 prod* 的 IC 时间序列相关性为负 (prod_amt_std: -0.33, vwap_vol: -0.34)
#   dim_quality (IC=0.019, IR=0.18) 与所有因子低相关 (<0.22)
#   即成长信号与量价信号在不同时期交替有效 → 组合可平滑 IC 曲线
#   验证脚本: scripts/debug/corr_check2.py (2026-07-07)

_P13_WEIGHTS = {
    "yoy_eps_q": 0.35,
    "dim_quality": 0.20,
    "prod_amt_std": 0.15,
    "prod_pv_anomaly_std": 0.15,
    "prod_vwap_vol_combo": 0.15,
}
_P13_FACTORS = list(_P13_WEIGHTS.keys())
_P13_DESC = (
    "Growth+Quality+LowVol: yoy_eps_q(35%) + dim_quality(20%) + "
    "prod_amt_std(15%) + prod_pv_anomaly_std(15%) + prod_vwap_vol_combo(15%).\n"
    "核心逻辑: 成长(x1.62) + 质量(x1.12 baseline) 提供基础alpha, "
    "prod* 低波因子 提供负相关补充信号.\n"
    "P6(0.87) 升级版: 用 yoy_eps_q + dim_quality 替换 prod 内部冗余."
)

_register(
    StrategyMeta(
        name="P13_GrowthQualityLowVol",
        display="成长质量低波 (yoy+dim+prod*)",
        group="production",
        weights=_P13_WEIGHTS,
        description=_P13_DESC,
        factors_needed=_P13_FACTORS,
        holding_periods=["5d", "10d", "20d"],
    )
)


# ═════════════════════════════════════════════════════════════════════════
# Fusion Strategies — 通过 IC/IR 动态加权/风险平价等融合多个因子
# ═════════════════════════════════════════════════════════════════════════

_FUSION_STRATEGIES: dict[str, StrategyMeta] = {
    "F1_ICWeighted": StrategyMeta(
        name="F1_ICWeighted",
        display="IC加权融合 (8因子, 全期IC权重)",
        group="fusion",
        weights={
            "corr_c10_amt20": 1.0,
            "val_pb_amt_corr": 1.0,
            "xa_qvix500_mom10_amt_corr": 1.0,
            "llr_low_corr_amt": 1.0,
            "prod_vwap_vol_combo": 1.0,
            "prod_pv_anomaly_std": 1.0,
            "prod_close_rank_std": 1.0,
            "prod_amp_vol_std": 1.0,
        },
        description=(
            "IC加权融合 — 用全期截面IC均值做权重，"
            "IC高的因子权重高，IC为负的因子被反向。"
            "替代等权组合。"
        ),
        factors_needed=[
            "corr_c10_amt20", "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr", "llr_low_corr_amt",
            "prod_vwap_vol_combo", "prod_pv_anomaly_std",
            "prod_close_rank_std", "prod_amp_vol_std",
        ],
        holding_periods=["5d", "10d", "20d"],
    ),
    "F2_IRWeighted": StrategyMeta(
        name="F2_IRWeighted",
        display="IR加权融合 (8因子, 稳定性优先)",
        group="fusion",
        weights={
            "corr_c10_amt20": 1.0,
            "val_pb_amt_corr": 1.0,
            "xa_qvix500_mom10_amt_corr": 1.0,
            "llr_low_corr_amt": 1.0,
            "prod_vwap_vol_combo": 1.0,
            "prod_pv_anomaly_std": 1.0,
            "prod_close_rank_std": 1.0,
            "prod_amp_vol_std": 1.0,
        },
        description=(
            "IR加权融合 — 用IC均值/IC标准差的比值做权重，"
            "稳定性高的因子优先。适用于因子IC波动大的市场。"
        ),
        factors_needed=[
            "corr_c10_amt20", "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr", "llr_low_corr_amt",
            "prod_vwap_vol_combo", "prod_pv_anomaly_std",
            "prod_close_rank_std", "prod_amp_vol_std",
        ],
        holding_periods=["5d", "10d", "20d"],
    ),
    "F3_RiskParity": StrategyMeta(
        name="F3_RiskParity",
        display="风险平价融合 (低相关因子等风险贡献)",
        group="fusion",
        weights={
            "corr_c10_amt20": 1.0,
            "val_pb_amt_corr": 1.0,
            "xa_qvix500_mom10_amt_corr": 1.0,
            "llr_low_corr_amt": 1.0,
            "prod_vwap_vol_combo": 1.0,
        },
        description=(
            "风险平价融合 — 每因子贡献相同风险，"
            "通过协方差矩阵近似实现。低相关因子组合效果最佳。"
        ),
        factors_needed=[
            "corr_c10_amt20", "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr", "llr_low_corr_amt",
            "prod_vwap_vol_combo",
        ],
        holding_periods=["10d", "20d"],
    ),
    "F4_RollingIC": StrategyMeta(
        name="F4_RollingIC",
        display="滚动IC加权 (60d动态适应)",
        group="fusion",
        weights={
            "corr_c10_amt20": 1.0,
            "val_pb_amt_corr": 1.0,
            "xa_qvix500_mom10_amt_corr": 1.0,
            "llr_low_corr_amt": 1.0,
            "prod_vwap_vol_combo": 1.0,
            "prod_pv_anomaly_std": 1.0,
            "prod_close_rank_std": 1.0,
            "prod_amp_vol_std": 1.0,
        },
        description=(
            "滚动60d IC加权 — 每期用最近60d的IC均值做权重，"
            "动态适应因子IC时变。与C7_Adaptive_IC同思路。"
        ),
        factors_needed=[
            "corr_c10_amt20", "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr", "llr_low_corr_amt",
            "prod_vwap_vol_combo", "prod_pv_anomaly_std",
            "prod_close_rank_std", "prod_amp_vol_std",
        ],
        holding_periods=["5d", "10d", "20d"],
    ),
}

# ============================================================================
# E1 -- ETF BETA + ALPHA TWO-LAYER
# ============================================================================

_E1_DESC = (
    "ETF+Beta Alpha 两层策略：\n"
    "  Layer 1 - Beta: ETF R²-momentum 轮动 → Top-3 行业\n"
    "  Layer 2 - Alpha: HS300 个股 R²-momentum → 行业内 Top-5 选股\n"
    "  Risk: 个股 -10% 止损\n\n"
    "IS(2020-2024) Sharpe 0.82, MaxDD -21.19%\n"
    "OOS(2025-2026) Sharpe 2.38\n\n"
    "Source: research/etf_to_stock_beta_alpha/"
)

_register(
    StrategyMeta(
        name="E1_ETFBetaAlpha",
        display="ETF轮动+BetaAlpha两层 (HS300选股+止损10%)",
        group="production",
        weights={"etf_r2_momentum_20d": 1.0},
        description=_E1_DESC,
        factors_needed=[],
        holding_periods=["20d"],
    )
)


def get_fusion_strategies() -> dict[str, StrategyMeta]:
    """获取所有融合策略。"""
    return dict(_FUSION_STRATEGIES)


def get_production_strategies() -> dict[str, StrategyMeta]:
    """Get all production strategies (alias of PRODUCTION_STRATEGIES)."""
    return dict(PRODUCTION_STRATEGIES)


def get_production_factor_expressions() -> dict[str, str]:
    """Get the QuantGPT alpha expressions for all production factors.

    Returns mapping of internal factor name -> expression string.
    """
    _P7_EXPRESSIONS = {
        "prod_market_cap_inv": "小市值因子: rank(-1 * circ_mv)  [已在 FactorRegistry 注册]",
    }
    _P10_EXPRESSIONS = {
        "F_SCORE": "Piotroski质量评分: F_SCORE (0-13, 高=好)  [已在 FactorRegistry 注册]",
        "prod_pb_inv": "低PB筛选: rank(-1 * pb_ratio)  [已在 FactorRegistry 注册]",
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




# ── Prod-* core factors ──
# prod_pv_anomaly_std + prod_vwap_vol_combo are kept as representative prod_* factors.
# The other 3 (prod_amt_std, prod_indneut_ret_amt_std, prod_intraday_ret_std) were removed
# due to near-perfect correlation (>0.5) with the two kept factors.
# See scripts/backtest_H1_H2.py for validation data.

__all__ = [
    "PRODUCTION_STRATEGIES",
    "get_production_factor_expressions",
    "get_production_strategies",
]
