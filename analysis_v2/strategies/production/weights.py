"""Production strategy weights — single source of truth.

All weights, expressions, and descriptions for P1-P13, C1-C7, E1 strategies.
"""

from __future__ import annotations

from dataclasses import dataclass

from analysis_v2.backtesting.risk_stop_loss import StopLossConfig


@dataclass
class ProductionEntry:
    name: str
    display: str
    group: str
    weights: dict[str, float]
    description: str
    holding_periods: list[str] | None = None
    expressions: dict[str, str] | None = None
    stop_loss: StopLossConfig | None = None


# ════════════════════════════════════════════════════════════════════════════
# P1 — CONCENTRATED V1 (4 short-vol factors, equal-weight)
# ════════════════════════════════════════════════════════════════════════════

_P1_EXPRESSIONS = {
    "prod_pv_anomaly_std": "价量异动Std: -1 * ts_std(negate(zscore(close/open-1)+zscore(close)), 15)",
    "prod_vol_mean_decline": "成交量均值下降: -1 * rank(ts_av_diff(adv60, 20))",
    "prod_close_rank_std": "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
    "prod_amp_vol_std": "振幅成交额Std: -1 * ts_std(negate(zscore(volume)+zscore(close)), 13)",
}

# ════════════════════════════════════════════════════════════════════════════
# P3 — CONCENTRATED V3 (4 short-vol + 2 non-vol, equal-weight)
# ════════════════════════════════════════════════════════════════════════════

_P3_EXPRESSIONS = dict(_P1_EXPRESSIONS)
_P3_EXPRESSIONS.update(
    {
        "prod_reversal_5d": "反转事件_5d: rank(-1 * ts_sum(returns, 5))",
        "prod_low_turnover_20d": "低换手率_20d: rank(-1 * ts_mean(volume / adv20, 20))",
    }
)

# ════════════════════════════════════════════════════════════════════════════
# P4 — BEST_V5 (21 factors, mixed weight 0.04/0.06)
# ════════════════════════════════════════════════════════════════════════════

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

# ════════════════════════════════════════════════════════════════════════════
# P5 — CLEAN_V1 (10 diversified factors from BEST_V5 dedup)
# ════════════════════════════════════════════════════════════════════════════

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

# ════════════════════════════════════════════════════════════════════════════
# P6 — SECOND SALARY V1 (4 stable factors)
# ════════════════════════════════════════════════════════════════════════════

_P6_EXPRESSIONS = {
    "prod_low_close_var": "低收盘价方差: rank(-1 * Vari(close, 20))",
    "prod_low_volume_var": "低成交量方差: rank(-1 * Vari(volume, 20))",
    "prod_low_turnover_20d": "低换手率_20d: rank(-1 * ts_mean(volume / adv20, 20))",
    "prod_close_rank_std": "收盘价排名Std: -1 * rank(ts_std(rank(close), 15))",
}

# ════════════════════════════════════════════════════════════════════════════
# P11 — DIVIDEND + LOW-VOL expressions
# ════════════════════════════════════════════════════════════════════════════

_P11_EXPRESSIONS = {
    "f_score": "Piotroski质量评分: F_SCORE (0-13, 高=好) — 9因子综合质量评估",
    "cfp": "现金流/价格比: operating_cf / market_cap — 价值+质量代理",
    "bps": "每股净资产: book_value / shares — 安全边际指标",
    "tata": "总应计利润/总资产: (Δ流动资产-Δ现金-Δ流动负债+Δ短期借款-折旧) / 总资产 — 盈余质量",
    "gs_ret_std_20": "20日收益波动率: ts_std(return, 20) — 低波因子",
    "beta_raw": "市场Beta: 60日收益率对市场收益率回归斜率 — 系统风险暴露",
    "liquidity_amihud": "Amihud非流动性: mean(|return| / volume) — 流动性风险溢价",
}

# ════════════════════════════════════════════════════════════════════════════
# P12 — GrowthDefenseOpt expressions
# ════════════════════════════════════════════════════════════════════════════

_P12_EXPRESSIONS = {
    "yoy_eps_q": "EPS同比增长率 (季频财务因子, FactorRegistry注册)",
    "dim_quality": "质量复合: defense_profitability + defense_quality_raw + defense_price_stability",
}

# ════════════════════════════════════════════════════════════════════════════
# P14 — IntGrowthV1 (triple orthogonal alpha, merged from ml-side Phase 5)
# ════════════════════════════════════════════════════════════════════════════

_P14_WEIGHTS = {
    "prod_low_close_var": 0.30 / 3,
    "prod_low_volume_var": 0.25 / 3,
    "prod_low_turnover_20d": 0.25 / 3,
    "prod_close_rank_std": 0.20 / 3,
    "yoy_eps_q": 1.0 / 3,
    "dim_quality": 0.5 / 3,
    "defense_profitability": 0.5 / 3,
}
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
    "  1. P6 low-vol (4 factors)\n  2. YoyOnly growth: yoy_eps_q\n"
    "  3. GrowthDefense quality: dim_quality + defense_profitability\n\n"
    "Backtest (2018-2025, Top30, 20d, 3bp cost):\n"
    "  Sharpe=1.272, AnnRet=+49.46%, MDD=-42.97%, WinRate=55.3%, IR=9.94.\n"
    "Data note: yoy_eps_q/dim_quality/defense_profitability valid from 2024-01;\n"
    "pre-2023 composite is NaN (holds cash). True effective sample 2024-01→2025-12.\n"
    "Source: task07_integrated_portfolios, task08_integrated_evolved (2026-07)"
)

# ════════════════════════════════════════════════════════════════════════════
# ALL PRODUCTION ENTRIES — table
# ════════════════════════════════════════════════════════════════════════════

ALL_PRODUCTION: list[ProductionEntry] = [
    # ── P1 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P1_ConcentratedV1",
        display="集中V1 (4短波因子等权)",
        group="production",
        weights={
            "prod_pv_anomaly_std": 1 / 4,
            "prod_vol_mean_decline": 1 / 4,
            "prod_close_rank_std": 1 / 4,
            "prod_amp_vol_std": 1 / 4,
        },
        description="CONCENTRATED V1/V2: 4 validated short-vol factors on CSI1000, "
        "top 20 equal-weight. OOS composite IC=0.043, LS Sharpe=1.92.\n\n"
        "Risk: stop_loss=-0.15, dd_cash_start=-0.08, dd_cash_peak=-0.15, "
        "max_cash=0.5, position_limit=20, max_single_weight=0.10. "
        "Rebalance: every 20 trading days, VWAP over first 30 min, slippage=0.2%/side.",
        holding_periods=["5d", "10d", "20d"],
        expressions=_P1_EXPRESSIONS,
    ),
    # ── P2 (same weights as P1) ─────────────────────────────────────────
    ProductionEntry(
        name="P2_ConcentratedV2",
        display="集中V2 (4短波因子+风控)",
        group="production",
        weights={
            "prod_pv_anomaly_std": 1 / 4,
            "prod_vol_mean_decline": 1 / 4,
            "prod_close_rank_std": 1 / 4,
            "prod_amp_vol_std": 1 / 4,
        },
        description="CONCENTRATED V2: P1 factors with additional risk control.\n\n"
        "V2 extends V1 with: paper trading checklist (8 items), "
        "live_trading_criteria. Backtest: 22.6% ann, 0.76 Sharpe, -66% MDD.\n\n"
        "Risk: stop_loss=-0.15, dd_cash_start=-0.08, dd_cash_peak=-0.15, "
        "max_cash=0.5, position_limit=20, max_single_weight=0.10. "
        "Rebalance: every 20 trading days.",
        holding_periods=["5d", "10d", "20d"],
        expressions=_P1_EXPRESSIONS,
    ),
    # ── P3 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P3_ConcentratedV3",
        display="集中V3 (6因子等权)",
        group="production",
        weights={
            "prod_pv_anomaly_std": 1 / 6,
            "prod_vol_mean_decline": 1 / 6,
            "prod_close_rank_std": 1 / 6,
            "prod_amp_vol_std": 1 / 6,
            "prod_reversal_5d": 1 / 6,
            "prod_low_turnover_20d": 1 / 6,
        },
        description="CONCENTRATED V3: 6 factors (4 short-vol + 2 non-vol) on CSI1000, "
        "top 20 equal-weight. Non-vol diversification: 反转事件_5d IC=0.064, "
        "低换手率_20d IC=0.036.",
        holding_periods=["5d", "10d", "20d"],
        expressions=_P3_EXPRESSIONS,
    ),
    # ── P4 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P4_BestV5",
        display="最佳V5 (21因子混合权重)",
        group="production",
        weights={
            "prod_pv_anomaly_std": 0.04,
            "prod_vol_mean_decline": 0.04,
            "prod_close_rank_std": 0.04,
            "prod_vwap_price_std": 0.04,
            "prod_pv_neg_corr_10d": 0.04,
            "prod_amp_vol_std": 0.04,
            "prod_delta_pv_neg_corr": 0.04,
            "prod_close_std": 0.04,
            "prod_ret_amt_std": 0.04,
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
        },
        description="BEST_V5: 21 factors (dropped 3 redundant). "
        "19 factors horizon=5 (weight 0.04), 2 factors horizon=60 (weight 0.06). "
        "Pool=csi1000.",
        holding_periods=["5d", "20d"],
        expressions=_P4_EXPRESSIONS,
    ),
    # ── P5 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P5_CleanV1",
        display="精简V1 (10去冗余因子等权)",
        group="production",
        weights={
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
        },
        description="CLEAN_V1: 10 diversified factors from BEST_V5 deduplication. "
        "Equal weight 0.10. Pool=csi1000, horizon=5.",
        holding_periods=["5d", "10d", "20d"],
        expressions=_P5_EXPRESSIONS,
    ),
    # ── P6 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P6_SecondSalaryV1",
        display="第二工资V1 (4稳定因子+2%止盈)",
        group="production",
        weights={
            "prod_low_close_var": 0.30,
            "prod_low_volume_var": 0.25,
            "prod_low_turnover_20d": 0.25,
            "prod_close_rank_std": 0.20,
        },
        description="SECOND SALARY V1: months when you expect positive returns. "
        "4 stable factors on CSI1000, top-30 equal-weight. "
        "No stop-loss. 2% take-profit.\n\n"
        "Risk: stop_loss=null, take_profit=0.02, dd_cash_start=-0.12, "
        "dd_cash_peak=-0.20, max_cash=0.30, position_limit=30, max_single_weight=0.05. "
        "Rebalance: every 20 trading days. Pool=csi1000.",
        holding_periods=["20d"],
        expressions=_P6_EXPRESSIONS,
    ),
    # ── P6v2 (same weights as P6) ───────────────────────────────────────
    ProductionEntry(
        name="P6v2_V5RiskControl",
        display="第二工资V2 (P6+V5风控层)",
        group="production",
        weights={
            "prod_low_close_var": 0.30,
            "prod_low_volume_var": 0.25,
            "prod_low_turnover_20d": 0.25,
            "prod_close_rank_std": 0.20,
        },
        description="SECOND SALARY V2: P6 base + V5-style risk control overlay.\n\n"
        "Adds 3 risk layers:\n"
        "  Layer 1 (breadth filter): when market breadth < 0.35 → reduce position to 60%.\n"
        "  Layer 2 (stop-loss): individual position stop at -8%.\n"
        "  Layer 3 (take-profit): 2% take-profit (inherited from P6).\n\n"
        "Risk: stop_loss=-0.08, take_profit=0.02, breadth_min=0.35, breadth_cash=0.40",
        holding_periods=["20d"],
        expressions=_P6_EXPRESSIONS,
    ),
    # ── P7 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P7_SizePremium",
        display="市值因子P7 (小市值+1/4月空仓)",
        group="production",
        weights={"prod_market_cap_inv": 1.0},
        description="MARKET CAP SIZE PREMIUM: Pure size factor with calendar timing.\n\n"
        "prod_market_cap_inv = rank(-1 * circ_mv). IC=+0.0114, hit rate=54.4%.\n"
        "Calendar timing (JQ #47562): January + April → switch to cash.\n\n"
        "Risk: position_limit=10, max_single_weight=0.20, "
        "calendar_cash_months=[1,4]. "
        "Rebalance: weekly (every Tuesday). Pool=all-A (ex-ST/ex-688).",
        holding_periods=["5d"],
    ),
    # ── P10 ─────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P10_QualityValue",
        display="质量+价值P10 (F_SCORE+PB筛选)",
        group="production",
        weights={"f_score": 0.50, "prod_pb_inv": 0.50},
        description="QUALITY + VALUE COMBO: RFScore7-style F_SCORE top-decile + PB-bottom-decile screen.\n\n"
        "Validated 2023-2026: F_SCORE top10% + PB bottom10%: 21.68% ann, 1.04 Sharpe. "
        "F_SCORE IC=+0.035 (IR=9.70), -PB IC=+0.066 (IR=11.90).\n\n"
        "Mechanism: Step 1: Rank by F_SCORE. Step 2: Keep top decile. "
        "Step 3: Rank by PB ascending. Step 4: Take bottom decile.\n\n"
        "Risk: stop_loss=-0.10, position_limit=20, max_single_weight=0.08. "
        "Rebalance: monthly. Pool=csi800.",
        holding_periods=["20d"],
    ),
    # ── P11 ─────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P11_DividendLowVol",
        display="分红低波P11 (7因子等权, 正交alpha)",
        group="production",
        weights={
            "f_score": 1 / 7,
            "cfp": 1 / 7,
            "bps": 1 / 7,
            "tata": 1 / 7,
            "gs_ret_std_20": 1 / 7,
            "beta_raw": 1 / 7,
            "liquidity_amihud": 1 / 7,
        },
        description="DIVIDEND + LOW-VOL ORTHOGONAL ALPHA: Pure cross-sectional factor composite "
        "with near-zero correlation to P1-P6 technical strategies.\n\n"
        "7 factors from 2 orthogonal families:\n"
        "  Dividend/Quality (4): f_score + cfp + bps + tata\n"
        "  Low-Vol/Defensive (3): gs_ret_std_20 + beta_raw + liquidity_amihud\n\n"
        "Validated 2023-2026: Mean IC=+0.024, IR=5.96, LS Sharpe=2.61, "
        "|IC corr| with P1-P6: 0.25.\n\n"
        "Construction: cross-sectional rank-standardize → equal-weight composite → Top-K.\n\n"
        "Risk: position_limit=20, max_single_weight=0.08. "
        "Rebalance: every 20 trading days. Pool=all-A (ex-ST/ex-688).",
        holding_periods=["20d"],
        expressions=_P11_EXPRESSIONS,
    ),
    # ── P12 ─────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P12_GrowthDefenseOpt",
        display="GrowthDefenseOpt (增长+质量防御优化版)",
        group="production",
        weights={"yoy_eps_q": 0.60, "dim_quality": 0.40},
        description="GrowthDefenseOpt: 增长+质量防御复合因子优化版.\n\n"
        "yoy_eps_q (60%) + dim_quality (40%). Cross-sectional rank-pct standardized.\n\n"
        "Backtest (2024-2026, 5d top-20, 0.3% cost): +26.2% ann, Sharpe=0.97, MDD=-22.3%.\n\n"
        "Limitations: signal degraded in 2025 (Sharpe 0.51 vs 0.97 in 2024), "
        "yoy_eps_q starts 2024-01-08.",
        holding_periods=["5d", "10d", "20d"],
        expressions=_P12_EXPRESSIONS,
    ),
    # ── P13 ─────────────────────────────────────────────────────────────
    ProductionEntry(
        name="P13_GrowthQualityLowVol",
        display="成长质量低波 (yoy+dim+prod*)",
        group="production",
        weights={
            "yoy_eps_q": 0.35,
            "dim_quality": 0.20,
            "prod_amt_std": 0.15,
            "prod_pv_anomaly_std": 0.15,
            "prod_vwap_vol_combo": 0.15,
        },
        description="Growth+Quality+LowVol: yoy_eps_q(35%) + dim_quality(20%) + "
        "prod_amt_std(15%) + prod_pv_anomaly_std(15%) + prod_vwap_vol_combo(15%).\n"
        "Growth (x1.62) + quality (x1.12 baseline) + prod* low-vol complementary signals.",
        holding_periods=["5d", "10d", "20d"],
    ),
    # ── C1 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="C1_VolumeFilter",
        display="成交量过滤择时 (Champion)",
        group="production",
        weights={"__volume_filter__": 1.0},
        description="VOLUME FILTER CHAMPION: Regime-adaptive volume filter strategy. "
        "No factors — filters universe by volume percentile based on market regime. "
        "Validated OOS 2018-2024: 37/37 walk-forward windows positive excess. "
        "Sharpe=1.365 (2025-2026), Excess vs EW=+11.00%.\n\n"
        "Architecture: Layer 1: Price filter. Layer 2: Regime-adaptive volume filter "
        "(bull 5% / normal 15% / bear 40%). Layer 3: 20d rebalance, equal-weight.",
        holding_periods=["20d"],
    ),
    # ── C2 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="C2_EnhancedRegime",
        display="增强版成交量过滤 (双窗口择时)",
        group="production",
        weights={"__volume_filter__": 1.0},
        description="ENHANCED REGIME VOLUME FILTER: Dual-lookback (10d/20d) regime detection "
        "with adaptive volume thresholds. Softer bear filter (25% vs 40%). "
        "Recovery mode and multi-window breadth confirmation.",
        holding_periods=["20d"],
    ),
    # ── C3 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="C3_VFFactor",
        display="成交量过滤+因子排序复合",
        group="production",
        weights={
            "corr_c10_amt20": 0.40,
            "val_pb_amt_corr": 0.35,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "llr_low_corr_amt": 0.05,
        },
        description="COMPOSITE VOLUME FILTER + FACTOR RANKING: Volume filter removes "
        "structural losers, S4_Composite factor ranking selects best risk-adjusted stocks.",
        holding_periods=["5d", "20d"],
    ),
    # ── C4 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="C4_RegimeFactor",
        display="市场状态条件因子模型",
        group="production",
        weights={"__regime_filter__": 1.0},
        description="REGIME CONDITION FACTOR MODEL: Dynamic factor selection based on "
        "4-state market regime (CLUSTER_UPSIDE, ROTATION_SPECULATIVE, "
        "RISK_OFF_DEFENSIVE, CALM). Reference: market_state.py.",
        holding_periods=["20d"],
    ),
    # ── C5 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="C5_RegimeAlphaForge",
        display="市场状态条件因子+AlphaForge动态权重",
        group="production",
        weights={
            "yoy_eps_q": 0.20,
            "corr_c10_amt20": 0.20,
            "val_pb_amt_corr": 0.20,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "dim_quality": 0.20,
        },
        description="REGIME CONDITION FACTOR MODEL WITH ALPHAFORGE: 5 verified alpha families "
        "(growth, value, quality, momentum, low-vol) with per-regime weight allocation. "
        "AlphaForge: trailing 60d IC blended 70/30 with regime priors.",
        holding_periods=["20d"],
    ),
    # ── C6 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="C6_CompositeAlpha",
        display="复合Alpha (5因子等权, 5大alpha家族)",
        group="production",
        weights={
            "yoy_eps_q": 0.20,
            "corr_c10_amt20": 0.20,
            "val_pb_amt_corr": 0.20,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "dim_quality": 0.20,
        },
        description="COMPOSITE ALPHA: 5-factor equal-weight baseline from five verified alpha families. "
        "Serves as diversified 'no-regime-bet' baseline.",
        holding_periods=["20d"],
    ),
    # ── C7 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="C7_RegimeAdaptiveAlpha",
        display="自适应Alpha (5因子+状态+AlphaForge动态权重)",
        group="production",
        weights={
            "corr_c10_amt20": 0.25,
            "dim_quality": 0.25,
            "val_pb_amt_corr": 0.25,
            "xa_qvix500_mom10_amt_corr": 0.25,
        },
        description="REGIME ADAPTIVE MULTI-FAMILY ALPHA (RAMA): 3-layer architecture. "
        "Layer 1: Regime detection (QUIET_UP/QUIET_NORMAL/HIGH_VOL/BEAR). "
        "Layer 2: AlphaForge dynamic weight blending (70% IC + 30% regime prior). "
        "Layer 3: Top-K equal-weight selection.",
        holding_periods=["5d", "10d", "20d"],
    ),
    # ── C7_Adaptive ─────────────────────────────────────────────────────
    ProductionEntry(
        name="C7_Adaptive",
        display="自适应Regime复合 (逐日)",
        group="production",
        weights={
            "corr_c10_amt20": 0.25,
            "dim_quality": 0.25,
            "val_pb_amt_corr": 0.25,
            "xa_qvix500_mom10_amt_corr": 0.25,
        },
        description="REGIME ADAPTIVE COMPOSITE (per-date): Time-series backtesting variant of C7. "
        "Same families + regime priors, applied per-date via build_adaptive_composite() "
        "for no lookahead bias.",
        holding_periods=["5d", "10d", "20d"],
    ),
    # ── C7_Adaptive_IC ──────────────────────────────────────────────────
    ProductionEntry(
        name="C7_Adaptive_IC",
        display="自适应Regime+AlphaForge (逐日+IC动态权重)",
        group="production",
        weights={
            "corr_c10_amt20": 0.25,
            "dim_quality": 0.25,
            "val_pb_amt_corr": 0.25,
            "xa_qvix500_mom10_amt_corr": 0.25,
        },
        description="REGIME ADAPTIVE COMPOSITE WITH ALPHAFORGE IC (per-regime-cluster): "
        "Same as C7_Adaptive but with dynamic IC blending at each regime transition. "
        "70% trailing 60d IC + 30% regime prior, softmax normalization.",
        holding_periods=["5d", "10d", "20d"],
    ),
    # ── E1 ──────────────────────────────────────────────────────────────
    ProductionEntry(
        name="E1_ETFBetaAlpha",
        display="ETF轮动+BetaAlpha两层 (HS300选股+止损10%)",
        group="production",
        weights={"etf_r2_momentum_20d": 1.0},
        description="ETF+Beta Alpha 两层策略："
        "Layer 1 - Beta: ETF R²-momentum 轮动 → Top-3 行业. "
        "Layer 2 - Alpha: HS300 个股 R²-momentum → 行业内 Top-5 选股. "
        "Risk: 个股 -10% 止损. "
        "IS(2020-2024) Sharpe=0.82, MaxDD=-21.19%. OOS(2025-2026) Sharpe=2.38.",
        holding_periods=["20d"],
    ),
    # ── P14 — IntGrowthV1 (merged from ml-side; ADR-0009 Phase 5) ────────
    #   P6 low-vol (1/3) + YoyOnly earnings (1/3) + GrowthDefense quality (1/3)
    ProductionEntry(
        name="P14_IntGrowthV1",
        display="三核集成版 P6+Yoy+Growth (等权20d)",
        group="integrated",
        weights=dict(_P14_WEIGHTS),
        description=_P14_DESC,
        holding_periods=["20d"],
        expressions=dict(_P14_EXPRESSIONS),
    ),
    ProductionEntry(
        name="P14a_IntGrowthV1_LowFreq",
        display="三核集成低频版 (40d调仓)",
        group="integrated",
        weights=dict(_P14_WEIGHTS),
        description=(
            "INTEGRATED TRIPLE CORE LOW-FREQ: P14 base + 40d rebalance.\n\n"
            "Same 7 factors as P14_IntGrowthV1, but rebalanced every 40 trading "
            "days.\n\nBacktest (2018-2025, Top30, 40d, 3bp cost):\n"
            "  Sharpe=1.288, AnnRet=+50.71%, MDD=-42.97% — best in task08 "
            "variants. Turnover reduced by ~50% vs 20d base.\n\n"
            "Source: task08_integrated_evolved variant C (2026-07)"
        ),
        holding_periods=["40d"],
        expressions=dict(_P14_EXPRESSIONS),
    ),
    ProductionEntry(
        name="P14b_IntGrowthV1_Trend",
        display="三核集成趋滤版 (HS300 MA60)",
        group="integrated",
        weights=dict(_P14_WEIGHTS),
        description=(
            "INTEGRATED TRIPLE CORE TREND-FILTERED: P14 base + HS300 MA60 trend "
            "filter.\n\nSame 7 factors as P14_IntGrowthV1, but when HS300 closes "
            "below 60-day MA, position reduces to cash. Reduces MDD from -42.97% "
            "to -36.82% (-6.15pp).\n\nBacktest (2018-2025, Top30, 20d, 3bp cost):\n"
            "  Sharpe=1.254, AnnRet=+52.28%, MDD=-36.82%, WinRate=55.9%\n"
            "  Active days: 665/1798 (37%) — filter active 63% of time.\n\n"
            "Caveat: small active sample, may underperform in choppy markets.\n"
            "Source: task08_integrated_evolved variant A (2026-07)"
        ),
        holding_periods=["20d"],
        expressions=dict(_P14_EXPRESSIONS),
    ),
]

STRATEGY_BY_NAME: dict[str, ProductionEntry] = {e.name: e for e in ALL_PRODUCTION}

# ════════════════════════════════════════════════════════════════════════════
# Stop-loss overlay — structured per-strategy risk config (ADR-0009 Phase 5:
# merged from the former ml-side production_strategies._STOP_LOSS_BY_NAME so
# strategies/ is the single faithful source; consumed by backtesting engines).
# ════════════════════════════════════════════════════════════════════════════

_STOP_LOSS_BY_NAME: dict[str, StopLossConfig] = {
    "P1_ConcentratedV1": StopLossConfig(0.15, portfolio_max_drawdown_pct=0.15),
    "P2_ConcentratedV2": StopLossConfig(0.15, portfolio_max_drawdown_pct=0.15),
    "P3_ConcentratedV3": StopLossConfig(0.15, portfolio_max_drawdown_pct=0.15),
    "P4_BestV5": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "P5_CleanV1": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "P6_SecondSalaryV1": StopLossConfig(0.15, portfolio_max_drawdown_pct=0.20),
    "P6v2_V5RiskControl": StopLossConfig(0.08, portfolio_max_drawdown_pct=0.30),
    "P7_SizePremium": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "P10_QualityValue": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.20),
    "P11_DividendLowVol": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "P12_GrowthDefenseOpt": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.20),
    "P14_IntGrowthV1": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.20),
    "P14a_IntGrowthV1_LowFreq": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.20),
    "P14b_IntGrowthV1_Trend": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.20),
    "C1_VolumeFilter": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "C2_EnhancedRegime": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "C3_VFFactor": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "C4_RegimeFactor": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "C5_RegimeAlphaForge": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "C6_CompositeAlpha": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "C7_RegimeAdaptiveAlpha": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "C7_Adaptive": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    "C7_Adaptive_IC": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
    # strategies/-only entries (no former ml stop-loss) — assigned defaults
    # matching their nearest siblings so the whole production set is uniformly
    # risk-managed (ADR-0009 Phase 5 convergence).
    "P13_GrowthQualityLowVol": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.20),
    "E1_ETFBetaAlpha": StopLossConfig(0.10, portfolio_max_drawdown_pct=0.15),
}

for _entry in ALL_PRODUCTION:
    if _entry.stop_loss is None and _entry.name in _STOP_LOSS_BY_NAME:
        _entry.stop_loss = _STOP_LOSS_BY_NAME[_entry.name]

# ════════════════════════════════════════════════════════════════════════════
# Expressions registry
# ════════════════════════════════════════════════════════════════════════════

_P7_EXPRESSIONS: dict[str, str] = {
    "prod_market_cap_inv": "小市值因子: rank(-1 * circ_mv) [已在 FactorRegistry 注册]",
}

_P10_EXPRESSIONS: dict[str, str] = {
    "F_SCORE": "Piotroski质量评分: F_SCORE (0-13, 高=好) [已在 FactorRegistry 注册]",
    "prod_pb_inv": "低PB筛选: rank(-1 * pb_ratio) [已在 FactorRegistry 注册]",
}

# Extra expressions merged from ml-side (ADR-0009 Phase 5); referenced by
# P4/P5 variants whose weights already live in ALL_PRODUCTION entries above.
_EXTRA_EXPRESSIONS: dict[str, str] = {
    "prod_amt_std": "成交额Std: -1 * rank(ts_std(amount, 10))",
    "prod_indneut_ret_amt_std": (
        "IndNeut收益额Std: rank(indneutralize(-ts_std(ret*amount, 10), industry))"
    ),
    "prod_intraday_ret_std": "日内收益Std: -1 * rank(ts_std(close/open-1, 15))",
}

_ALL_EXPRESSIONS: dict[str, str] = {}
for entry in ALL_PRODUCTION:
    if entry.expressions:
        _ALL_EXPRESSIONS.update(entry.expressions)
_ALL_EXPRESSIONS.update(_P7_EXPRESSIONS)
_ALL_EXPRESSIONS.update(_P10_EXPRESSIONS)
_ALL_EXPRESSIONS.update(_EXTRA_EXPRESSIONS)


def get_production_factor_expressions() -> dict[str, str]:
    return dict(sorted(_ALL_EXPRESSIONS.items()))


# ════════════════════════════════════════════════════════════════════════════
# Per-regime weight tables (for C5 variants)
# ════════════════════════════════════════════════════════════════════════════

C5_PER_REGIME_WEIGHTS: dict[str, dict[str, float]] = {
    "CLUSTER_UPSIDE": {
        "xa_qvix500_mom10_amt_corr": 0.30,
        "yoy_eps_q": 0.30,
        "val_pb_amt_corr": 0.20,
        "dim_quality": 0.10,
        "corr_c10_amt20": 0.10,
    },
    "CALM": {
        "yoy_eps_q": 0.20,
        "corr_c10_amt20": 0.20,
        "val_pb_amt_corr": 0.20,
        "xa_qvix500_mom10_amt_corr": 0.20,
        "dim_quality": 0.20,
    },
    "RISK_OFF": {
        "dim_quality": 0.30,
        "corr_c10_amt20": 0.25,
        "yoy_eps_q": 0.20,
        "val_pb_amt_corr": 0.15,
        "xa_qvix500_mom10_amt_corr": 0.10,
    },
    "ROTATION": {
        "dim_quality": 0.30,
        "val_pb_amt_corr": 0.25,
        "corr_c10_amt20": 0.20,
        "xa_qvix500_mom10_amt_corr": 0.15,
        "yoy_eps_q": 0.10,
    },
}


__all__ = [
    "ALL_PRODUCTION",
    "C5_PER_REGIME_WEIGHTS",
    "STRATEGY_BY_NAME",
    "ProductionEntry",
    "get_production_factor_expressions",
]
