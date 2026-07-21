"""JQ Strategy Registry — all 71 strategies from webcli/jqtest.

Auto-generated from /tmp/gen_jq_strategies.py.
Each strategy has real factor weights extracted from its strategy.py file.
Custom strategies have best-guess approximation weights.

Usage::

    from analysis_v2.strategies.jq.original import (
        JQ_STRATEGIES, JQ_STRATEGY_NAMES,
        get_jq_weights, get_jq_strategies_by_pool,
    )

"""

from __future__ import annotations

from typing import Any

from analysis_v2.strategies.config import StrategyMeta


# ═════════════════════════════════════════════════════════════════════════
# JQ Strategy Definitions — All 71 Strategies with Extracted/Aproximated Weights
# ═════════════════════════════════════════════════════════════════════════


JQ_WEIGHT_STRATEGIES: dict[str, StrategyMeta] = {
    "alpha_zoo_top3_csi1000": StrategyMeta(
        name="alpha_zoo_top3_csi1000",
        display="Alpha Zoo Top3 Csi1000",
        group="jq_csi1000",
        weights={"value_flow": 1.0, "flow_reversal": 1.0, "turnover_limit": 1.0},
        description="JQ strategy: alpha_zoo_top3_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['value_flow', 'flow_reversal', 'turnover_limit'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "b_group_fundamental": StrategyMeta(
        name="b_group_fundamental",
        display="B Group Fundamental",
        group="jq",
        weights={"profit": 0.3, "value": 0.3, "growth": 0.25, "analyst": 0.15},
        description="JQ strategy: b_group_fundamental (全A, top=25, reb=None, weights=normalized)",
        factors_needed=['profit', 'value', 'growth', 'analyst'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "contrarian_smallcap_csi1000": StrategyMeta(
        name="contrarian_smallcap_csi1000",
        display="Contrarian Smallcap Csi1000",
        group="jq_csi1000",
        weights={"rev_5d": 0.35, "rev_20d": 0.2, "small_cap": 0.3, "low_amount": 0.15},
        description="JQ strategy: contrarian_smallcap_csi1000 (CSI1000, top=20, reb=monthly_day1, weights=normalized)",
        factors_needed=['rev_5d', 'rev_20d', 'small_cap', 'low_amount'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "crossflow_rzye_hsgt_csi1000": StrategyMeta(
        name="crossflow_rzye_hsgt_csi1000",
        display="Crossflow Rzye Hsgt Csi1000",
        group="jq_csi1000",
        weights={"margin_delta": 1.0, "hsgt_delta": 1.0, "short_rev": 1.0, "low_amount": 1.0, "small_cap": 1.0},
        description="JQ strategy: crossflow_rzye_hsgt_csi1000 (CSI1000, top=20, reb=monthly_day1, weights=normalized)",
        factors_needed=['margin_delta', 'hsgt_delta', 'short_rev', 'low_amount', 'small_cap'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "dividend_lowvol_hs300": StrategyMeta(
        name="dividend_lowvol_hs300",
        display="Dividend Lowvol Hs300",
        group="jq_hs300",
        weights={"dividend": 0.4, "low_vol": 0.3, "ep": 0.3},
        description="JQ strategy: dividend_lowvol_hs300 (HS300, top=25, reb=monthly_day1, weights=normalized)",
        factors_needed=['dividend', 'low_vol', 'ep'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "final_alpha_v6_mpc_pe_csi500": StrategyMeta(
        name="final_alpha_v6_mpc_pe_csi500",
        display="Final Alpha V6 Mpc Pe Csi500",
        group="jq_csi500",
        weights={"mpc_pe": 0.25, "margin_repay": 0.1, "north_div": 0.1, "value_pb": 0.05, "calendar_total": 0.2, "month_end": 0.15, "pre_holiday": 0.05, "cash": 0.3},
        description="JQ strategy: final_alpha_v6_mpc_pe_csi500 (CSI500, top=30, reb=monthly_day1, weights=normalized)",
        factors_needed=['mpc_pe', 'margin_repay', 'north_div', 'value_pb', 'calendar_total', 'month_end', 'pre_holiday', 'cash'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "final_alpha_v7_csi1000": StrategyMeta(
        name="final_alpha_v7_csi1000",
        display="Final Alpha V7 Csi1000",
        group="jq_csi1000",
        weights={"mpc": 1.0, "mpc_voladj": 1.0, "mpc_pe_voladj": 1.0, "roe_reversal": 1.0, "bps_indneut": 1.0, "np_skew": 1.0},
        description="JQ strategy: final_alpha_v7_csi1000 (CSI1000, top=30, reb=monthly_day1, weights=normalized)",
        factors_needed=['mpc', 'mpc_voladj', 'mpc_pe_voladj', 'roe_reversal', 'bps_indneut', 'np_skew'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "final_alpha_v7_csi500": StrategyMeta(
        name="final_alpha_v7_csi500",
        display="Final Alpha V7 Csi500",
        group="jq_csi500",
        weights={"value": 1.0, "profit": 1.0, "flow": 1.0, "reversal": 1.0, "pv_corr": 1.0, "low_vol": 1.0},
        description="JQ strategy: final_alpha_v7_csi500 (CSI500, top=30, reb=monthly, weights=normalized)",
        factors_needed=['value', 'profit', 'flow', 'reversal', 'pv_corr', 'low_vol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "fusion_zoo_lhb_crossflow": StrategyMeta(
        name="fusion_zoo_lhb_crossflow",
        display="Fusion Zoo Lhb Crossflow",
        group="jq",
        weights={"low_vol": 0.5, "lhb_sentiment": 0.25, "cross_flow": 0.25},
        description="JQ strategy: fusion_zoo_lhb_crossflow (全A, top=25, reb=None, weights=normalized)",
        factors_needed=['low_vol', 'lhb_sentiment', 'cross_flow'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "high_return_csi1000": StrategyMeta(
        name="high_return_csi1000",
        display="High Return Csi1000",
        group="jq_csi1000",
        weights={"flow": 0.3, "mom": 0.25, "small_cap": 0.25, "vol_break": 0.2},
        description="JQ strategy: high_return_csi1000 (CSI1000, top=25, reb=monthly_day1, weights=normalized)",
        factors_needed=['flow', 'mom', 'small_cap', 'vol_break'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "high_sharpe_csi500": StrategyMeta(
        name="high_sharpe_csi500",
        display="High Sharpe Csi500",
        group="jq_csi500",
        weights={"pv_bivar": 1.0, "vol_decay": 1.0, "vwap_amount": 1.0, "rev_groupz": 1.0, "mom_log": 1.0, "corr_log": 1.0},
        description="JQ strategy: high_sharpe_csi500 (CSI500, top=30, reb=monthly_day1, weights=normalized)",
        factors_needed=['pv_bivar', 'vol_decay', 'vwap_amount', 'rev_groupz', 'mom_log', 'corr_log'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "high_win_rate_csi500": StrategyMeta(
        name="high_win_rate_csi500",
        display="High Win Rate Csi500",
        group="jq_csi500",
        weights={"low_vol": 1.0, "quality": 1.0, "value": 1.0, "cv_stable": 1.0},
        description="JQ strategy: high_win_rate_csi500 (CSI500, top=30, reb=monthly_day1, weights=normalized)",
        factors_needed=['low_vol', 'quality', 'value', 'cv_stable'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "jq_temporal_enhance_backtest": StrategyMeta(
        name="jq_temporal_enhance_backtest",
        display="Jq Temporal Enhance Backtest",
        group="jq",
        weights={"mom": 0.2, "momentum": 0.15, "mom_20d": 0.1, "low_vol": 0.15, "mom_log": 0.1, "money_flow": 0.1, "atr": 0.1, "tvstd": 0.1},
        description="JQ strategy: jq_temporal_enhance_backtest (全A, top=25, reb=None, weights=normalized)",
        factors_needed=['mom', 'momentum', 'mom_20d', 'low_vol', 'mom_log', 'money_flow', 'atr', 'tvstd'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "lhb_buy_rzye_csi1000": StrategyMeta(
        name="lhb_buy_rzye_csi1000",
        display="Lhb Buy Rzye Csi1000",
        group="jq_csi1000",
        weights={"lhb_sentiment": 1.0, "lhb_buy_margin": 1.0, "lhb_1m_margin": 1.0, "cross_flow": 1.0},
        description="JQ strategy: lhb_buy_rzye_csi1000 (CSI1000, top=25, reb=monthly_day1, weights=normalized)",
        factors_needed=['lhb_sentiment', 'lhb_buy_margin', 'lhb_1m_margin', 'cross_flow'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "low_drawdown_defensive_hs300": StrategyMeta(
        name="low_drawdown_defensive_hs300",
        display="Low Drawdown Defensive Hs300",
        group="jq_hs300",
        weights={"low_vol": 0.25, "quality": 0.25, "value": 0.2, "cv_stable": 0.15, "pv_corr": 0.15},
        description="JQ strategy: low_drawdown_defensive_hs300 (HS300, top=25, reb=monthly_day1, weights=normalized)",
        factors_needed=['low_vol', 'quality', 'value', 'cv_stable', 'pv_corr'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "m6_positive_alpha": StrategyMeta(
        name="m6_positive_alpha",
        display="M6 Positive Alpha",
        group="jq",
        weights={"money_flow": 0.3, "tech_break": 0.3, "flow_intensity": 0.2, "low_vol": 0.2},
        description="JQ strategy: m6_positive_alpha (全A, top=0.1, reb=5d, weights=normalized)",
        factors_needed=['money_flow', 'tech_break', 'flow_intensity', 'low_vol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "money_flow_dominant_csi1000": StrategyMeta(
        name="money_flow_dominant_csi1000",
        display="Money Flow Dominant Csi1000",
        group="jq_csi1000",
        weights={"flow_20": 0.3, "reversal": 0.25, "davol": 0.25, "north_flow": 0.2},
        description="JQ strategy: money_flow_dominant_csi1000 (CSI1000, top=25, reb=monthly_day1, weights=normalized)",
        factors_needed=['flow_20', 'reversal', 'davol', 'north_flow'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "moneyflow_atr_davol_csi1000": StrategyMeta(
        name="moneyflow_atr_davol_csi1000",
        display="Moneyflow Atr Davol Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.5, "low_vol": 0.25, "davol": 0.25},
        description="JQ strategy: moneyflow_atr_davol_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['money_flow', 'low_vol', 'davol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "north_smart_money_hs300": StrategyMeta(
        name="north_smart_money_hs300",
        display="North Smart Money Hs300",
        group="jq_hs300",
        weights={"short_rev": 5.0, "hold_mom": 1.0, "hold_change": 1.0, "flow_intensity": 1.0, "value_mom": 1.0, "flow_surge": 1.0, "smart_money": 1.0},
        description="JQ strategy: north_smart_money_hs300 (HS300, top=30, reb=monthly, weights=normalized)",
        factors_needed=['short_rev', 'hold_mom', 'hold_change', 'flow_intensity', 'value_mom', 'flow_surge', 'smart_money'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "pure_momentum_csi500": StrategyMeta(
        name="pure_momentum_csi500",
        display="Pure Momentum Csi500",
        group="jq_csi500",
        weights={"mom_5d": 1.0, "mom_20d": 1.0, "mom_60d": 1.0},
        description="JQ strategy: pure_momentum_csi500 (CSI500, top=30, reb=monthly_day1, weights=normalized)",
        factors_needed=['mom_5d', 'mom_20d', 'mom_60d'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "pure_reversal_csi1000": StrategyMeta(
        name="pure_reversal_csi1000",
        display="Pure Reversal Csi1000",
        group="jq_csi1000",
        weights={"rev_1d": 1.0, "rev_5d": 1.0, "rev_20d": 1.0},
        description="JQ strategy: pure_reversal_csi1000 (CSI1000, top=25, reb=monthly_day1, weights=normalized)",
        factors_needed=['rev_1d', 'rev_5d', 'rev_20d'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_best_v1_csi1000": StrategyMeta(
        name="quantgpt_best_v1_csi1000",
        display="Quantgpt Best V1 Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.5, "low_vol": 0.25, "davol": 0.25},
        description="JQ strategy: quantgpt_best_v1_csi1000 (CSI1000, top=25, reb=None, weights=normalized)",
        factors_needed=['money_flow', 'low_vol', 'davol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_best_v1_hs300": StrategyMeta(
        name="quantgpt_best_v1_hs300",
        display="Quantgpt Best V1 Hs300",
        group="jq_hs300",
        weights={"money_flow": 0.5, "low_vol": 0.25, "davol": 0.25},
        description="JQ strategy: quantgpt_best_v1_hs300 (HS300, top=30, reb=None, weights=normalized)",
        factors_needed=['money_flow', 'low_vol', 'davol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v12_ultimate_csi1000": StrategyMeta(
        name="quantgpt_v12_ultimate_csi1000",
        display="Quantgpt V12 Ultimate Csi1000",
        group="jq_csi1000",
        weights={"flow": 0.25, "atr": 0.15, "mcts": 0.13, "davol": 0.12, "pb": 0.1, "residual": 0.1, "ar": 0.08, "mom": 0.07},
        description="JQ strategy: quantgpt_v12_ultimate_csi1000 (CSI1000, top=25, reb=None, weights=normalized)",
        factors_needed=['flow', 'atr', 'mcts', 'davol', 'pb', 'residual', 'ar', 'mom'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v13_prime_csi1000": StrategyMeta(
        name="quantgpt_v13_prime_csi1000",
        display="Quantgpt V13 Prime Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.3, "atr": 0.25, "pb": 0.15, "ema": 0.1, "mcts": 0.1, "resvol": 0.1},
        description="JQ strategy: quantgpt_v13_prime_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['money_flow', 'atr', 'pb', 'ema', 'mcts', 'resvol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v14_prime_csi1000": StrategyMeta(
        name="quantgpt_v14_prime_csi1000",
        display="Quantgpt V14 Prime Csi1000",
        group="jq_csi1000",
        weights={"flow": 0.35, "atr": 0.25, "pb": 0.15, "mcts": 0.15, "residual": 0.1},
        description="JQ strategy: quantgpt_v14_prime_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['flow', 'atr', 'pb', 'mcts', 'residual'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v15_primeplus_csi1000": StrategyMeta(
        name="quantgpt_v15_primeplus_csi1000",
        display="Quantgpt V15 Primeplus Csi1000",
        group="jq_csi1000",
        weights={"flow": 0.3, "atr": 0.22, "mcts": 0.13, "pb": 0.12, "davol": 0.12, "residual": 0.06, "vroc": 0.05},
        description="JQ strategy: quantgpt_v15_primeplus_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['flow', 'atr', 'mcts', 'pb', 'davol', 'residual', 'vroc'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v16_cleanprime_csi1000": StrategyMeta(
        name="quantgpt_v16_cleanprime_csi1000",
        display="Quantgpt V16 Cleanprime Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.35, "atr": 0.25, "pb": 0.15, "mcts": 0.15, "residual": 0.1},
        description="JQ strategy: quantgpt_v16_cleanprime_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['money_flow', 'atr', 'pb', 'mcts', 'residual'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v17_bestshot_csi1000": StrategyMeta(
        name="quantgpt_v17_bestshot_csi1000",
        display="Quantgpt V17 Bestshot Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.38, "atr": 0.22, "pb": 0.15, "davol": 0.15, "residual": 0.1},
        description="JQ strategy: quantgpt_v17_bestshot_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['money_flow', 'atr', 'pb', 'davol', 'residual'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v18_peak_csi1000": StrategyMeta(
        name="quantgpt_v18_peak_csi1000",
        display="Quantgpt V18 Peak Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.28, "atr": 0.2, "pb": 0.15, "davol": 0.13, "residual": 0.09, "vroc": 0.15},
        description="JQ strategy: quantgpt_v18_peak_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['money_flow', 'atr', 'pb', 'davol', 'residual', 'vroc'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v19_peak_csi1000": StrategyMeta(
        name="quantgpt_v19_peak_csi1000",
        display="Quantgpt V19 Peak Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.28, "atr": 0.2, "pb": 0.15, "davol": 0.13, "residual": 0.09, "vroc": 0.15},
        description="JQ strategy: quantgpt_v19_peak_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['money_flow', 'atr', 'pb', 'davol', 'residual', 'vroc'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v2_real_csi1000": StrategyMeta(
        name="quantgpt_v2_real_csi1000",
        display="Quantgpt V2 Real Csi1000",
        group="jq_csi1000",
        weights={"tvstd": 0.25, "davol": 0.25, "ema": 0.25, "resvol": 0.25},
        description="JQ strategy: quantgpt_v2_real_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['tvstd', 'davol', 'ema', 'resvol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v2_real_hs300": StrategyMeta(
        name="quantgpt_v2_real_hs300",
        display="Quantgpt V2 Real Hs300",
        group="jq_hs300",
        weights={"tvstd": 0.25, "davol": 0.25, "ema": 0.25, "resvol": 0.25},
        description="JQ strategy: quantgpt_v2_real_hs300 (HS300, top=30, reb=monthly, weights=normalized)",
        factors_needed=['tvstd', 'davol', 'ema', 'resvol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v3_real_csi1000": StrategyMeta(
        name="quantgpt_v3_real_csi1000",
        display="Quantgpt V3 Real Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.3, "tvstd": 0.2, "davol": 0.2, "ema": 0.15, "resvol": 0.15, "old_ema_placeholder": 0.25},
        description="JQ strategy: quantgpt_v3_real_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['money_flow', 'tvstd', 'davol', 'ema', 'resvol', 'old_ema_placeholder'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v3_real_hs300": StrategyMeta(
        name="quantgpt_v3_real_hs300",
        display="Quantgpt V3 Real Hs300",
        group="jq_hs300",
        weights={"money_flow": 0.3, "tvstd": 0.2, "davol": 0.2, "ema": 0.15, "resvol": 0.15, "old_ema_placeholder": 0.25},
        description="JQ strategy: quantgpt_v3_real_hs300 (HS300, top=30, reb=monthly, weights=normalized)",
        factors_needed=['money_flow', 'tvstd', 'davol', 'ema', 'resvol', 'old_ema_placeholder'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v4_alpha_csi1000": StrategyMeta(
        name="quantgpt_v4_alpha_csi1000",
        display="Quantgpt V4 Alpha Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.3, "low_vol": 0.2, "davol": 0.15, "pb": 0.15, "reversal": 0.1, "residual": 0.1},
        description="JQ strategy: quantgpt_v4_alpha_csi1000 (CSI1000, top=25, reb=monthly, weights=normalized)",
        factors_needed=['money_flow', 'low_vol', 'davol', 'pb', 'reversal', 'residual'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v5_alpha_csi1000": StrategyMeta(
        name="quantgpt_v5_alpha_csi1000",
        display="Quantgpt V5 Alpha Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.35, "low_vol": 0.2, "davol": 0.15, "pb": 0.15, "reversal": 0.1, "residual": 0.05},
        description="JQ strategy: quantgpt_v5_alpha_csi1000 (CSI1000, top=25, reb=None, weights=normalized)",
        factors_needed=['money_flow', 'low_vol', 'davol', 'pb', 'reversal', 'residual'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v6_alpha_csi1000": StrategyMeta(
        name="quantgpt_v6_alpha_csi1000",
        display="Quantgpt V6 Alpha Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.4, "low_vol": 0.25, "pb": 0.2, "davol": 0.15},
        description="JQ strategy: quantgpt_v6_alpha_csi1000 (CSI1000, top=25, reb=None, weights=normalized)",
        factors_needed=['money_flow', 'low_vol', 'pb', 'davol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v7_alpha_csi1000": StrategyMeta(
        name="quantgpt_v7_alpha_csi1000",
        display="Quantgpt V7 Alpha Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.35, "low_vol": 0.25, "mcts_cv": 0.15, "pb": 0.15, "davol": 0.1},
        description="JQ strategy: quantgpt_v7_alpha_csi1000 (CSI1000, top=25, reb=None, weights=normalized)",
        factors_needed=['money_flow', 'low_vol', 'mcts_cv', 'pb', 'davol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v8_alpha_hs300": StrategyMeta(
        name="quantgpt_v8_alpha_hs300",
        display="Quantgpt V8 Alpha Hs300",
        group="jq_hs300",
        weights={"money_flow": 0.4, "low_vol": 0.3, "mcts_cv": 0.15, "pb": 0.15},
        description="JQ strategy: quantgpt_v8_alpha_hs300 (HS300, top=20, reb=None, weights=normalized)",
        factors_needed=['money_flow', 'low_vol', 'mcts_cv', 'pb'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quantgpt_v9_alpha_csi1000": StrategyMeta(
        name="quantgpt_v9_alpha_csi1000",
        display="Quantgpt V9 Alpha Csi1000",
        group="jq_csi1000",
        weights={"money_flow": 0.35, "mcts_ensemble": 0.3, "low_vol": 0.2, "pb": 0.15},
        description="JQ strategy: quantgpt_v9_alpha_csi1000 (CSI1000, top=25, reb=None, weights=normalized)",
        factors_needed=['money_flow', 'mcts_ensemble', 'low_vol', 'pb'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "regime_k_shape_csi500": StrategyMeta(
        name="regime_k_shape_csi500",
        display="Regime K Shape Csi500",
        group="jq_csi500",
        weights={"low_vol": 1.5, "low_vol_long": 1.0, "quality": 1.8, "value": 1.3, "reversal": 1.2, "cv_stable": 1.0, "momentum": 0.3, "tech_break": 0.5},
        description="JQ strategy: regime_k_shape_csi500 (CSI500, top=30, reb=monthly_day1, weights=normalized)",
        factors_needed=['low_vol', 'low_vol_long', 'quality', 'value', 'reversal', 'cv_stable', 'momentum', 'tech_break'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "rolling_ic_fusion_v4": StrategyMeta(
        name="rolling_ic_fusion_v4",
        display="Rolling Ic Fusion V4",
        group="jq",
        weights={"low_vol": 0.53, "tech_break": 0.29, "money_flow": 0.18},
        description="JQ strategy: rolling_ic_fusion_v4 (全A, top=0.1, reb=None, weights=normalized)",
        factors_needed=['low_vol', 'tech_break', 'money_flow'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "v20_alpha_system": StrategyMeta(
        name="v20_alpha_system",
        display="V20 Alpha System",
        group="jq",
        weights={"low_vol": 0.15, "reversal": 0.17, "flow": 0.22, "momentum": 0.18, "pv_corr": 0.18, "cv_stable": 0.1},
        description="JQ strategy: v20_alpha_system (全A, top=20, reb=None, weights=normalized)",
        factors_needed=['low_vol', 'reversal', 'flow', 'momentum', 'pv_corr', 'cv_stable'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "v8_s2_multi_alpha": StrategyMeta(
        name="v8_s2_multi_alpha",
        display="V8 S2 Multi Alpha",
        group="jq",
        weights={"pb": 0.3, "reversal": 0.25, "tech_break": 0.25, "flow_20": 0.2},
        description="JQ strategy: v8_s2_multi_alpha (全A, top=0.1, reb=None, weights=normalized)",
        factors_needed=['pb', 'reversal', 'tech_break', 'flow_20'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "wq_three_factors": StrategyMeta(
        name="wq_three_factors",
        display="Wq Three Factors",
        group="jq",
        weights={"vwap": 1.0, "volmom": 1.0, "debt": 1.0},
        description="JQ strategy: wq_three_factors (全A, top=25, reb=None, weights=normalized)",
        factors_needed=['vwap', 'volmom', 'debt'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "best_v4_12factors": StrategyMeta(
        name="best_v4_12factors",
        display="Best V4 12Factors",
        group="jq_csi1000",
        weights={"low_vol": 0.25, "cv_stable": 0.25, "pv_corr": 0.25, "tvstd": 0.25},
        description="JQ strategy: best_v4_12factors (CSI1000, top=20, reb=monthly, weights=approximated)",
        factors_needed=['low_vol', 'cv_stable', 'pv_corr', 'tvstd'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "csi1000_lowvol_stable": StrategyMeta(
        name="csi1000_lowvol_stable",
        display="Csi1000 Lowvol Stable",
        group="jq",
        weights={"low_vol": 0.4, "cv_stable": 0.3, "pv_corr": 0.3},
        description="JQ strategy: csi1000_lowvol_stable (全A, top=25, reb=None, weights=approximated)",
        factors_needed=['low_vol', 'cv_stable', 'pv_corr'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "f15_moneyflow": StrategyMeta(
        name="f15_moneyflow",
        display="F15 Moneyflow",
        group="jq",
        weights={"money_flow": 0.4, "flow": 0.3, "flow_intensity": 0.3},
        description="JQ strategy: f15_moneyflow (全A, top=0.1, reb=5d, weights=approximated)",
        factors_needed=['money_flow', 'flow', 'flow_intensity'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "f7_52w_high": StrategyMeta(
        name="f7_52w_high",
        display="F7 52W High",
        group="jq",
        weights={"tech_break": 0.6, "momentum": 0.4},
        description="JQ strategy: f7_52w_high (全A, top=0.1, reb=5d, weights=approximated)",
        factors_needed=['tech_break', 'momentum'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "f7_f15_resonance": StrategyMeta(
        name="f7_f15_resonance",
        display="F7 F15 Resonance",
        group="jq",
        weights={"tech_break": 0.35, "money_flow": 0.35, "flow": 0.3},
        description="JQ strategy: f7_f15_resonance (全A, top=25, reb=5d, weights=approximated)",
        factors_needed=['tech_break', 'money_flow', 'flow'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "fusion_event_v8_sw6": StrategyMeta(
        name="fusion_event_v8_sw6",
        display="Fusion Event V8 Sw6",
        group="jq",
        weights={"low_vol": 0.25, "flow": 0.25, "reversal": 0.25, "pv_corr": 0.25},
        description="JQ strategy: fusion_event_v8_sw6 (全A, top=25, reb=None, weights=approximated)",
        factors_needed=['low_vol', 'flow', 'reversal', 'pv_corr'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "fusion_regime_router": StrategyMeta(
        name="fusion_regime_router",
        display="Fusion Regime Router",
        group="jq",
        weights={"low_vol": 0.2, "momentum": 0.2, "reversal": 0.2, "cv_stable": 0.2, "quality": 0.2},
        description="JQ strategy: fusion_regime_router (全A, top=25, reb=5d, weights=approximated)",
        factors_needed=['low_vol', 'momentum', 'reversal', 'cv_stable', 'quality'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "fusion_s5_v8_lhb": StrategyMeta(
        name="fusion_s5_v8_lhb",
        display="Fusion S5 V8 Lhb",
        group="jq",
        weights={"lhb_sentiment": 0.3, "lhb_buy_margin": 0.25, "flow": 0.25, "small_cap": 0.2},
        description="JQ strategy: fusion_s5_v8_lhb (全A, top=25, reb=5d, weights=approximated)",
        factors_needed=['lhb_sentiment', 'lhb_buy_margin', 'flow', 'small_cap'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "fusion_v4_winners": StrategyMeta(
        name="fusion_v4_winners",
        display="Fusion V4 Winners",
        group="jq",
        weights={"low_vol": 0.25, "flow": 0.25, "money_flow": 0.25, "reversal": 0.25},
        description="JQ strategy: fusion_v4_winners (全A, top=25, reb=monthly, weights=approximated)",
        factors_needed=['low_vol', 'flow', 'money_flow', 'reversal'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "hs300_orthogonal_factors": StrategyMeta(
        name="hs300_orthogonal_factors",
        display="Hs300 Orthogonal Factors",
        group="jq",
        weights={"value": 0.2, "quality": 0.2, "low_vol": 0.2, "momentum": 0.2, "reversal": 0.2},
        description="JQ strategy: hs300_orthogonal_factors (全A, top=30, reb=None, weights=approximated)",
        factors_needed=['value', 'quality', 'low_vol', 'momentum', 'reversal'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "jq_alt_factor_backtest": StrategyMeta(
        name="jq_alt_factor_backtest",
        display="Jq Alt Factor Backtest",
        group="jq",
        weights={"low_vol": 0.2, "davol": 0.2, "pv_corr": 0.2, "reversal": 0.2, "flow": 0.2},
        description="JQ strategy: jq_alt_factor_backtest (全A, top=25, reb=None, weights=approximated)",
        factors_needed=['low_vol', 'davol', 'pv_corr', 'reversal', 'flow'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "jq_best9f_csi1000_k10": StrategyMeta(
        name="jq_best9f_csi1000_k10",
        display="Jq Best9F Csi1000 K10",
        group="jq",
        weights={"low_vol": 0.15, "davol": 0.15, "money_flow": 0.15, "reversal": 0.15, "momentum": 0.1, "pv_corr": 0.1, "cv_stable": 0.1, "flow": 0.05, "small_cap": 0.05},
        description="JQ strategy: jq_best9f_csi1000_k10 (全A, top=25, reb=5d, weights=approximated)",
        factors_needed=['low_vol', 'davol', 'money_flow', 'reversal', 'momentum', 'pv_corr', 'cv_stable', 'flow', 'small_cap'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "jq_sector_rotation": StrategyMeta(
        name="jq_sector_rotation",
        display="Jq Sector Rotation",
        group="jq",
        weights={"momentum": 0.25, "flow": 0.25, "quality": 0.25, "value": 0.25},
        description="JQ strategy: jq_sector_rotation (全A, top=25, reb=None, weights=approximated)",
        factors_needed=['momentum', 'flow', 'quality', 'value'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "jq_temporal_factor_backtest": StrategyMeta(
        name="jq_temporal_factor_backtest",
        display="Jq Temporal Factor Backtest",
        group="jq",
        weights={"momentum": 0.2, "reversal": 0.2, "low_vol": 0.2, "flow": 0.2, "davol": 0.2},
        description="JQ strategy: jq_temporal_factor_backtest (全A, top=25, reb=5d, weights=approximated)",
        factors_needed=['momentum', 'reversal', 'low_vol', 'flow', 'davol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "jq_v9_hs300_backtest": StrategyMeta(
        name="jq_v9_hs300_backtest",
        display="Jq V9 Hs300 Backtest",
        group="jq",
        weights={"low_vol": 0.2, "quality": 0.2, "value": 0.2, "momentum": 0.2, "cv_stable": 0.2},
        description="JQ strategy: jq_v9_hs300_backtest (全A, top=25, reb=5d, weights=approximated)",
        factors_needed=['low_vol', 'quality', 'value', 'momentum', 'cv_stable'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "mom_lowvol_csi500": StrategyMeta(
        name="mom_lowvol_csi500",
        display="Mom Lowvol Csi500",
        group="jq",
        weights={"momentum": 0.5, "low_vol": 0.5},
        description="JQ strategy: mom_lowvol_csi500 (全A, top=25, reb=None, weights=approximated)",
        factors_needed=['momentum', 'low_vol'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "month_end_effect": StrategyMeta(
        name="month_end_effect",
        display="Month End Effect",
        group="jq",
        weights={"reversal": 0.4, "small_cap": 0.3, "low_amount": 0.3},
        description="JQ strategy: month_end_effect (全A, top=15, reb=5d, weights=approximated)",
        factors_needed=['reversal', 'small_cap', 'low_amount'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "pure_52w_high_csi500": StrategyMeta(
        name="pure_52w_high_csi500",
        display="Pure 52W High Csi500",
        group="jq",
        weights={"tech_break": 0.6, "momentum": 0.4},
        description="JQ strategy: pure_52w_high_csi500 (全A, top=0.1, reb=5d, weights=approximated)",
        factors_needed=['tech_break', 'momentum'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "pure_moneyflow_csi500": StrategyMeta(
        name="pure_moneyflow_csi500",
        display="Pure Moneyflow Csi500",
        group="jq",
        weights={"money_flow": 0.5, "flow": 0.5},
        description="JQ strategy: pure_moneyflow_csi500 (全A, top=0.1, reb=5d, weights=approximated)",
        factors_needed=['money_flow', 'flow'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "quality_value_buffett_csi500": StrategyMeta(
        name="quality_value_buffett_csi500",
        display="Quality Value Buffett Csi500",
        group="jq_csi500",
        weights={"quality": 0.4, "value": 0.3, "profit": 0.3},
        description="JQ strategy: quality_value_buffett_csi500 (CSI500, top=25, reb=monthly_day1, weights=approximated)",
        factors_needed=['quality', 'value', 'profit'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "s4_ohlcv": StrategyMeta(
        name="s4_ohlcv",
        display="S4 Ohlcv",
        group="jq",
        weights={"low_vol": 0.25, "davol": 0.25, "pv_corr": 0.25, "momentum": 0.25},
        description="JQ strategy: s4_ohlcv (全A, top=25, reb=None, weights=approximated)",
        factors_needed=['low_vol', 'davol', 'pv_corr', 'momentum'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "s5_lowvol_momentum": StrategyMeta(
        name="s5_lowvol_momentum",
        display="S5 Lowvol Momentum",
        group="jq",
        weights={"low_vol": 0.5, "momentum": 0.5},
        description="JQ strategy: s5_lowvol_momentum (全A, top=25, reb=5d, weights=approximated)",
        factors_needed=['low_vol', 'momentum'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "sw6_vp_sector_strategy": StrategyMeta(
        name="sw6_vp_sector_strategy",
        display="Sw6 Vp Sector Strategy",
        group="jq",
        weights={"momentum": 0.3, "flow": 0.25, "quality": 0.25, "value": 0.2},
        description="JQ strategy: sw6_vp_sector_strategy (全A, top=25, reb=None, weights=approximated)",
        factors_needed=['momentum', 'flow', 'quality', 'value'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "v7_close_amount_neut": StrategyMeta(
        name="v7_close_amount_neut",
        display="V7 Close Amount Neut",
        group="jq",
        weights={"low_vol": 0.25, "davol": 0.25, "pv_corr": 0.25, "reversal": 0.25},
        description="JQ strategy: v7_close_amount_neut (全A, top=40, reb=None, weights=approximated)",
        factors_needed=['low_vol', 'davol', 'pv_corr', 'reversal'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
    "wq6_csi2000_k30": StrategyMeta(
        name="wq6_csi2000_k30",
        display="Wq6 Csi2000 K30",
        group="jq",
        weights={"low_vol": 0.2, "quality": 0.2, "value": 0.2, "momentum": 0.2, "reversal": 0.2},
        description="JQ strategy: wq6_csi2000_k30 (全A, top=30, reb=monthly, weights=approximated)",
        factors_needed=['low_vol', 'quality', 'value', 'momentum', 'reversal'],
        holding_periods=['10d', '20d', 'monthly'],
    ),
}


# ═════════════════════════════════════════════════════════════════════════
# P0 declarative shell: convert weights → directional_weights for all JQ entries
# ═════════════════════════════════════════════════════════════════════════

for _name, _meta in JQ_WEIGHT_STRATEGIES.items():
    if _meta.weights and not _meta.directional_weights:
        object.__setattr__(_meta, "directional_weights", dict(_meta.weights))
        object.__setattr__(_meta, "weights", {})
        object.__setattr__(_meta, "rebalance_days", 1)
        object.__setattr__(_meta, "min_factors_required", 1)
        object.__setattr__(_meta, "standardize", "rank_pct")

# ═════════════════════════════════════════════════════════════════════════
# Merged Registry
# ═════════════════════════════════════════════════════════════════════════


JQ_STRATEGIES: dict[str, StrategyMeta] = {}
JQ_STRATEGIES.update(JQ_WEIGHT_STRATEGIES)

JQ_STRATEGY_NAMES = sorted(JQ_STRATEGIES.keys())


def get_jq_weights(name: str) -> dict[str, float]:
    """Get factor weights for a JQ strategy by name."""
    meta = JQ_STRATEGIES.get(name)
    if meta is None:
        raise KeyError(f"Unknown JQ strategy: {name}")
    return dict(meta.weights)


def get_jq_strategies_by_pool(pool_suffix: str) -> dict[str, StrategyMeta]:
    """Get all JQ strategies that use a given pool suffix."""
    return {
        k: v for k, v in JQ_STRATEGIES.items()
        if pool_suffix in v.description
    }


def get_jq_weight_based() -> dict[str, StrategyMeta]:
    """Get only weight-based JQ strategies (excludes approximated custom)."""
    return {k: v for k, v in JQ_STRATEGIES.items()
            if "approximated" not in v.description}


__all__ = [
    "JQ_STRATEGIES",
    "JQ_STRATEGY_NAMES",
    "JQ_WEIGHT_STRATEGIES",
    "get_jq_weights",
    "get_jq_strategies_by_pool",
    "get_jq_weight_based",
]
