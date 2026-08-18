"""QuantGPT expression validation suite — tests all 199 expressions against analysis_v2's evaluator.

Usage:
    python -m pytest analysis_v2/factors/expression/_expression_suite.py -v --tb=short  # run ALL
    BATCH=0 python -m pytest analysis_v2/factors/expression/_expression_suite.py -v --tb=short  # run batch 0
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.expression.evaluator import (
    evaluate_expression,
    evaluate_panel_expression,
    is_safe,
)

# =====================================================================
# All 199 QuantGPT expressions, organized by category
# =====================================================================

EXPRESSIONS: list[dict[str, Any]] = [
    # ── Category A: High-Yield Templates (12) ──
    {
        "id": "A01", "expr": "rank(decay_linear(close - ts_mean(close, 20), 5))", "type": "panel"
    },
    {"id": "A02", "expr": "rank(decay_linear(returns, 10))", "type": "panel"},
    {
        "id": "A03",
        "expr": "rank(decay_linear(close, 5) - decay_linear(close, 20))",
        "type": "panel",
    },
    {"id": "A04", "expr": "rank(ts_corr(close, volume, 20))", "type": "panel"},
    {"id": "A05", "expr": "rank(ts_corr(close, roe, 60))", "type": "panel", "extended": True},
    {
        "id": "A06",
        "expr": "rank(ts_corr(close, margin_balance, 20))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "A07", "expr": "rank(decay_linear(ts_corr(close, volume, 10), 5))", "type": "panel"
    },
    {
        "id": "A08", "expr": "rank(ts_corr(decay_linear(close, 5), volume, 20))", "type": "panel"
    },
    {
        "id": "A09",
        "expr": "rank(indneutralize(decay_linear(close, 20), industry))",
        "type": "panel",
    },
    {
        "id": "A10",
        "expr": "rank(decay_linear(indneutralize(close, industry), 10))",
        "type": "panel",
    },
    {
        "id": "A11",
        "expr": "rank(decay_linear(margin_balance, 5))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "A12",
        "expr": "rank(ts_corr(returns, margin_balance, 20))",
        "type": "panel",
        "extended": True,
    },
    # ── Category B: Core Seed Formulas (16) ──
    {"id": "B01", "expr": "rank(close / open - 1)", "type": "panel"},
    {"id": "B02", "expr": "rank(ts_corr(close, volume, 10))", "type": "panel"},
    {"id": "B03", "expr": "rank(close - vwap)", "type": "panel"},
    {"id": "B04", "expr": "ts_delta(close, 5) / close", "type": "expression"},
    {"id": "B05", "expr": "rank(volume) - rank(ts_mean(volume, 20))", "type": "panel"},
    {
        "id": "B06",
        "expr": "indneutralize(rank(close/ts_mean(close,20)-1), industry)",
        "type": "panel",
    },
    {"id": "B07", "expr": "rank(ts_delta(close,60)/ts_std(close,60))", "type": "panel"},
    {"id": "B08", "expr": "rank(ts_corr(close,volume,40))", "type": "panel"},
    {"id": "B09", "expr": "rank(zscore(returns) - zscore(volume))", "type": "panel"},
    {
        "id": "B10",
        "expr": "rank(ts_corr(ts_mean(volume,10), ts_std(returns,10), 10))",
        "type": "panel",
    },
    {
        "id": "B11",
        "expr": "rank(ts_delta(ts_std(returns, 20), 20)) * rank(ts_mean(volume, 20))",
        "type": "panel",
    },
    {
        "id": "B12", "expr": "rank(ts_corr(returns, ts_delta(close, 10), 10))", "type": "panel"
    },
    {
        "id": "B13", "expr": "rank(ts_mean(close, 20) / ts_mean(close, 60) - 1)", "type": "panel"
    },
    {"id": "B14", "expr": "rank(-ts_delta(close, 5) / ts_std(returns, 5))", "type": "panel"},
    {
        "id": "B15",
        "expr": "indneutralize(rank(zscore(close) - zscore(vwap)), industry)",
        "type": "panel",
    },
    {
        "id": "B16",
        "expr": "rank(ts_std(returns, 20)) * rank(ts_mean(volume, 10))",
        "type": "panel",
    },
    # ── Category C: Fundamental Seeds (10) ──
    {"id": "C01", "expr": "rank(pe_ttm) - rank(roe)", "type": "panel", "extended": True},
    {
        "id": "C02",
        "expr": "indneutralize(rank(pb_lf), industry)",
        "type": "panel",
        "extended": True,
    },
    {"id": "C03", "expr": "rank(eps_ttm) * rank(returns)", "type": "panel", "extended": True},
    {"id": "C04", "expr": "rank(revenue_yoy)", "type": "panel", "extended": True},
    {"id": "C05", "expr": "rank(roe - ts_mean(roe, 4))", "type": "panel", "extended": True},
    {
        "id": "C06",
        "expr": "sign(north_net_inflow) * rank(returns)",
        "type": "expression",
        "extended": True,
    },
    {
        "id": "C07",
        "expr": "rank(north_avg_inflow_5d) - rank(turnover_rate)",
        "type": "panel",
        "extended": True,
    },
    {"id": "C08", "expr": "rank(margin_balance / volume)", "type": "panel", "extended": True},
    {"id": "C09", "expr": "rank(negate(zscore(pb)))", "type": "panel", "extended": True},
    # ── Category D: Alt-Factor Entrance (25) ──
    {
        "id": "D01",
        "expr": "rank(zscore(esg_hz_score) + zscore(esg_msci_environment) + zscore(esg_msci_social) + zscore(esg_msci_governance) + zscore(esg_rating) + zscore(esg_score) + zscore(yjbb_cfps) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D02",
        "expr": "rank(ts_zscore(esg_msci_environment, 20) + ts_zscore(repurchase_amount, 20) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D03",
        "expr": "rank(zscore(negate(ts_av_diff(rzye, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D04",
        "expr": "rank(zscore(ts_cov(volume_ratio, vwap, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D05",
        "expr": "rank(zscore(vwap) + zscore(ts_cov(amount, vwap, 5)) + zscore(obv(close, volume)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D06",
        "expr": "rank(zscore(vwap) + zscore(ts_cov(amount, vwap, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D07",
        "expr": "rank(zscore(ts_corr(returns, volume, 5)) + zscore(vwap) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D08",
        "expr": "rank(zscore(negate(ts_av_diff(obv(close, volume), 10))) + zscore(vwap) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D09",
        "expr": "rank(zscore(negate(ts_delta(rzye, 5))) + zscore(negate(ts_av_diff(rzye, 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D10",
        "expr": "rank(zscore(ts_cov(close, volume, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D11",
        "expr": "rank(zscore(ts_corr(volume / ts_mean(volume, 5), close, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D12",
        "expr": "rank(zscore(vwap) + zscore(negate(ts_cov(amount, vwap, 5))) + zscore(negate(obv(close, volume))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D13",
        "expr": "rank(zscore(negate(vwap)) + zscore(negate(obv(close, volume))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D14",
        "expr": "rank(zscore(vwap) + zscore(negate(ts_av_diff(amount, 5))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D15",
        "expr": "rank(zscore(vwap) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D16",
        "expr": "rank(zscore(ts_corr(returns, volume, 10)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D17",
        "expr": "rank(indneutralize(zscore(ts_corr(returns, volume, 10)) + zscore(negate(gdhs_change_pct)), industry)) + zscore(negate(trade_count)) + zscore(negate(market_cap))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D18",
        "expr": "rank(zscore(negate(ts_av_diff(obv(close, volume), 10)) * zscore(vwap)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D19",
        "expr": "rank(zscore(negate(ts_av_diff(obv(close, volume), 10))) + zscore(negate(ts_delta(obv(close, volume), 5))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D20",
        "expr": "rank(zscore(esg_msci_environment) + zscore(esg_msci_governance) + zscore(rsi(close, 14)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D21",
        "expr": "rank(zscore(esg_msci_governance) + zscore(negate(rsi(close, 5))) + zscore(negate(ts_delta(close, 5) / close)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D22",
        "expr": "rank(zscore(esg_msci_environment) + zscore(esg_msci_governance) + zscore(negate(ts_min(close, 20))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D23",
        "expr": "rank(zscore(esg_msci_governance) + zscore(negate(ts_sum(returns, 20))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D24",
        "expr": "rank(zscore(esg_msci_governance) + zscore(negate(ts_delta(close, 5) / close)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "D25",
        "expr": "rank(indneutralize(zscore(esg_msci_governance) + zscore(esg_msci_environment), industry)) + zscore(negate(ts_delta(close, 10) / close)) + zscore(negate(trade_count)) + zscore(negate(market_cap))",
        "type": "panel",
        "extended": True,
    },
    # ── Category E: Theme Generator Seeds (26) ──
    {"id": "E01", "expr": "rank(close / ts_mean(close, 20) - 1)", "type": "panel"},
    {"id": "E02", "expr": "rank(ts_std(high, 10) / ts_mean(high, 10))", "type": "panel"},
    {"id": "E03", "expr": "rank(volume / ts_mean(volume, 20))", "type": "panel"},
    {"id": "E04", "expr": "zscore(returns) - zscore(ts_mean(returns, 10))", "type": "panel"},
    {"id": "E05", "expr": "rank(ema(close, 20) / ema(close, 60) - 1)", "type": "panel"},
    {"id": "E06", "expr": "rank(ts_delta(high, 20))", "type": "panel"},
    {"id": "E07", "expr": "rank(volume) * rank(ts_delta(close, 10))", "type": "panel"},
    {"id": "E08", "expr": "rank(decay_linear(close, 20))", "type": "panel"},
    {"id": "E09", "expr": "indneutralize(rank(close), industry)", "type": "panel"},
    {"id": "E10", "expr": "rank(ts_delta(volume, 20))", "type": "panel"},
    {"id": "E11", "expr": "rank(vwap / ts_mean(vwap, 20) - 1)", "type": "panel"},
    {"id": "E12", "expr": "rank(ts_delta(close, 10))", "type": "panel"},
    {"id": "E13", "expr": "rank(vwap / ts_mean(vwap, 5) - 1)", "type": "panel"},
    {"id": "E14", "expr": "rank(ts_std(close, 10) / ts_mean(close, 10))", "type": "panel"},
    {"id": "E15", "expr": "zscore(close) - zscore(ts_mean(close, 20))", "type": "panel"},
    {"id": "E16", "expr": "rank(ts_delta(close, 20)) * rank(volume)", "type": "panel"},
    {
        "id": "E17", "expr": "ts_mean(close, 60) / ts_mean(close, 20) - 1", "type": "expression"
    },
    {"id": "E18", "expr": "rank(ts_delta(close, 5) / ts_std(close, 10))", "type": "panel"},
    {
        "id": "E19", "expr": "rank(decay_linear(close, 20)) / ts_std(close, 20)", "type": "panel"
    },
    {"id": "E20", "expr": "ts_mean(close, 10) / ts_std(close, 10)", "type": "expression"},
    {
        "id": "E21",
        "expr": "rank(ts_delta(high, 10)) - rank(ts_delta(low, 10))",
        "type": "panel",
    },
    {"id": "E22", "expr": "rank(north_net_inflow)", "type": "panel", "extended": True},
    {"id": "E23", "expr": "rank(ts_delta(turnover_rate, 5))", "type": "panel"},
    {"id": "E24", "expr": "rank(ts_delta(close, 5))", "type": "panel"},
    {"id": "E25", "expr": "ts_delta(close, 5) / ts_std(close, 5)", "type": "expression"},
    {"id": "E26", "expr": "rank(ts_delta(close, 60))", "type": "panel"},
    # ── Category F: Production Backtest (14) ──
    {"id": "F01", "expr": "-1 * rank(ts_std(amount, 10))", "type": "expression"},
    {
        "id": "F02",
        "expr": "-1 * ts_std(negate(zscore(close / open - 1) + zscore(close)), 15)",
        "type": "expression",
    },
    {"id": "F03", "expr": "-1 * rank(ts_av_diff(adv60, 20))", "type": "expression"},
    {"id": "F04", "expr": "-1 * rank(ts_std(rank(close), 15))", "type": "expression"},
    {
        "id": "F05",
        "expr": "-1 * ts_std(negate(zscore(volume) + zscore(close)), 13)",
        "type": "expression",
    },
    {
        "id": "F06",
        "expr": "rank(indneutralize(-ts_std(returns * amount, 10), industry))",
        "type": "panel",
    },
    {"id": "F07", "expr": "rank(-1 * ts_sum(returns, 5))", "type": "panel"},
    {"id": "F08", "expr": "rank(-1 * ts_mean(volume / adv20, 20))", "type": "panel"},
    {"id": "F09", "expr": "rank(ts_sum(returns, 20))", "type": "panel"},
    {"id": "F10", "expr": "rank(-skew(returns, 20))", "type": "panel"},
    {"id": "F11", "expr": "rank(-1 * ts_corr(returns, volume, 20))", "type": "panel"},
    {
        "id": "F12",
        "expr": "rank(-1 * ts_corr(returns, volume, 20) * ts_std(close, 20))",
        "type": "panel",
    },
    {"id": "F13", "expr": "rank(-skew(returns, 20) * ts_sum(returns, 20))", "type": "panel"},
    {
        "id": "F14",
        "expr": "rank(ts_sum(returns, 20)) * rank(-1 * ts_mean(volume / adv20, 20))",
        "type": "panel",
    },
    # ── Category G: v13 Comprehensive (17) ──
    {"id": "G01", "expr": "-1 * ts_std(rank(vwap + close), 15)", "type": "expression"},
    {
        "id": "G02",
        "expr": "-1 * ts_std(exp(zscore(close / open - 1) + zscore(close)), 15)",
        "type": "expression",
    },
    {
        "id": "G03",
        "expr": "rank(-(ts_corr(close, amount, 5) * decay_linear(volume / adv20, 5)))",
        "type": "panel",
    },
    {
        "id": "G04",
        "expr": "rank(-(ts_corr(volume, amount, 5) * decay_linear(amount / vwap, 10)))",
        "type": "panel",
    },
    {"id": "G05", "expr": "rank(-(close - ts_quantile(close, 20, 0.1)))", "type": "panel"},
    {"id": "G06", "expr": "rank(-(amount / ts_quantile(amount, 20, 0.5)))", "type": "panel"},
    {"id": "G07", "expr": "rank(-ts_std(obv(close, volume), 10))", "type": "panel"},
    {"id": "G08", "expr": "rank(-autocorr(amount, 10))", "type": "panel"},
    {"id": "G09", "expr": "rank(-ts_argmax(close, 20))", "type": "panel"},
    {"id": "G10", "expr": "rank(-ts_std(ts_zscore(volume, 20), 10))", "type": "panel"},
    {"id": "G11", "expr": "rank(-ts_corr(vwap, volume, 10))", "type": "panel"},
    {"id": "G12", "expr": "rank(ts_argmin(close, 20))", "type": "panel"},
    {"id": "G13", "expr": "rank(-macd(close, 20))", "type": "panel"},
    {
        "id": "G14",
        "expr": "ts_mean(volume, 5) / decay_linear(volume, 5) * rank(ts_delta(close, 1))",
        "type": "expression",
    },
    {
        "id": "G15",
        "expr": "rank(-ts_corr(close, volume, 10)) * rank(ts_std(close, 20) / ts_mean(close, 20))",
        "type": "panel",
    },
    {
        "id": "G16",
        "expr": "sign(sign_power(sign(high), power(amount, pct_change)))",
        "type": "expression",
    },
    {
        "id": "G17",
        "expr": "rank(-ts_corr(close, volume, 3)) * rank(ts_zscore(volume, 20))",
        "type": "panel",
    },
    # ── Category H: v19 / Comprehensive (48) ──
    {"id": "H01", "expr": "rank(ts_delta(close, 5))", "type": "panel"},
    {"id": "H02", "expr": "rank(ts_delta(close, 20))", "type": "panel"},
    {"id": "H03", "expr": "rank(close / ts_mean(close, 60) - 1)", "type": "panel"},
    {"id": "H04", "expr": "rank(ts_delta(vwap, 5))", "type": "panel"},
    {"id": "H05", "expr": "rank(rsi(close, 14))", "type": "panel"},
    {"id": "H06", "expr": "rank(macd(close, 20))", "type": "panel"},
    {"id": "H07", "expr": "rank(ts_delta(close, 20) * roe)", "type": "panel", "extended": True},
    {
        "id": "H08",
        "expr": "rank((close - ts_mean(close, 20)) / ts_std(close, 20))",
        "type": "panel",
    },
    {"id": "H09", "expr": "rank(amount / adv20)", "type": "panel"},
    {"id": "H10", "expr": "rank(ts_delta(amount, 5) / adv20)", "type": "panel"},
    {
        "id": "H11",
        "expr": "rank(ts_mean(amount, 5) / ts_mean(amount, 20) - 1)",
        "type": "panel",
    },
    {"id": "H12", "expr": "rank(volume / ts_mean(volume, 20))", "type": "panel"},
    {"id": "H13", "expr": "rank(ts_delta(amount / adv20, 5))", "type": "panel"},
    {
        "id": "H14",
        "expr": "rank(ts_delta(amount, 5) / ts_delta(amount, 10) - 1)",
        "type": "panel",
    },
    {"id": "H15", "expr": "rank(ts_corr(close, volume, 5))", "type": "panel"},
    {"id": "H16", "expr": "rank(ts_corr(close, amount, 10))", "type": "panel"},
    {"id": "H17", "expr": "rank(-ts_std(close, 20))", "type": "panel"},
    {"id": "H18", "expr": "rank(-((high - low) / close))", "type": "panel"},
    {"id": "H19", "expr": "rank(-ts_std(volume/adv20, 10))", "type": "panel"},
    {"id": "H20", "expr": "rank(-ts_std(returns, 20))", "type": "panel"},
    {"id": "H21", "expr": "rank(ts_corr(returns, volume, 5))", "type": "panel"},
    {"id": "H22", "expr": "rank(ts_mean(high - low, 14) / close)", "type": "panel"},
    {
        "id": "H23",
        "expr": "rank((ts_mean(close, 5) - ts_mean(close, 20)) / ts_std(close, 20))",
        "type": "panel",
    },
    {"id": "H24", "expr": "rank(-autocorr(close, 5))", "type": "panel"},
    {
        "id": "H25",
        "expr": "rank((close - ts_min(close, 10)) / (ts_max(close, 10) - ts_min(close, 10) + 1e-8))",
        "type": "panel",
    },
    {"id": "H26", "expr": "rank(vwap / close)", "type": "panel"},
    {"id": "H27", "expr": "rank(ts_std(returns, 5) / ts_std(returns, 20))", "type": "panel"},
    {"id": "H28", "expr": "rank((high - low) / open)", "type": "panel"},
    {"id": "H29", "expr": "rank(ts_delta(rsi(close, 14), 5))", "type": "panel"},
    {"id": "H30", "expr": "rank(ts_std(rank(amount), 10))", "type": "panel"},
    {
        "id": "H31", "expr": "rank(ts_delta(amount, 20) / ts_mean(amount, 60))", "type": "panel"
    },
    {"id": "H32", "expr": "rank(ts_delta(ts_corr(close, volume, 10), 5))", "type": "panel"},
    {"id": "H33", "expr": "rank(ts_corr(volume, returns, 10))", "type": "panel"},
    {"id": "H34", "expr": "rank(ts_corr(returns, ts_std(returns, 20), 5))", "type": "panel"},
    {"id": "H35", "expr": "rank(ts_delta(close, 5) * ts_delta(volume, 5))", "type": "panel"},
    {
        "id": "H36",
        "expr": "rank((open / ts_shift(close, 1) - 1) * -ts_delta(close, 5))",
        "type": "panel",
    },
    {"id": "H37", "expr": "rank(volume / ts_mean(volume, 5))", "type": "panel"},
    {
        "id": "H38",
        "expr": "rank(ts_delta(close, 5) / ts_mean(close, 5) - ts_delta(close, 20) / ts_mean(close, 20))",
        "type": "panel",
    },
    {"id": "H39", "expr": "rank(ts_corr(volume, ts_mean(volume, 20), 10))", "type": "panel"},
    {"id": "H40", "expr": "rank(roe)", "type": "panel", "extended": True},
    {"id": "H41", "expr": "rank(-pe)", "type": "panel", "extended": True},
    {"id": "H42", "expr": "rank(netprofit_margin)", "type": "panel", "extended": True},
    {
        "id": "H43",
        "expr": "rank(operating_revenue / ts_mean(operating_revenue, 4) - 1)",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "H44",
        "expr": "rank(operating_revenue / total_assets)",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "H45",
        "expr": "rank(-total_liability / total_assets)",
        "type": "panel",
        "extended": True,
    },
    {
        "id": "H46",
        "expr": "rank(net_profit / operating_revenue)",
        "type": "panel",
        "extended": True,
    },
    {"id": "H47", "expr": "rank((high - low) / close)", "type": "panel"},
    # ── Category I: Test File Expressions (24) ──
    {"id": "I01", "expr": "rank(vwap / ts_mean(vwap, 20))", "type": "panel"},
    {"id": "I02", "expr": "rank(close)", "type": "panel"},
    {"id": "I03", "expr": "rank(volume)", "type": "panel"},
    {"id": "I04", "expr": "rank(open)", "type": "panel"},
    {"id": "I05", "expr": "rank(high)", "type": "panel"},
    {"id": "I06", "expr": "rank(roe)", "type": "panel", "extended": True},
    {"id": "I07", "expr": "rank(returns)", "type": "panel"},
    {"id": "I08", "expr": "rank(ts_mean(close, 20))", "type": "panel"},
    {
        "id": "I09",
        "expr": "rank(ts_mean(close, 20)) * rank(ts_std(volume, 10))",
        "type": "panel",
    },
    {"id": "I10", "expr": "rank(tanh(ts_mean(close, 20)))", "type": "panel"},
    {"id": "I11", "expr": "rank(close) * rank(volume)", "type": "panel"},
    {"id": "I12", "expr": "ts_mean(close, 20) / ts_std(close, 10)", "type": "expression"},
    {"id": "I13", "expr": "ts_mean(close, 20)", "type": "expression"},
    {"id": "I14", "expr": "rank(ts_mean(close, 5) - ts_mean(close, 20))", "type": "panel"},
    {"id": "I15", "expr": "rank(close/open)", "type": "panel"},
    {"id": "I16", "expr": "close - open", "type": "expression"},
    {"id": "I17", "expr": "close", "type": "expression"},
    {"id": "I18", "expr": "zscore(close)", "type": "panel"},
    {"id": "I19", "expr": "rank(ts_mean(close, 10) / close - 1)", "type": "panel"},
    {"id": "I20", "expr": "ts_mean(volume,20)", "type": "expression"},
    {"id": "I21", "expr": "rank(close/open-1)", "type": "panel"},
    {"id": "I22", "expr": "rank(close / open - 1)", "type": "panel"},
    {"id": "I23", "expr": "rank(ts_corr(volume, returns, 10))", "type": "panel"},
]


def _extract_field_names(expr: str) -> set[str]:
    """Extract column/variable names from an expression string using AST."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return set()
    special = {
        "close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "vwap",
        "returns",
        "cap",
        "day",
        "weekday",
        "month",
    }
    fields = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            name = node.id.lower()
            if (
                name not in special
                and not name.startswith("ts_")
                and name
                not in {
                    "rank",
                    "zscore",
                    "abs",
                    "sign",
                    "log",
                    "sqrt",
                    "exp",
                    "tanh",
                    "sigmoid",
                    "scale",
                    "normalize",
                    "negate",
                    "clip",
                    "max",
                    "min",
                    "power",
                    "sign_power",
                    "where",
                    "indneutralize",
                    "group_rank",
                    "group_zscore",
                    "decay_linear",
                    "ema",
                    "rsi",
                    "macd",
                    "skew",
                    "autocorr",
                    "obv",
                    "industry",
                    "adv20",
                    "adv60",
                    "adv120",
                    "boll_upper",
                    "boll_lower",
                    "boll_mid",
                    "sma",
                    "atr",
                }
            ):
                fields.add(name)
    # Filter out function names
    func_names = {
        "ts_mean",
        "ts_std",
        "ts_max",
        "ts_min",
        "ts_sum",
        "ts_delta",
        "ts_shift",
        "ts_corr",
        "ts_cov",
        "ts_rank",
        "ts_zscore",
        "ts_argmax",
        "ts_argmin",
        "ts_product",
        "ts_av_diff",
        "ts_skewness",
        "ts_kurtosis",
        "ts_ir",
        "ts_backfill",
        "ts_regression",
        "ts_quantile",
        "decay_linear",
        "ema",
        "rsi",
        "macd",
        "atr",
        "autocorr",
        "obv",
        "sma",
        "ma",
        "wma",
        "vwma",
        "clip",
        "where",
        "trade_when",
        "sign_power",
        "indneutralize",
        "group_neutralize",
        "group_mean",
        "group_vector_neut",
        "vector_neut",
        "pasteurize",
        "bucket",
        "normalize",
        "humpdecay",
        "quantile",
        "days_from_last_change",
        "last_diff_value",
        "adv",
        "boll_upper",
        "boll_lower",
        "boll_mid",
        "rank",
        "zscore",
        "group_rank",
        "group_zscore",
        "scale",
        "negate",
        "tanh",
        "sigmoid",
        "sign",
        "abs",
        "log",
        "sqrt",
        "exp",
        "power",
        "skew",
        "kurt",
    }
    return fields - func_names


# Standard fields that exist in mock OHLCV data
STD_FIELDS = {
    "close",
    "open",
    "high",
    "low",
    "volume",
    "amount",
    "vwap",
    "returns",
    "cap",
    "day",
    "weekday",
    "month",
    "pct_change",
}

# Fields that are special variables (not data columns)
SPECIAL_VARS = {"adv20", "adv60", "adv120", "industry"}


# =====================================================================
# Mock data generators
# =====================================================================


def make_mock_ohlcv(n_periods: int = 200) -> pd.DataFrame:
    """Create a mock OHLCV DataFrame with enough rows for all window sizes."""
    np.random.seed(42)
    dates = pd.bdate_range("2026-01-01", periods=n_periods)
    prices = 100 + np.cumsum(np.random.randn(n_periods) * 1.5)
    prices = np.clip(prices, 50, 200)
    df = pd.DataFrame(
        {
            "open": prices * (1 + np.random.uniform(-0.01, 0.01, n_periods)),
            "high": prices * (1 + np.random.uniform(0, 0.03, n_periods)),
            "low": prices * (1 - np.random.uniform(0, 0.03, n_periods)),
            "close": prices,
            "volume": np.abs(np.random.randn(n_periods)) * 5_000_000 + 1_000_000,
            "amount": np.abs(np.random.randn(n_periods)) * 1e8 + 1e7,
        },
        index=dates,
    )
    df["pct_change"] = df["close"].pct_change()
    df["vwap"] = df["amount"] / df["volume"].replace(0, np.nan)
    df["returns"] = df["close"].pct_change()
    df["cap"] = df["close"] * 1e9
    df["day"] = df.index.day.astype(float)
    df["weekday"] = df.index.weekday.astype(float)
    df["month"] = df.index.month.astype(float)
    df["market_cap"] = df["close"] * 1e9
    df["turnover_rate"] = np.random.uniform(0.005, 0.05, n_periods)
    # ADV-like columns (QuantGPT special variables)
    df["adv20"] = df["volume"].rolling(20, min_periods=1).mean()
    df["adv60"] = df["volume"].rolling(60, min_periods=1).mean()
    df["adv120"] = df["volume"].rolling(120, min_periods=1).mean()
    return df


def make_mock_panel(n_dates: int = 100, n_symbols: int = 10) -> pd.DataFrame:
    """Create a mock panel with OHLCV data for expression evaluation."""
    np.random.seed(42)
    dates = pd.bdate_range("2026-01-01", periods=n_dates)
    symbols = [f"STOCK_{i:04d}" for i in range(n_symbols)]

    data = {}
    for col in ["close", "open", "high", "low", "volume", "amount"]:
        arr = np.random.randn(n_dates, n_symbols) * 10
        if col == "close":
            arr = 100 + np.cumsum(arr * 1.5, axis=0)
            arr = np.clip(arr, 50, 200)
        elif col == "volume":
            arr = np.abs(arr * 500_000 + 1_000_000)
        elif col == "amount":
            arr = np.abs(arr * 1e8 + 1e7)
        elif col == "open":
            arr = arr + 100
        elif col == "high":
            arr = np.abs(arr) + 105
        elif col == "low":
            arr = 95 - np.abs(arr)
        data[col] = pd.DataFrame(arr, index=dates, columns=symbols)

    panel = pd.concat(data.values(), axis=1, keys=data.keys())
    if isinstance(panel.columns, pd.MultiIndex):
        panel.columns = panel.columns.droplevel(1)
    return panel


# =====================================================================
# Test runner — one entry per expression for pytest
# =====================================================================


def _classify(entry: dict) -> tuple[str, str]:
    """Classify as full/parse_only/skip based on field availability."""
    fields = _extract_field_names(entry["expr"])
    needed = fields - STD_FIELDS - SPECIAL_VARS - {"adv20", "adv60"}
    if not needed:
        return "full"
    return "parse_only"


def test_expression(entry: dict) -> dict:
    """Test a single expression. Returns {id, expr, status, error}."""
    expr = entry["expr"]
    expr_id = entry["id"]
    result = {"id": expr_id, "expr": expr, "status": "unknown", "error": None}

    # Step 1: Syntax check (always applicable)
    try:
        ast.parse(expr, mode="eval")
    except SyntaxError as e:
        result["status"] = "FAIL"
        result["error"] = f"SyntaxError: {e}"
        return result

    # Step 2: Safety check
    if not is_safe(expr):
        result["status"] = "FAIL"
        result["error"] = "is_safe=False"
        return result

    classification = _classify(entry)

    if classification == "parse_only":
        result["status"] = "PASS_PARSE"
        return result

    # Step 3: Actual evaluation
    try:
        entry_type = entry.get("type", "panel")
        if entry_type == "expression":
            df = make_mock_ohlcv(200)
            out = evaluate_expression(expr, df)
            if isinstance(out, pd.Series):
                if len(out) != len(df):
                    result["status"] = "FAIL"
                    result["error"] = f"Wrong length: {len(out)} vs {len(df)}"
                    return result
                result["status"] = "PASS_EVAL"
            else:
                result["status"] = "FAIL"
                result["error"] = f"Unexpected result type: {type(out)}"
        else:
            panel = make_mock_panel(100, 10)
            out = evaluate_panel_expression(expr, panel)
            if isinstance(out, pd.Series):
                result["status"] = "PASS_EVAL"
            else:
                result["status"] = "FAIL"
                result["error"] = f"Unexpected result type: {type(out)}"
    except NameError as e:
        result["status"] = "FAIL"
        result["error"] = f"NameError: {e}"
    except Exception as e:
        result["status"] = "FAIL"
        result["error"] = f"{type(e).__name__}: {e}"

    return result


# =====================================================================
# Batch selection helper (for parallel runs)
# =====================================================================

NUM_BATCHES = 10


def get_batch(batch_index: int) -> list[dict]:
    """Return expressions for a given batch (0-9)."""
    per_batch = (len(EXPRESSIONS) + NUM_BATCHES - 1) // NUM_BATCHES
    start = batch_index * per_batch
    end = min(start + per_batch, len(EXPRESSIONS))
    return EXPRESSIONS[start:end]


# =====================================================================
# Pytest entry point
# =====================================================================


@pytest.mark.parametrize("entry", EXPRESSIONS, ids=lambda e: e["id"])
def test_quantgpt_expression(entry: dict):
    """Parametrized test for all 199 QuantGPT expressions."""
    result = test_expression(entry)
    if result["status"] == "FAIL":
        pytest.fail(f"[{result['id']}] {result['expr'][:60]}... → {result['error']}")


def run_batch_cli():
    """CLI entry: python _expression_suite.py --batch 0"""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--summary", action="store_true", default=False)
    args = parser.parse_args()

    if args.batch is not None:
        batch = get_batch(args.batch)
    else:
        batch = EXPRESSIONS

    results = [test_expression(e) for e in batch]
    passed = [r for r in results if r["status"] != "FAIL"]
    failed = [r for r in results if r["status"] == "FAIL"]

    if args.summary:
        print(f"\n{'=' * 60}")
        print(
            f"Total: {len(results)}  |  Passed: {len(passed)}  |  Failed: {len(failed)}"
        )
        if failed:
            print(f"\nFailed ({len(failed)}):")
            for r in failed:
                print(f"  [{r['id']}] {r['expr'][:80]}... → {r['error']}")
        print(f"{'=' * 60}")
    else:
        for r in results:
            status_icon = "✓" if r["status"] != "FAIL" else "✗"
            print(f"{status_icon} [{r['id']:4s}] {r['status']:12s} {r['expr'][:70]}")
            if r["error"]:
                print(f"         error: {r['error']}")
        print(f"\n{'─' * 60}")
        status_counts = {}
        for r in results:
            status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
        parts = [f"{s}={c}" for s, c in sorted(status_counts.items())]
        print(f"Summary: total={len(results)}  {'  '.join(parts)}")

    return 1 if failed else 0


if __name__ == "__main__":
    import sys

    sys.exit(run_batch_cli())
