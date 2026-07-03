#!/usr/bin/env python3
"""
Phase 3: 维度代理因子扩展 — 将 1000+ 因子分配到 13 个维度

方法:
  1. 从 FactorRegistry 读取所有因子及其类别
  2. 基于 类别 + 语义关键词 为每个因子分配 1-2 个维度
  3. alpha101/alpha191/qlib 因子基于已知的语义映射明确分配
  4. 输出完整映射表 CSV: dimension_factor_catalog.csv

用法:
  python scripts/assign_factors_to_dimensions.py
  python scripts/assign_factors_to_dimensions.py --output data_cache/temp/evaluation/market_analysis/dimension_factor_catalog.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

# ── 13 个市场维度定义 ──
DIMENSIONS = [
    "防御底仓(Defense)",
    "进攻Alpha(Alpha)",
    "小盘SMB(SMB)",
    "短线题材(Theme)",
    "成长性(Growth)",
    "杠杆风险(Leverage)",
    "会计质量(Accounting)",
    "交易活跃(Activity)",
    "技术摆动(Oscillator)",
    "流动性偿债(Liquidity)",
    "运营效率(Efficiency)",
    "现金流质量(CashFlow)",
    "分析师预期(Analyst)",
]

# ── 类别 → 默认维度映射 ──
# 每个 category 的因子默认分配到哪些维度
CATEGORY_DIMENSION_MAP: dict[str, list[str]] = {
    "valuation": ["防御底仓(Defense)"],
    "quality": ["防御底仓(Defense)", "会计质量(Accounting)"],
    "volatility": ["防御底仓(Defense)"],
    "risk_factors": ["防御底仓(Defense)"],
    "risk": ["防御底仓(Defense)"],
    "barra": ["防御底仓(Defense)", "进攻Alpha(Alpha)"],
    "momentum": ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],
    "return_derived": ["进攻Alpha(Alpha)"],
    "gs_quant": ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],
    "talib": ["技术摆动(Oscillator)", "交易活跃(Activity)"],
    "technical": ["技术摆动(Oscillator)", "短线题材(Theme)"],
    "volume": ["交易活跃(Activity)", "短线题材(Theme)"],
    "sentiment": ["短线题材(Theme)"],
    "signal": ["短线题材(Theme)", "技术摆动(Oscillator)"],
    "events": ["短线题材(Theme)"],
    "news": ["短线题材(Theme)"],
    "northbound": ["短线题材(Theme)"],
    "financial": ["会计质量(Accounting)", "运营效率(Efficiency)"],
    "growth": ["成长性(Growth)"],
    "guosheng": ["成长性(Growth)", "会计质量(Accounting)"],
    "macro": ["防御底仓(Defense)"],
    "industry": ["防御底仓(Defense)"],
    "compound": ["进攻Alpha(Alpha)"],
    "custom": ["进攻Alpha(Alpha)"],
    "expression": ["进攻Alpha(Alpha)"],
    "portfolio_composite": ["进攻Alpha(Alpha)"],
    "portfolio_dividend": ["防御底仓(Defense)"],
    "portfolio_industry_momentum": ["进攻Alpha(Alpha)"],
    "portfolio_info_asymmetry": ["防御底仓(Defense)"],
    "portfolio_theme": ["短线题材(Theme)"],
    "statistical": ["技术摆动(Oscillator)"],
    "alpha101": ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],  # specific below
    "alpha191": ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],
    "qlib": ["进攻Alpha(Alpha)", "防御底仓(Defense)"],
}

# ── alpha101 子因子语义映射 ──
# alpha101_001 到 alpha101_101
ALPHA101_SEMANTIC: dict[str, list[str]] = {
    "alpha101_001": ["短线题材(Theme)", "技术摆动(Oscillator)"],  # (rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) : close), 2.))), 5) - 0.5
    "alpha101_002": ["防御底仓(Defense)"],  # (-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6))
    "alpha101_003": ["短线题材(Theme)", "交易活跃(Activity)"],  # (-1 * correlation(rank(open), rank(volume), 10))
    "alpha101_004": ["防御底仓(Defense)"],  # (-1 * Ts_Rank(rank(low), 9))
    "alpha101_005": ["进攻Alpha(Alpha)"],  # (rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap)))))
    "alpha101_006": ["短线题材(Theme)"],  # (-1 * correlation(open, volume, 10))
    "alpha101_007": ["短线题材(Theme)"],  # ((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1 * 1))
    "alpha101_008": ["进攻Alpha(Alpha)"],  # (-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) * sum(returns, 5)), 10))))
    "alpha101_009": ["短线题材(Theme)"],  # ((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) : ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close, 1))))
    "alpha101_010": ["防御底仓(Defense)"],  # rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) : ((ts_max(delta(close, 1), 4) < 0) ? delta(close, 1) : (-1 * delta(close, 1))))
    "alpha101_011": ["短线题材(Theme)"],  # ((rank(Ts_LogMax(sum(high, 1), 7))) * (-1 * Ts_Rank(volume, 5)))
    "alpha101_012": ["交易活跃(Activity)"],  # (signedpower(delta(volume), 1), 3)
    "alpha101_013": ["短线题材(Theme)"],  # (-1 * rank(covariance(rank(close), rank(volume), 5)))
    "alpha101_014": ["技术摆动(Oscillator)"],  # ((-1 * rank(delta(returns, 3))) * correlation(open, volume, 10))
    "alpha101_015": ["小盘SMB(SMB)"],  # (-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3))
    "alpha101_016": ["交易活跃(Activity)"],  # (-1 * rank(covariance(rank(high), rank(volume), 5)))
    "alpha101_017": ["交易活跃(Activity)"],  # ((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) * rank(volume)
    "alpha101_018": ["进攻Alpha(Alpha)"],  # (-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) + correlation(close, open, 10))))
    "alpha101_019": ["短线题材(Theme)"],  # ((-1 * sign(((close - delay(close, 7)) + delta(close, 7)))) * (1 + rank((1 + sum(returns, 250)))))
    "alpha101_020": ["短线题材(Theme)"],  # (((-1 * rank((open - delay(high, 1)))) * rank((open - delay(close, 1)))) * rank((open - delay(low, 1))))
    "alpha101_021": ["防御底仓(Defense)"],  # ((((sum(close, 8) / 8) + stddev(close, 8)) < (sum(close, 2) / 2)) ? (-1 * 1) : (((sum(close, 2) / 2) < ((sum(close, 8) / 8) - stddev(close, 8))) ? 1 : (((1 < volume / adv20)) ? 1 : (-1 * 1))))
    "alpha101_022": ["短线题材(Theme)", "交易活跃(Activity)"],  # (-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close, 20))))
    "alpha101_023": ["进攻Alpha(Alpha)"],  # (((sum(high, 20) / 20) < high) ? (-1 * delta(high, 2)) : 0)
    "alpha101_024": ["短线题材(Theme)"],  # ((((delta((sum(close, 100) / 100), 100) / delay(close, 100)) < 0.05) || ((delta((sum(close, 100) / 100), 100) / delay(close, 100)) == 0.05)) ? (-1 * 1) : 1)
    "alpha101_025": ["进攻Alpha(Alpha)"],  # rank(-1 * ((returns - sum(returns, 6)) / sum(returns, 6)))
    "alpha101_026": ["技术摆动(Oscillator)"],  # (-1 * Ts_Rank(correlation(rank(high), rank(volume), 5), 5))
    "alpha101_027": ["短线题材(Theme)"],  # (0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2) / 2.0))) ? (-1 * 1) : 1
    "alpha101_028": ["技术摆动(Oscillator)"],  # (-1 * rank(delta(((correlation(adv20, low, 5) + (high - low)) / 2), 5)))
    "alpha101_029": ["短线题材(Theme)"],  # (min(product(rank(rank(scale(log(sum(ts_min(rank(rank((-1 * rank(delta((close - 1), 5)))))), 2), 1)))), 1), 5) + Ts_Rank(delay((-1 * returns), 6), 5))
    "alpha101_030": ["交易活跃(Activity)"],  # (rank(correlation(vwap, volume, 10)) * rank(correlation(close, volume, 5)))
    "alpha101_031": ["防御底仓(Defense)"],  # (-1 * rank(delta(high, 5)))
    "alpha101_032": ["小盘SMB(SMB)"],  # rank(delta(close, 7)) * (1 - rank(delta(volume, 10)))
    "alpha101_033": ["小盘SMB(SMB)"],  # rank((-1 * ((1 - (open / close))^2)))
    "alpha101_034": ["防御底仓(Defense)"],  # rank(((1 - (open / close))^2))
    "alpha101_035": ["技术摆动(Oscillator)"],  # (min(Ts_Rank(decay_linear(correlation(open, volume, 3), 5)), Ts_Rank(decay_linear(correlation(close, volume, 3), 5))))
    "alpha101_036": ["小盘SMB(SMB)"],  # (rank(correlation(close, volume, 5)) * rank(correlation(close, volume, 20)))
    "alpha101_037": ["短线题材(Theme)"],  # (-1 * rank(Ts_Rank(open, 10)))
    "alpha101_038": ["技术摆动(Oscillator)"],  # ((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))
    "alpha101_039": ["小盘SMB(SMB)"],  # (rank(decay_linear(delta((close), 2), 8)) - rank(decay_linear(correlation(series_of_vwap, vwap), 6)))
    "alpha101_040": ["防御底仓(Defense)"],  # rank(decay_linear(correlation(high, volume, 10), 10))
    "alpha101_041": ["短线题材(Theme)"],  # -1 * rank(high - min(high, 5)) * rank(volume - min(volume, 5))
    "alpha101_042": ["交易活跃(Activity)"],  # (-1 * rank(stddev(high, 10))) * correlation(high, volume, 10)
    "alpha101_043": ["进攻Alpha(Alpha)"],  # ((rank(decay_linear(close, 10)) - rank(decay_linear(close, 5))) * (-1 * rank(delta(close, 5))))
    "alpha101_044": ["短线题材(Theme)"],  # (-1 * rank(decay_linear(delta(close, 5), 5))) * rank(rank(close))
    "alpha101_045": ["短线题材(Theme)"],  # (-1 * rank(decay_linear(correlation(close, volume, 5), 10))) * rank(decay_linear(correlation(close, volume, 5), 5))
    "alpha101_046": ["技术摆动(Oscillator)"],  # (rank(close - max(close, 5))) * rank(decay_linear(correlation(close, volume, 2), 4))
    "alpha101_047": ["技术摆动(Oscillator)"],  # rank(decay_linear(correlation(vwap, volume, 5), 5)) * (-1 * rank(decay_linear(correlation(close, volume, 5), 5)))
    "alpha101_048": ["防御底仓(Defense)"],  # rank(decay_linear(correlation(close, volume, 10), 5)) * (-1 * rank(decay_linear(correlation(high, volume, 10), 5)))
    "alpha101_049": ["技术摆动(Oscillator)"],  # (-1 * rank(delta(close, 5))) * rank(correlation(delta(close, 5), delta(volume, 5), 5))
    "alpha101_050": ["短线题材(Theme)"],  # (-1 * rank(stddev(close, 10))) * (close - open)
    "alpha101_051": ["防御底仓(Defense)"],  # rank(decay_linear(correlation(high, low, 3), 5))
    "alpha101_052": ["技术摆动(Oscillator)"],  # (((-1 * delta(min(close, 5), 5)) * rank(correlation(close, open, 15))) * rank(close - open))
    "alpha101_053": ["进攻Alpha(Alpha)"],  # (-1 * delta((((close - low) - (high - close)) / (close - low)), 9))
    "alpha101_054": ["防御底仓(Defense)", "进攻Alpha(Alpha)"],  # (-1 * ((low - close) * (open^5))) / ((low - high) * (close^5))
    "alpha101_055": ["短线题材(Theme)"],  # (-1 * correlation(rank((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12))), rank(volume), 6))
    "alpha101_056": ["短线题材(Theme)"],  # ((rank(close) - rank(low)) / (rank(high) - rank(low))) * volume
    "alpha101_057": ["短线题材(Theme)"],  # (-1 * rank(correlation(rank(close), rank(volume), 5)))
    "alpha101_058": ["小盘SMB(SMB)"],  # (-1 * rank(decay_linear(correlation(rank(high), rank(adv20), 5), 5)))
    "alpha101_059": ["进攻Alpha(Alpha)"],  # (-1 * rank(decay_linear(correlation(rank(close), rank(volume), 5), 5)))
    "alpha101_060": ["交易活跃(Activity)"],  # ((-1 * rank((open - close))) * rank(correlation(close, open, 5)))
    "alpha101_061": ["短线题材(Theme)"],  # (-1 * rank(correlation(rank(close), rank(volume), 15)))
    "alpha101_062": ["进攻Alpha(Alpha)"],  # (-1 * rank(delta(close, 10)))
    "alpha101_063": ["技术摆动(Oscillator)"],  # (-1 * rank(correlation(close, vwap, 10)))
    "alpha101_064": ["防御底仓(Defense)"],  # rank(correlation(rank(close), rank(high), 5))
    "alpha101_065": ["技术摆动(Oscillator)"],  # (-1 * rank(correlation(high, low, 10)))
    "alpha101_066": ["技术摆动(Oscillator)"],  # rank(correlation(close, high, 5))
    "alpha101_067": ["交易活跃(Activity)"],  # rank(decay_linear(correlation(high, volume, 5), 3))
    "alpha101_068": ["短线题材(Theme)"],  # (-1 * rank(delta(correlation(high, volume, 5), 5)) * rank(stddev(close, 20)))
    "alpha101_069": ["小盘SMB(SMB)"],  # (rank(decay_linear(delta(close, 3), 3)) * rank(decay_linear(delta(close, 3), 3)))
    "alpha101_070": ["小盘SMB(SMB)"],  # rank(delta(volume, 1)) * rank(correlation(close, volume, 5))
    "alpha101_071": ["短线题材(Theme)"],  # max(Ts_Rank(decay_linear(correlation(Ts_Rank(close, 3), Ts_Rank(adv20, 3), 5), 3)), Ts_Rank(decay_linear(correlation(Ts_Rank(close, 5), Ts_Rank(adv20, 5), 3), 3)))
    "alpha101_072": ["技术摆动(Oscillator)"],  # (-1 * rank(decay_linear(correlation(high, volume, 5), 5)))
    "alpha101_073": ["短线题材(Theme)"],  # ((-1 * rank(decay_linear(delta(close, 5), 5))) * rank(decay_linear(correlation(close, open, 10), 5)))
    "alpha101_074": ["小盘SMB(SMB)"],  # ((-1 * rank(correlation(close, open, 10))) * rank(correlation(rank(close), rank(volume), 5)))
    "alpha101_075": ["短线题材(Theme)"],  # (-1 * rank(correlation(open, volume, 3)))
    "alpha101_076": ["交易活跃(Activity)"],  # (-1 * rank(delta(correlation(high, volume, 5), 5))) * rank(stddev(close, 20))
    "alpha101_077": ["交易活跃(Activity)"],  # min(Ts_Rank(decay_linear(correlation(rank(high), rank(volume), 3), 5)), Ts_Rank(decay_linear(correlation(rank(close), rank(volume), 3), 5)))
    "alpha101_078": ["短线题材(Theme)"],  # (-1 * rank(correlation(rank(close), rank(volume), 5)))
    "alpha101_079": ["短线题材(Theme)"],  # (-1 * rank(delta(correlation(high, volume, 5), 5))) * rank(correlation(volume, close, 5))
    "alpha101_080": ["短线题材(Theme)"],  # ((-1 * rank(delta(correlation(open, volume, 5), 5))) * rank(rank(close)))
    "alpha101_081": ["小盘SMB(SMB)"],  # rank((-1 * ((1 - (open / close))^2)))
    "alpha101_082": ["短线题材(Theme)"],  # (-1 * min(rank(decay_linear(correlation(open, volume, 5), 5)), rank(decay_linear(correlation(rank(close), rank(volume), 5), 5))))
    "alpha101_083": ["短线题材(Theme)"],  # (-1 * rank(delta(correlation(high, volume, 5), 5))) * rank(decay_linear(correlation(rank(close), rank(volume), 3), 5))
    "alpha101_084": ["短线题材(Theme)"],  # (-1 * rank(correlation(rank(close), rank(volume), 10)))
    "alpha101_085": ["短线题材(Theme)"],  # (-1 * rank(correlation(open, volume, 5)))
    "alpha101_086": ["短线题材(Theme)"],  # (rank(correlation(close, open, 10)) < rank(correlation(close, volume, 5))) ? (-1 * 1) : 1
    "alpha101_087": ["短线题材(Theme)"],  # (-1 * rank(correlation(rank(close), rank(volume), 15)))
    "alpha101_088": ["短线题材(Theme)"],  # (-1 * rank(correlation(high, volume, 3)))
    "alpha101_089": ["交易活跃(Activity)"],  # rank(correlation(high, volume, 5)) * rank(correlation(close, volume, 5))
    "alpha101_090": ["交易活跃(Activity)"],  # (-1 * rank(correlation(rank(close), rank(volume), 5)))
    "alpha101_091": ["技术摆动(Oscillator)"],  # ((-1 * rank(decay_linear(correlation(close, open, 5), 5))) * rank(decay_linear(close, 5)))
    "alpha101_092": ["技术摆动(Oscillator)"],  # (-1 * rank(decay_linear(close, 5))) * rank(decay_linear(open, 5))
    "alpha101_093": ["防御底仓(Defense)"],  # (-1 * rank(decay_linear(close, 5))) * rank(decay_linear(high, 5))
    "alpha101_094": ["技术摆动(Oscillator)"],  # (-1 * rank(decay_linear(correlation(close, volume, 5), 5))) * rank(decay_linear(close, 5))
    "alpha101_095": ["小盘SMB(SMB)"],  # (-1 * rank(decay_linear(correlation(close, open, 5), 5))) * rank(close)
    "alpha101_096": ["短线题材(Theme)"],  # (-1 * rank(decay_linear(correlation(rank(close), rank(volume), 5), 5)))
    "alpha101_097": ["短线题材(Theme)"],  # ((-1 * rank(decay_linear(correlation(open, volume, 5), 5))) * rank(decay_linear(correlation(rank(close), rank(volume), 5), 5)))
    "alpha101_098": ["进攻Alpha(Alpha)"],  # (-1 * rank(decay_linear(correlation(close, volume, 5), 5))) * rank(decay_linear(correlation(rank(high), rank(volume), 5), 5))
    "alpha101_099": ["短线题材(Theme)"],  # ((-1 * rank(decay_linear(correlation(close, open, 5), 5))) * rank(decay_linear(close, 5)))
    "alpha101_100": ["短线题材(Theme)"],  # ((-1 * rank(delta(close, 5))) * rank(decay_linear(correlation(close, open, 5), 5)))
    "alpha101_101": ["进攻Alpha(Alpha)"],  # ((-1 * rank(delta(close, 5))) * rank(decay_linear(correlation(close, open, 5), 5)))
}

# ── 关键词 → 维度启发式映射 ──
KEYWORD_DIMENSION_MAP: list[tuple[re.Pattern, str]] = [
    (re.compile(r"roe|roa|profit_margin|gross_profit|net_profit|operating_profit", re.I), "会计质量(Accounting)"),
    (re.compile(r"growth|revenue_growth|earnings_growth|sales_growth|yoy", re.I), "成长性(Growth)"),
    (re.compile(r"leverage|debt|liability|solvency|debt_to_asset|debt_to_equity", re.I), "杠杆风险(Leverage)"),
    (re.compile(r"current_ratio|quick_ratio|cash_ratio|liquid|coverage", re.I), "流动性偿债(Liquidity)"),
    (re.compile(r"efficiency|asset_turnover| receivable |payable|inventory", re.I), "运营效率(Efficiency)"),
    (re.compile(r"cash_flow|operate_cash|free_cash|ocf|ncf", re.I), "现金流质量(CashFlow)"),
    (re.compile(r"analyst|predicted_earnings|rating|recommend|target_price", re.I), "分析师预期(Analyst)"),
    (re.compile(r"size|market_cap|ln_cap|cube_of_size|smb|small_cap", re.I), "小盘SMB(SMB)"),
    (re.compile(r"momentum|roc_|rsi|macd|bias|trend|chg|returns?_", re.I), "进攻Alpha(Alpha)"),
    (re.compile(r"volatility|atr|var_|risk|downside|garman|parkinson", re.I), "防御底仓(Defense)"),
    (re.compile(r"volume|turnover|money_flow|cmf|obv|vwap|force_index|wvad|vmacd|vosc|vroc", re.I), "交易活跃(Activity)"),
    (re.compile(r"bb|ma_|ema_|sma_|wma_|kdj|cci|wr|william|adx|dx|aroon|apo|bop|ppo|trix", re.I), "技术摆动(Oscillator)"),
    (re.compile(r"pe_|pb_|ps_|pcf_|dividend|yield|book_to_price|ep_|bp_|sp_|cfp", re.I), "防御底仓(Defense)"),
    (re.compile(r"sentiment|news|north|margin|shibor|beta|concept|emotion", re.I), "短线题材(Theme)"),
]

# ── alpha191 特殊前缀映射 ──
ALPHA191_CATEGORY_MAP: dict[str, list[str]] = {
    "alpha": ["进攻Alpha(Alpha)"],
    "beta": ["防御底仓(Defense)"],
    "size": ["小盘SMB(SMB)"],
    "momentum": ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],
    "volatility": ["防御底仓(Defense)"],
    "liquidity": ["交易活跃(Activity)"],
    "quality": ["会计质量(Accounting)"],
    "growth": ["成长性(Growth)"],
    "value": ["防御底仓(Defense)"],
    "reversal": ["短线题材(Theme)", "技术摆动(Oscillator)"],
}

# ── qlib alpha158 子因子映射 ──
QLIB_SUFFIX_MAP: dict[str, list[str]] = {
    "MA": ["技术摆动(Oscillator)"],
    "VMA": ["交易活跃(Activity)"],
    "WVMA": ["交易活跃(Activity)"],
    "RSQR": ["技术摆动(Oscillator)"],
    "KLEN": ["技术摆动(Oscillator)"],
    "KVOL": ["交易活跃(Activity)"],
    "MID": ["防御底仓(Defense)"],
    "SLOPE": ["进攻Alpha(Alpha)"],
    "STD": ["防御底仓(Defense)"],
    "LOW": ["防御底仓(Defense)"],
    "HIGH": ["短线题材(Theme)"],
    "CORR": ["交易活跃(Activity)"],
    "CORD": ["交易活跃(Activity)"],
    "CNTP": ["短线题材(Theme)"],
    "CNTN": ["短线题材(Theme)"],
    "CNTD": ["短线题材(Theme)"],
    "SUMP": ["进攻Alpha(Alpha)"],
    "SUMN": ["防御底仓(Defense)"],
    "SUMD": ["技术摆动(Oscillator)"],
    "VSTD": ["交易活跃(Activity)"],
    "VMA": ["交易活跃(Activity)"],
    "VSUM": ["交易活跃(Activity)"],
    "VSTD": ["交易活跃(Activity)"],
    "VANK": ["交易活跃(Activity)"],
}


def assign_dimensions(factor_name: str, category: str | None) -> list[str]:
    """为单个因子分配维度（最多 2 个）。"""
    dims: list[str] = []

    # 1. alpha101: use semantic map
    if category == "alpha101" and factor_name in ALPHA101_SEMANTIC:
        return ALPHA101_SEMANTIC[factor_name]

    # 2. alpha191: use prefix-based map
    if category == "alpha191":
        for prefix, p_dims in ALPHA191_CATEGORY_MAP.items():
            if factor_name.lower().startswith(prefix):
                dims.extend(p_dims)
                break
        if dims:
            return dims[:2]
        return ["进攻Alpha(Alpha)"]

    # 3. qlib: use suffix-based map
    if category == "qlib":
        # Sort by suffix length descending so VMA matches before MA, VSTD before STD
        for suffix, q_dims in sorted(QLIB_SUFFIX_MAP.items(), key=lambda x: -len(x[0])):
            if factor_name.upper().endswith(suffix):
                return q_dims
        return ["防御底仓(Defense)"]

    # 4. Category-based default
    if category and category in CATEGORY_DIMENSION_MAP:
        dims.extend(CATEGORY_DIMENSION_MAP[category])

    # 5. Keyword matching for more specific assignment
    for pattern, dim in KEYWORD_DIMENSION_MAP:
        if pattern.search(factor_name):
            if dim not in dims:
                dims.append(dim)
            break

    # Fallback to a general default
    if not dims:
        dims = ["进攻Alpha(Alpha)"]

    return dims[:3]  # max 3 dimensions


def get_all_dims() -> list[str]:
    return DIMENSIONS


def main():
    parser = argparse.ArgumentParser(
        description="Assign 1000+ factors to 13 market dimensions"
    )
    parser.add_argument(
        "--output", default=None,
        help="Output CSV path (default: data_cache/temp/evaluation/market_analysis/dimension_factor_catalog.csv)",
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Print statistics only",
    )
    args = parser.parse_args()

    from analysis_v2.factors import FactorRegistry

    # Lazy-load all factors
    all_names = FactorRegistry.list_factors()

    # Group by dimension
    dim_factors: dict[str, list[dict]] = {d: [] for d in DIMENSIONS}

    for name in all_names:
        meta = FactorRegistry.get_meta(name)
        if meta is None:
            continue
        category = meta.get("category", "")

        dims = assign_dimensions(name, category)
        for dim in dims:
            dim_factors[dim].append({
                "factor": name,
                "category": category or "",
            })

    # Statistics
    print("=" * 80)
    print("  维度代理因子分配统计")
    print("=" * 80)
    total_assigned = 0
    for dim in DIMENSIONS:
        factors = dim_factors[dim]
        n = len(factors)
        total_assigned += n
        cats = defaultdict(int)
        for f in factors:
            cats[f["category"]] += 1
        cat_summary = ", ".join(f"{c}({v})" for c, v in sorted(cats.items(), key=lambda x: -x[1])[:5])
        print(f"  {dim:<24s}: {n:>4d} factors  [{cat_summary}]")

    print(f"\n  Total assignments: {total_assigned}")
    print(f"  Unique factors: {len(all_names)}")

    if args.stats:
        return

    # Write CSV
    output_path = args.output or "data_cache/temp/evaluation/market_analysis/dimension_factor_catalog.csv"
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dimension", "factor", "category"])

        for dim in DIMENSIONS:
            for entry in sorted(dim_factors[dim], key=lambda x: x["factor"]):
                writer.writerow([dim, entry["factor"], entry["category"]])

    print(f"\n  Catalog written: {output_path}")
    print(f"  Rows: {total_assigned}")


if __name__ == "__main__":
    main()
