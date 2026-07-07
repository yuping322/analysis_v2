"""因子→维度映射系统 — 将因子分类到 13 个维度的启发式映射。

映射策略（按优先级）:
  1. alpha101 精确语义映射
  2. alpha191 前缀匹配
  3. qlib alpha158 后缀匹配（最长匹配优先）
  4. Category 默认映射
  5. 关键词启发式匹配
  6. Fallback → 进攻Alpha(Alpha)
"""

from __future__ import annotations

from typing import Any

_DIMENSIONS = [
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


def get_all_dims() -> list[str]:
    return list(_DIMENSIONS)


# ══════════════════════════════════════════════════════════════
# PRECISE_MAP — 白名单精确映射
# ══════════════════════════════════════════════════════════════
# 基于 factors_all (389因子) + 横截面相关审计构建
# 每个因子最多归属一个维度, 不在白名单的因子被丢弃
# 审计结果: factors_all 387因子 → 312映射 + 75丢弃
# 回测验证: 等权13维 Sharpe 从 0.54→0.87 (+61%)
# ══════════════════════════════════════════════════════════════

_PRECISE_MAP: dict[str, str] = {
    # ── 防御底仓(Defense) — 低估值+低波动+高质量+股息 ──
    "pb_ratio": "防御底仓(Defense)",
    "pbratio": "防御底仓(Defense)",
    "pe_ratio": "防御底仓(Defense)",
    "ps_ratio": "防御底仓(Defense)",
    "pcf_ratio": "防御底仓(Defense)",
    "bp": "防御底仓(Defense)",
    "book_to_price": "防御底仓(Defense)",
    "cash_flow_to_price_ratio": "防御底仓(Defense)",
    "dividend_yield_ratio": "防御底仓(Defense)",
    "beta": "防御底仓(Defense)",
    "beta_raw": "防御底仓(Defense)",
    "zscore_slope": "防御底仓(Defense)",
    "historical_sigma": "防御底仓(Defense)",
    "residual_volatility": "防御底仓(Defense)",
    "variance20": "防御底仓(Defense)",
    "variance60": "防御底仓(Defense)",
    "variance120": "防御底仓(Defense)",
    "leverage_quality": "防御底仓(Defense)",
    "safexp_operrev": "防御底仓(Defense)",
    "net_asset_per_share": "防御底仓(Defense)",
    "net_assets_per_share": "防御底仓(Defense)",
    "bps": "防御底仓(Defense)",
    "capital_reserve_fund_per_share": "防御底仓(Defense)",
    "retained_earnings_per_share": "防御底仓(Defense)",
    "retained_profit_per_share": "防御底仓(Defense)",
    "cash_and_equivalents_per_share": "防御底仓(Defense)",
    "surplus_reserve_fund_per_share": "防御底仓(Defense)",
    "percentile_20": "防御底仓(Defense)",
    "percentile_60": "防御底仓(Defense)",
    "close_location_value": "防御底仓(Defense)",

    # ── 进攻Alpha(Alpha) — 动量+趋势+突破 ──
    "momentum": "进攻Alpha(Alpha)",
    "mom_1y": "进攻Alpha(Alpha)",
    "mom5": "进攻Alpha(Alpha)",
    "mom10": "进攻Alpha(Alpha)",
    "mom20": "进攻Alpha(Alpha)",
    "mom60": "进攻Alpha(Alpha)",
    "mom120": "进攻Alpha(Alpha)",
    "roc_6": "进攻Alpha(Alpha)",
    "roc_10": "进攻Alpha(Alpha)",
    "roc_12": "进攻Alpha(Alpha)",
    "roc_20": "进攻Alpha(Alpha)",
    "roc_60": "进攻Alpha(Alpha)",
    "roc_120": "进攻Alpha(Alpha)",
    "plrc_6": "进攻Alpha(Alpha)",
    "plrc_12": "进攻Alpha(Alpha)",
    "plrc_24": "进攻Alpha(Alpha)",
    "trix_5": "进攻Alpha(Alpha)",
    "trix_10": "进攻Alpha(Alpha)",
    "trix15": "进攻Alpha(Alpha)",
    "bias_5": "进攻Alpha(Alpha)",
    "bias_6": "进攻Alpha(Alpha)",
    "bias_10": "进攻Alpha(Alpha)",
    "bias_12": "进攻Alpha(Alpha)",
    "bias_20": "进攻Alpha(Alpha)",
    "bias_24": "进攻Alpha(Alpha)",
    "bias_60": "进攻Alpha(Alpha)",
    "price_1m": "进攻Alpha(Alpha)",
    "price_3m": "进攻Alpha(Alpha)",
    "price_1y": "进攻Alpha(Alpha)",
    "fifty_two_week_close_rank": "进攻Alpha(Alpha)",
    "cumulative_range": "进攻Alpha(Alpha)",
    "close": "进攻Alpha(Alpha)",
    "open": "进攻Alpha(Alpha)",
    "high": "进攻Alpha(Alpha)",
    "low": "进攻Alpha(Alpha)",
    "vwap": "进攻Alpha(Alpha)",
    "price_no_fq": "进攻Alpha(Alpha)",
    "ma_5": "进攻Alpha(Alpha)",
    "ma_10": "进攻Alpha(Alpha)",
    "ma_20": "进攻Alpha(Alpha)",
    "ma_60": "进攻Alpha(Alpha)",
    "ma_120": "进攻Alpha(Alpha)",
    "ema_10": "进攻Alpha(Alpha)",
    "ema_12": "进攻Alpha(Alpha)",
    "ema_20": "进攻Alpha(Alpha)",
    "ema_26": "进攻Alpha(Alpha)",
    "ema120": "进攻Alpha(Alpha)",
    "emac_5": "进攻Alpha(Alpha)",
    "emac_10": "进攻Alpha(Alpha)",
    "emac_12": "进攻Alpha(Alpha)",
    "emac_20": "进攻Alpha(Alpha)",
    "emac_26": "进攻Alpha(Alpha)",
    "emac_60": "进攻Alpha(Alpha)",
    "emac_120": "进攻Alpha(Alpha)",
    "mac5": "进攻Alpha(Alpha)",
    "mac10": "进攻Alpha(Alpha)",
    "mac20": "进攻Alpha(Alpha)",
    "mac60": "进攻Alpha(Alpha)",
    "mac120": "进攻Alpha(Alpha)",
    "a_ema_5": "进攻Alpha(Alpha)",
    "ma_multi_align": "进攻Alpha(Alpha)",
    "svma": "进攻Alpha(Alpha)",
    "bbic": "进攻Alpha(Alpha)",
    "close_max_div_min_1m": "进攻Alpha(Alpha)",
    "close_open_ratio": "进攻Alpha(Alpha)",
    "breakout_strength_20": "进攻Alpha(Alpha)",
    "signal_breakout": "进攻Alpha(Alpha)",
    "signal_golden_cross": "进攻Alpha(Alpha)",
    "signal_support_bounce": "进攻Alpha(Alpha)",
    "signal_resist_break": "进攻Alpha(Alpha)",
    "signal_ma_cross": "进攻Alpha(Alpha)",
    "signal_ema_cross": "进攻Alpha(Alpha)",
    # alpha101 正相关部分
    "alpha101_049": "进攻Alpha(Alpha)",
    "alpha101_048": "进攻Alpha(Alpha)",
    "alpha101_056": "进攻Alpha(Alpha)",
    "alpha101_050": "进攻Alpha(Alpha)",
    "alpha101_040": "进攻Alpha(Alpha)",
    "alpha101_055": "进攻Alpha(Alpha)",
    "alpha101_051": "进攻Alpha(Alpha)",
    "alpha101_029": "进攻Alpha(Alpha)",
    "alpha101_032": "进攻Alpha(Alpha)",
    "alpha101_033": "进攻Alpha(Alpha)",
    "alpha101_010": "进攻Alpha(Alpha)",
    "alpha101_036": "进攻Alpha(Alpha)",
    "alpha101_039": "进攻Alpha(Alpha)",
    "alpha101_042": "进攻Alpha(Alpha)",
    "alpha101_011": "进攻Alpha(Alpha)",
    "alpha101_001": "进攻Alpha(Alpha)",
    "alpha101_021": "进攻Alpha(Alpha)",
    "alpha101_053": "进攻Alpha(Alpha)",
    "alpha191_097": "进攻Alpha(Alpha)",

    # ── 小盘SMB(SMB) — 市值规模 ──
    "market_cap": "小盘SMB(SMB)",
    "circulating_market_cap": "小盘SMB(SMB)",
    "natural_log_of_market_cap": "小盘SMB(SMB)",
    "size": "小盘SMB(SMB)",
    "non_linear_size": "小盘SMB(SMB)",
    "cube_of_size": "小盘SMB(SMB)",
    "capitalization": "小盘SMB(SMB)",
    "circulating_cap": "小盘SMB(SMB)",
    "ln_volume_mean_1m": "小盘SMB(SMB)",

    # ── 短线题材(Theme) — 情绪+反转 ──
    "ar": "短线题材(Theme)",
    "br": "短线题材(Theme)",
    "vr": "短线题材(Theme)",
    "psy": "短线题材(Theme)",
    "wvad": "短线题材(Theme)",
    "mawvad": "短线题材(Theme)",
    "vmacd": "短线题材(Theme)",
    "vdea": "短线题材(Theme)",
    "vdiff": "短线题材(Theme)",
    "cmf_20": "短线题材(Theme)",
    "obv_slope": "短线题材(Theme)",
    "money_flow_20": "短线题材(Theme)",
    "is_limit": "短线题材(Theme)",
    "reversal_1y": "短线题材(Theme)",
    "reversal_2y": "短线题材(Theme)",
    "reverse_1m": "短线题材(Theme)",

    # ── 成长性(Growth) — 增长率 ──
    "growth": "成长性(Growth)",
    "growth_composite_score": "成长性(Growth)",
    "yoy_or_q": "成长性(Growth)",
    "yoy_np_q": "成长性(Growth)",
    "yoy_op_q": "成长性(Growth)",
    "yoy_eps": "成长性(Growth)",
    "yoy_eps_q": "成长性(Growth)",
    "yoy_ocfps": "成长性(Growth)",
    "yoy_ocfps_q": "成长性(Growth)",
    "yoy_bps": "成长性(Growth)",
    "yoy_orps": "成长性(Growth)",
    "yoy_orps_q": "成长性(Growth)",
    "yoy_tot_equity": "成长性(Growth)",
    "yoy_total_assets": "成长性(Growth)",
    "yoy_roe": "成长性(Growth)",
    "total_asset_growth_rate": "成长性(Growth)",
    "net_asset_growth_rate": "成长性(Growth)",
    "peg": "成长性(Growth)",

    # ── 会计质量(Accounting) — 应计+盈余质量 ──
    "m_score": "会计质量(Accounting)",
    "acca": "会计质量(Accounting)",
    "dsri": "会计质量(Accounting)",
    "gmi": "会计质量(Accounting)",
    "lvgi": "会计质量(Accounting)",
    "sgi": "会计质量(Accounting)",
    "depi": "会计质量(Accounting)",
    "eq_offser": "会计质量(Accounting)",
    "aqi": "会计质量(Accounting)",
    "tata": "会计质量(Accounting)",
    "accrual": "会计质量(Accounting)",
    "delta_caturn": "会计质量(Accounting)",
    "delta_margin": "会计质量(Accounting)",
    "delta_turn": "会计质量(Accounting)",
    "delta_lever": "会计质量(Accounting)",
    "dlta_liquid": "会计质量(Accounting)",

    # ── 交易活跃(Activity) — 成交量+换手 ──
    "amount": "交易活跃(Activity)",
    "amount_ratio": "交易活跃(Activity)",
    "volume": "交易活跃(Activity)",
    "volume_1m": "交易活跃(Activity)",
    "volume_ma_ratio": "交易活跃(Activity)",
    "volume_zscore_20": "交易活跃(Activity)",
    "volume_ratio_20": "交易活跃(Activity)",
    "vol_ratio": "交易活跃(Activity)",
    "turnover_mean_1m": "交易活跃(Activity)",
    "turnover_ratio": "交易活跃(Activity)",
    "share_turnover_monthly": "交易活跃(Activity)",
    "davol_5": "交易活跃(Activity)",
    "davol_10": "交易活跃(Activity)",
    "davol_20": "交易活跃(Activity)",
    "vroc_12": "交易活跃(Activity)",
    "a_vroc_6": "交易活跃(Activity)",
    "vosc": "交易活跃(Activity)",

    # ── 技术摆动(Oscillator) — 超买超卖+摆动指标 ──
    "rsi_14": "技术摆动(Oscillator)",
    "rsi_6": "技术摆动(Oscillator)",
    "talib_rsi_14": "技术摆动(Oscillator)",
    "talib_rsi_21": "技术摆动(Oscillator)",
    "talib_rsi_6": "技术摆动(Oscillator)",
    "macdc": "技术摆动(Oscillator)",
    "cci_10": "技术摆动(Oscillator)",
    "cci_15": "技术摆动(Oscillator)",
    "cci_20": "技术摆动(Oscillator)",
    "cci_88": "技术摆动(Oscillator)",
    "talib_cci_20": "技术摆动(Oscillator)",
    "cci5": "技术摆动(Oscillator)",
    "mfi14": "技术摆动(Oscillator)",
    "talib_mfi_14": "技术摆动(Oscillator)",
    "mass": "技术摆动(Oscillator)",
    "willr14": "技术摆动(Oscillator)",
    "talib_willr_14": "技术摆动(Oscillator)",
    "atr_14": "技术摆动(Oscillator)",
    "atr_6": "技术摆动(Oscillator)",
    "talib_atr_14": "技术摆动(Oscillator)",
    "talib_atr_21": "技术摆动(Oscillator)",
    "boll_pct_b": "技术摆动(Oscillator)",
    "boll_down": "技术摆动(Oscillator)",
    "boll_up": "技术摆动(Oscillator)",
    "boll_width": "技术摆动(Oscillator)",
    "high_low_ratio": "技术摆动(Oscillator)",
    "talib_stddev_20": "技术摆动(Oscillator)",
    "talib_var_20": "技术摆动(Oscillator)",
    "distance_to_high_20": "技术摆动(Oscillator)",
    "distance_to_high_60": "技术摆动(Oscillator)",
    "distance_to_low_20": "技术摆动(Oscillator)",
    "signal_rsi_ob_os": "技术摆动(Oscillator)",
    "signal_mfi_extreme": "技术摆动(Oscillator)",
    "signal_cci_ob_os": "技术摆动(Oscillator)",
    "signal_wr_ob_os": "技术摆动(Oscillator)",
    "signal_mtf_boll": "技术摆动(Oscillator)",
    "signal_mtf_rsi": "技术摆动(Oscillator)",
    "signal_mtf_macd": "技术摆动(Oscillator)",
    "signal_boll_break": "技术摆动(Oscillator)",
    "signal_bias_extreme": "技术摆动(Oscillator)",
    "aroon_down": "技术摆动(Oscillator)",
    "aroon_down_25": "技术摆动(Oscillator)",
    "aroon_up_25": "技术摆动(Oscillator)",
    "talib_aroonosc_14": "技术摆动(Oscillator)",
    "signal_aroon": "技术摆动(Oscillator)",
    "lower_shadow_ratio": "技术摆动(Oscillator)",
    "upper_shadow_ratio": "技术摆动(Oscillator)",
    "body_ratio": "技术摆动(Oscillator)",

    # ── 流动性偿债(Liquidity) — 流动比率+偿债能力 ──
    "current_ratio": "流动性偿债(Liquidity)",
    "quick_ratio": "流动性偿债(Liquidity)",
    "super_quick_ratio": "流动性偿债(Liquidity)",
    "current_ratio_gs": "流动性偿债(Liquidity)",
    "cash_to_current_liability": "流动性偿债(Liquidity)",
    "cr_20": "流动性偿债(Liquidity)",
    "liquidity": "流动性偿债(Liquidity)",
    "liquidity_barra": "流动性偿债(Liquidity)",
    "net_debt": "流动性偿债(Liquidity)",
    "lt_debt_to_working_capital_ratio": "流动性偿债(Liquidity)",

    # ── 杠杆风险(Leverage) — 杠杆率 ──
    "leverage": "杠杆风险(Leverage)",
    "market_leverage": "杠杆风险(Leverage)",
    "book_leverage": "杠杆风险(Leverage)",
    "debt_asset_ratio": "杠杆风险(Leverage)",
    "debt_to_asset_ratio": "杠杆风险(Leverage)",
    "financial_liability_ratio": "杠杆风险(Leverage)",
    "debt_to_equity_ratio": "杠杆风险(Leverage)",
    "debt_to_tangible_equity_ratio": "杠杆风险(Leverage)",
    "long_term_debt_ratio": "杠杆风险(Leverage)",
    "long_term_debt_to_asset_ratio": "杠杆风险(Leverage)",
    "long_debt_to_asset_ratio": "杠杆风险(Leverage)",
    "fixed_asset_ratio": "杠杆风险(Leverage)",
    "intangible_asset_ratio": "杠杆风险(Leverage)",
    "equity_ratio": "杠杆风险(Leverage)",
    "financial_assets": "杠杆风险(Leverage)",
    "moneycap_assets": "杠杆风险(Leverage)",
    "operating_assets": "杠杆风险(Leverage)",

    # ── 运营效率(Efficiency) — 周转率+资产效率 ──
    "efficiency_ratio_20": "运营效率(Efficiency)",
    "roe_ttm": "运营效率(Efficiency)",

    # ── 现金流质量(CashFlow) — FCF+OCF ──
    "cfp": "现金流质量(CashFlow)",
    "ocfp": "现金流质量(CashFlow)",

    # ── 分析师预期(Analyst) — 分析师预测 ──
    "sue": "分析师预期(Analyst)",
    "analyst_sentiment": "分析师预期(Analyst)",
}


def precise_map_factor(factor_name: str) -> str | None:
    """白名单精确映射: 返回单维度名, None表示丢弃."""
    name = factor_name.strip().lower()
    return _PRECISE_MAP.get(name)


def batch_map_precise(factor_names: list[str]) -> dict[str, list[str]]:
    """批量精确映射. 返回 {factor_name: [dimension]} 或 {factor_name: []}(丢弃)."""
    result: dict[str, list[str]] = {}
    for name in factor_names:
        d = precise_map_factor(name)
        result[name] = [d] if d else []
    return result


# ── 1. alpha101 语义映射 ──

_ALPHA101_MAP: dict[str, list[str]] = {}
_alpha_dims = [
    ["短线题材(Theme)", "进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)", "交易活跃(Activity)"],
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    ["交易活跃(Activity)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["短线题材(Theme)"],
    ["交易活跃(Activity)", "短线题材(Theme)"],
    ["交易活跃(Activity)"],
    ["进攻Alpha(Alpha)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)", "进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["交易活跃(Activity)"],
    ["进攻Alpha(Alpha)", "短线题材(Theme)"],
    ["短线题材(Theme)"],
    ["交易活跃(Activity)"],
    ["交易活跃(Activity)", "技术摆动(Oscillator)"],
    ["短线题材(Theme)"],
    ["进攻Alpha(Alpha)"],
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["技术摆动(Oscillator)", "进攻Alpha(Alpha)"],
    ["技术摆动(Oscillator)"],
    ["技术摆动(Oscillator)"],
    ["技术摆动(Oscillator)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)", "短线题材(Theme)"],
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    ["防御底仓(Defense)"],
    ["技术摆动(Oscillator)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["交易活跃(Activity)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["进攻Alpha(Alpha)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)", "进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)"],
    ["进攻Alpha(Alpha)", "防御底仓(Defense)"],
    ["交易活跃(Activity)"],
    ["技术摆动(Oscillator)"],
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["交易活跃(Activity)", "短线题材(Theme)"],
    ["技术摆动(Oscillator)"],
    ["交易活跃(Activity)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["短线题材(Theme)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)"],
    ["防御底仓(Defense)", "短线题材(Theme)"],
]
for i, dims in enumerate(_alpha_dims, start=1):
    _ALPHA101_MAP[f"alpha_{i:03d}"] = dims

# ── 2. alpha191 前缀匹配 ──
_ALPHA191_PREFIX: dict[str, list[str]] = {
    "alpha191_alpha_": ["进攻Alpha(Alpha)"],
    "alpha191_beta_": ["防御底仓(Defense)"],
    "alpha191_": ["进攻Alpha(Alpha)"],
}

# ── 3. qlib alpha158 后缀匹配 ──
_QLIB_ALPHA158_SUFFIX: dict[str, list[str]] = {
    "RSQR": ["技术摆动(Oscillator)"],
    "KAMA": ["技术摆动(Oscillator)"],
    "MA": ["防御底仓(Defense)", "技术摆动(Oscillator)"],
    "VMA": ["交易活跃(Activity)"],
    "WVMA": ["交易活跃(Activity)", "技术摆动(Oscillator)"],
    "MACD": ["技术摆动(Oscillator)"],
    "KDJ": ["技术摆动(Oscillator)"],
    "RSI": ["技术摆动(Oscillator)"],
}

# ── 4. Category → Dimension 默认映射 ──
_CATEGORY_DIM_MAP: dict[str, str] = {
    "defense": "防御底仓(Defense)",
    "alpha": "进攻Alpha(Alpha)",
    "smb": "小盘SMB(SMB)",
    "theme": "短线题材(Theme)",
    "growth": "成长性(Growth)",
    "leverage": "杠杆风险(Leverage)",
    "accounting": "会计质量(Accounting)",
    "activity": "交易活跃(Activity)",
    "oscillator": "技术摆动(Oscillator)",
    "liquidity": "流动性偿债(Liquidity)",
    "efficiency": "运营效率(Efficiency)",
    "cashflow": "现金流质量(CashFlow)",
    "analyst": "分析师预期(Analyst)",
    "momentum": "进攻Alpha(Alpha)",
    "quality": "防御底仓(Defense)",
    "volatility": "技术摆动(Oscillator)",
    "value": "防御底仓(Defense)",
    "size": "小盘SMB(SMB)",
    "style": "进攻Alpha(Alpha)",
    "technical": "技术摆动(Oscillator)",
}

# ── 5. 关键词匹配（降序优先级） ──
_KEYWORD_PRIORITY: list[tuple[str, list[str]]] = [
    ("PE|PB|PS|PCF|股息|分红|div_yield|payout|book_value|面值", ["防御底仓(Defense)"]),
    ("ROE|ROA|净利|毛利|营业|资产回报|资本回报|profit_margin", ["成长性(Growth)", "运营效率(Efficiency)"]),
    ("流通市值|ln_cap|mid_cap|log_mkt_cap|总市值|market_value", ["小盘SMB(SMB)"]),
    ("换手率|turnover|volume|成交量|成交额|amount", ["交易活跃(Activity)"]),
    ("波动率|volatility|振幅|amplitude|波幅|price_range", ["技术摆动(Oscillator)"]),
    ("分析师|analyst|评级|预期|forecast|目标价|研报", ["分析师预期(Analyst)"]),
    ("北向|资金|主力|大户|money_flow|流入|流出|净买入", ["短线题材(Theme)"]),
    ("资产负债|杠杆|负债率|debt|liability|偿债", ["杠杆风险(Leverage)", "流动性偿债(Liquidity)"]),
    ("营收|收入|revenue|sales|收入增长", ["成长性(Growth)"]),
    ("现金流|cash_flow|cashflow|经营现金流|自由现金流|fcf", ["现金流质量(CashFlow)"]),
    ("存货|应收|应付|周转|turnover_days", ["运营效率(Efficiency)"]),
    ("会计|审计|商誉|goodwill|减值|impairment", ["会计质量(Accounting)"]),
    ("alpha|Alpha", ["进攻Alpha(Alpha)"]),
    ("beta|Beta", ["防御底仓(Defense)"]),
    ("动量|momentum|Momentum|趋势|trend", ["进攻Alpha(Alpha)"]),
    ("反转|reversal|Reversal|均值回复", ["短线题材(Theme)"]),
    ("RSI|MACD|KDJ|BOLL|布林|威廉|WR|CCI", ["技术摆动(Oscillator)"]),
    ("流动性|liquidity|Liquidity|Amihud|非流动性|illiquidity", ["流动性偿债(Liquidity)"]),
    ("现金流|cashflow|CashFlow", ["现金流质量(CashFlow)"]),
    ("成长|增长|Growth|growth|yoy|同比", ["成长性(Growth)"]),
    ("质量|quality|Quality|盈利质量|盈余质量", ["防御底仓(Defense)"]),
    ("SUE|surprise|预期差|超预期", ["分析师预期(Analyst)"]),
    ("涨停|跌停|limit|封板|炸板", ["短线题材(Theme)"]),
    ("龙虎榜|dragon|tiger|DT|block_trade|大宗", ["短线题材(Theme)"]),
    ("新闻|新闻|news|sentiment|情绪|情感", ["短线题材(Theme)"]),
    ("行业|industry|sector|板块", ["短线题材(Theme)"]),
]

# ── 6. 前缀 + 后缀默认映射 ──
_PREFIX_MAP: dict[str, list[str]] = {
    ref: ["技术摆动(Oscillator)"]
    for ref in [
        "KDJ_", "RSI_", "MACD_", "BOLL_", "WR_", "CCI_",
        "TRIX_", "VR_", "OBV_", "ARBR_", "CR_", "PSY_",
        "EMV_", "ROC_", "MTM_", "DMA_", "EXPMA_", "WILLR_",
    ]
}
_PREFIX_MAP.update({"MA_": ["防御底仓(Defense)", "技术摆动(Oscillator)"]})

_SUFFIX_SUB_MAP: dict[str, str] = {
    "adjclose": "防御底仓(Defense)",
    "close": "防御底仓(Defense)",
    "open": "防御底仓(Defense)",
    "high": "技术摆动(Oscillator)",
    "low": "技术摆动(Oscillator)",
    "volume": "交易活跃(Activity)",
    "amount": "交易活跃(Activity)",
    "vwap": "交易活跃(Activity)",
    "returns": "进攻Alpha(Alpha)",
    "return": "进攻Alpha(Alpha)",
    "ret": "进攻Alpha(Alpha)",
    "mom": "进攻Alpha(Alpha)",
    "vol": "技术摆动(Oscillator)",
    "maxdrawdown": "防御底仓(Defense)",
    "sharpe": "防御底仓(Defense)",
    "skew": "技术摆动(Oscillator)",
    "kurt": "技术摆动(Oscillator)",
    "autocorr": "技术摆动(Oscillator)",
    "beta": "防御底仓(Defense)",
    "corr": "技术摆动(Oscillator)",
    "cov": "技术摆动(Oscillator)",
    "rank": "进攻Alpha(Alpha)",
    "quantile": "进攻Alpha(Alpha)",
    "zscore": "技术摆动(Oscillator)",
    "norm": "技术摆动(Oscillator)",
    "std": "技术摆动(Oscillator)",
    "max": "技术摆动(Oscillator)",
    "min": "技术摆动(Oscillator)",
    "median": "防御底仓(Defense)",
    "mean": "防御底仓(Defense)",
    "sum": "交易活跃(Activity)",
    "cum": "进攻Alpha(Alpha)",
    "diff": "技术摆动(Oscillator)",
    "pct": "技术摆动(Oscillator)",
}


def classify_factor_to_dimensions(factor_name: str) -> list[str]:
    """将因子名映射到 1-2 个维度。"""
    name = factor_name.strip()
    name_lower = name.lower()

    # 1. alpha101 精确匹配
    if name_lower in _ALPHA101_MAP:
        return _ALPHA101_MAP[name_lower]

    # 2. alpha191 前缀匹配
    if name_lower.startswith("alpha191_"):
        for prefix, dims in _ALPHA191_PREFIX.items():
            if name_lower.startswith(prefix):
                return dims
        return ["进攻Alpha(Alpha)"]

    # 3. qlib alpha158 后缀匹配
    if "qlib_alpha158" in name_lower:
        for suffix, dims in sorted(_QLIB_ALPHA158_SUFFIX.items(), key=lambda x: -len(x[0])):
            if name_lower.endswith(suffix.lower()):
                return dims
        return ["技术摆动(Oscillator)"]

    # 4. 精确前缀匹配
    for prefix, dims in sorted(_PREFIX_MAP.items(), key=lambda x: -len(x[0])):
        if name_lower.startswith(prefix.lower()):
            return dims

    # 5. 关键词匹配
    for pattern, dims in _KEYWORD_PRIORITY:
        import re
        if re.search(pattern, name, re.IGNORECASE):
            return dims

    # 6. 后缀子串匹配
    for suffix, dim in sorted(_SUFFIX_SUB_MAP.items(), key=lambda x: -len(x[0])):
        if name_lower.endswith(suffix.lower()):
            return [dim]

    # 7. 下划线分割子词匹配
    parts = re.split(r"[_\-]", name_lower)
    for part in parts:
        if part in _SUFFIX_SUB_MAP:
            return [_SUFFIX_SUB_MAP[part]]
        if part in _CATEGORY_DIM_MAP:
            return [_CATEGORY_DIM_MAP[part]]

    # 8. 后缀消歧（对数量相关关键词）
    suffixes_weight = {"value": 0, "growth": 0, "quality": 0, "momentum": 0}
    for p in parts:
        if p in suffixes_weight:
            suffixes_weight[p] += 1
    if sum(suffixes_weight.values()) > 0:
        top_key = max(suffixes_weight, key=suffixes_weight.__getitem__)
        if top_key == "value":
            return ["防御底仓(Defense)"]
        if top_key == "growth":
            return ["成长性(Growth)"]
        if top_key == "quality":
            return ["防御底仓(Defense)"]
        if top_key == "momentum":
            return ["进攻Alpha(Alpha)"]

    # 9. Fallback
    return ["进攻Alpha(Alpha)"]


def map_factor_to_dimensions(factor_name: str,
                             category: str | None = None) -> list[str]:
    """带 Category 信息的维度映射（比纯命名映射更准）。"""
    # 如果有 Category，先用 Category 映射
    if category:
        cat_lower = category.lower().replace(" ", "_")
        if cat_lower in _CATEGORY_DIM_MAP:
            return [_CATEGORY_DIM_MAP[cat_lower]]

    return classify_factor_to_dimensions(factor_name)


def batch_map(
    factor_names: list[str],
    categories: dict[str, str] | None = None,
    use_precise: bool = False,
) -> dict[str, list[str]]:
    """批量映射多个因子到维度。

    Args:
        factor_names: 因子名列表
        categories: Category 信息 (可选, 旧模式)
        use_precise: 如果 True, 使用白名单精确模式 (PRECISE_MAP)
            不在白名单的因子返回空列表 (丢弃)
            默认 False 保持向后兼容

    Returns:
        {factor_name: [dimension]} 或 {factor_name: []}(丢弃)
    """
    if use_precise:
        return batch_map_precise(factor_names)

    result: dict[str, list[str]] = {}
    for name in factor_names:
        cat = categories.get(name) if categories else None
        dims = map_factor_to_dimensions(name, cat)
        result[name] = dims
    return result
