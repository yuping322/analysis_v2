"""13 维因子映射 — 仅含 core 层真正需要的白名单精确映射符号。

模块内容：
  - `_DIMENSIONS`：13 个维度字符串常量。
  - `_PRECISE_MAP`：约 312 个因子名 → 单维度的精确白名单（factors_all 387 因子
    → 312 映射 + 75 丢弃；审计依据见 evaluation.statistics.scoring.dimension_mapping
    注释；其余 alpha101/alpha191/qlib158/Category 等启发式映射仍在 evaluation 层，
    core 不依赖）。
  - `precise_map_factor(name)`：单因子精确查表，未命中返回 None。
  - `batch_map_precise(names)`：批量精确查表，返回 {name: [dim]} 或 {name: []}。
  - `get_all_dims()`：返回 `_DIMENSIONS` 拷贝。

历史：原位于 `analysis_v2.evaluation.statistics.dimension_mapping`（评估层，
Layer 1），是 `core/dim_score_cache` 13 维 z-score 缓存的查表基础。2026-07-31
下沉到 core（Layer 0）以消除 `core → evaluation` 的反向依赖，保持公共 API
不变 —— `evaluation.statistics.scoring.dimension_mapping` 与
`evaluation.statistics.dimension_mapping` 现已改为 re-export 此模块符号。
"""

from __future__ import annotations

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

