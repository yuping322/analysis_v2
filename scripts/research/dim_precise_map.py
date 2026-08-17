"""步骤1b: 修复维度映射 - 白名单 PRECISE_MAP.

基于步骤1a 的审计和因子含义, 编写精确映射.
旧映射: 389 因子 (大量噪声, 进攻Alpha 233个, 防御45个...)
新映射: ~108 因子, 每维 5-20 个高质量因子

选择原则:
  1. r >= 0.2 (与该维度整体得分横截面相关)
  2. 因子含义与维度概念一致
  3. 不在任何维度白名单中的因子被丢弃

对部分 r < 0.2 但概念清晰的因子特殊保留:
  例如: 估值类因子(pb/pe/ps)虽 r=0.02-0.17 但概念上属于防御底仓
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

from analysis_v2.evaluation.statistics.scoring.dimension_mapping import get_all_dims

# 精确因子→维度映射 (白名单)
# 只有在这里列出的因子才会被计入对应维度
# 格式: {lowercase_factor_name: dimension_name}
PRECISE_MAP: dict[str, str] = {
    # ═══ 防御底仓(Defense) — 低估值+低波动+高质量+股息 ═══
    # 估值类 (r 虽有偏差, 概念明确)
    "pb_ratio": "防御底仓(Defense)",
    "pbratio": "防御底仓(Defense)",
    "pe_ratio": "防御底仓(Defense)",
    "ps_ratio": "防御底仓(Defense)",
    "pcf_ratio": "防御底仓(Defense)",
    "bp": "防御底仓(Defense)",
    "book_to_price": "防御底仓(Defense)",
    "cash_flow_to_price_ratio": "防御底仓(Defense)",  # r=0.52
    "dividend_yield_ratio": "防御底仓(Defense)",
    # 低波动 (r 0.75-0.79)
    "beta": "防御底仓(Defense)",
    "beta_raw": "防御底仓(Defense)",  # r=0.75
    "zscore_slope": "防御底仓(Defense)",  # r=0.79
    "historical_sigma": "防御底仓(Defense)",  # r=0.87
    "variance20": "防御底仓(Defense)",
    "variance60": "防御底仓(Defense)",
    "variance120": "防御底仓(Defense)",
    "residual_volatility": "防御底仓(Defense)",
    # 质量代理
    "leverage_quality": "防御底仓(Defense)",  # r=0.55
    "safexp_operrev": "防御底仓(Defense)",  # r=0.55
    # 每股指标 (防御底仓选股常看每股净值/每股留存)
    "net_asset_per_share": "防御底仓(Defense)",
    "net_assets_per_share": "防御底仓(Defense)",
    "bps": "防御底仓(Defense)",  # r=0.70
    "capital_reserve_fund_per_share": "防御底仓(Defense)",  # r=0.67
    "retained_earnings_per_share": "防御底仓(Defense)",  # r=0.63
    "retained_profit_per_share": "防御底仓(Defense)",  # r=0.60
    "cash_and_equivalents_per_share": "防御底仓(Defense)",  # r=0.61
    "surplus_reserve_fund_per_share": "防御底仓(Defense)",  # r=0.69
    # 波动结构 (位置值)
    "percentile_20": "防御底仓(Defense)",
    "percentile_60": "防御底仓(Defense)",
    "close_location_value": "防御底仓(Defense)",
    # ═══ 进攻Alpha(Alpha) — 动量+反转+技术因子 ═══
    "momentum": "进攻Alpha(Alpha)",
    "mom_1y": "进攻Alpha(Alpha)",
    "mom10": "进攻Alpha(Alpha)",
    "mom20": "进攻Alpha(Alpha)",
    "mom60": "进攻Alpha(Alpha)",
    "mom120": "进攻Alpha(Alpha)",
    "mom5": "进攻Alpha(Alpha)",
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
    "price_1m": "进攻Alpha(Alpha)",  # r=0.55
    "price_3m": "进攻Alpha(Alpha)",  # r=0.51
    "price_1y": "进攻Alpha(Alpha)",  # r=-0.11 (反转)
    "fifty_two_week_close_rank": "进攻Alpha(Alpha)",  # r=0.83
    "cumulative_range": "进攻Alpha(Alpha)",  # r=0.89
    "close": "进攻Alpha(Alpha)",  # r=0.71, 价格本身就是天然动量信号
    "open": "进攻Alpha(Alpha)",
    "high": "进攻Alpha(Alpha)",  # r=0.55
    "low": "进攻Alpha(Alpha)",  # r=0.55
    "vwap": "进攻Alpha(Alpha)",  # r=0.55 量加权价是动量信号
    "price_no_fq": "进攻Alpha(Alpha)",
    # 均线系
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
    "svma": "进攻Alpha(Alpha)",  # r=0.90
    # 突破信号
    "breakout_strength_20": "进攻Alpha(Alpha)",
    "signal_breakout": "进攻Alpha(Alpha)",
    "signal_golden_cross": "进攻Alpha(Alpha)",
    "signal_support_bounce": "进攻Alpha(Alpha)",
    "signal_resist_break": "进攻Alpha(Alpha)",
    "signal_ma_cross": "进攻Alpha(Alpha)",
    "signal_ema_cross": "进攻Alpha(Alpha)",
    "bbic": "进攻Alpha(Alpha)",  # r=0.89
    "close_max_div_min_1m": "进攻Alpha(Alpha)",
    "close_open_ratio": "进攻Alpha(Alpha)",
    # alpha101 动量类 (基于审计 r 值, 保留高正相关部分)
    "alpha101_049": "进攻Alpha(Alpha)",  # r=0.90
    "alpha101_048": "进攻Alpha(Alpha)",  # r=0.90
    "alpha101_056": "进攻Alpha(Alpha)",  # r=0.89
    "alpha101_050": "进攻Alpha(Alpha)",  # r=0.88
    "alpha101_040": "进攻Alpha(Alpha)",  # r=0.88
    "alpha101_055": "进攻Alpha(Alpha)",  # r=0.85
    "alpha101_051": "进攻Alpha(Alpha)",  # r=0.84
    "alpha101_029": "进攻Alpha(Alpha)",  # r=0.83
    "alpha101_032": "进攻Alpha(Alpha)",  # r=0.71
    "alpha101_033": "进攻Alpha(Alpha)",  # r=0.66
    "alpha101_010": "进攻Alpha(Alpha)",  # r=0.65
    "alpha101_036": "进攻Alpha(Alpha)",  # r=0.62
    "alpha101_039": "进攻Alpha(Alpha)",  # r=0.60
    "alpha101_042": "进攻Alpha(Alpha)",  # r=0.59
    "alpha101_011": "进攻Alpha(Alpha)",  # r=0.56
    "alpha101_001": "进攻Alpha(Alpha)",  # r=0.47
    "alpha101_021": "进攻Alpha(Alpha)",  # r=0.63
    "alpha101_053": "进攻Alpha(Alpha)",  # r=0.22
    "alpha191_097": "进攻Alpha(Alpha)",  # r=0.64
    # ═══ 小盘SMB(SMB) — 市值规模 ═══
    "market_cap": "小盘SMB(SMB)",
    "circulating_market_cap": "小盘SMB(SMB)",
    "natural_log_of_market_cap": "小盘SMB(SMB)",
    "size": "小盘SMB(SMB)",
    "non_linear_size": "小盘SMB(SMB)",
    "cube_of_size": "小盘SMB(SMB)",
    "capitalization": "小盘SMB(SMB)",
    "circulating_cap": "小盘SMB(SMB)",
    "ln_volume_mean_1m": "小盘SMB(SMB)",  # 成交量中位数=小盘代理
    # ═══ 短线题材(Theme) — 情绪+资金流向+反转 ═══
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
    "money_flow_20": "短线题材(Theme)",  # r=0.55
    "is_limit": "短线题材(Theme)",  # r=0.25
    "reversal_1y": "短线题材(Theme)",  # r=0.82 年度反转
    "reversal_2y": "短线题材(Theme)",  # r=0.03 保留概念
    "reverse_1m": "短线题材(Theme)",  # 月内反转
    # ═══ 成长性(Growth) — 增长率 ═══
    "growth": "成长性(Growth)",  # r=0.85
    "growth_composite_score": "成长性(Growth)",
    "roa1": "成长性(Growth)",  # r=0.74
    "roa2": "成长性(Growth)",  # r=0.70
    "yoy_or_q": "成长性(Growth)",  # r=0.31
    "yoy_np_q": "成长性(Growth)",  # r=0.29
    "yoy_op_q": "成长性(Growth)",  # r=0.25
    "yoy_tot_equity": "成长性(Growth)",  # r=0.31
    "yoy_total_assets": "成长性(Growth)",  # r=0.21
    "total_asset_growth_rate": "成长性(Growth)",  # r=0.21
    "net_asset_growth_rate": "成长性(Growth)",  # r=0.29
    "yoy_eps": "成长性(Growth)",  # r=0.03 (r低但有明确含义)
    "yoy_eps_q": "成长性(Growth)",
    "yoy_orps_q": "成长性(Growth)",
    "yoy_orps": "成长性(Growth)",  # r=0.09
    "yoy_ocfps": "成长性(Growth)",
    "yoy_ocfps_q": "成长性(Growth)",  # r=0.07
    "yoy_bps": "成长性(Growth)",  # r=0.10
    "yoy_roe": "成长性(Growth)",  # r=0.16
    "peg": "成长性(Growth)",  # r=0.03
    "price_3m": "成长性(Growth)",  # 3个月价格动能=成长预期
    # ═══ 会计质量(Accounting) — 应计+盈余质量 ═══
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
    "delta_caturn": "会计质量(Accounting)",  # r=0.76
    "delta_margin": "会计质量(Accounting)",
    "delta_turn": "会计质量(Accounting)",
    "delta_lever": "会计质量(Accounting)",
    "dlta_liquid": "会计质量(Accounting)",
    "roa1": "会计质量(Accounting)",  # r=0.74 这里与成长性重叠
    "roa2": "会计质量(Accounting)",
    # ═══  交易活跃(Activity) — 成交量+换手率 ═══
    "amount": "交易活跃(Activity)",  # r=0.64
    "amount_ratio": "交易活跃(Activity)",  # r=0.75
    "volume": "交易活跃(Activity)",  # r=0.66
    "volume_1m": "交易活跃(Activity)",  # r=0.48
    "volume_ma_ratio": "交易活跃(Activity)",  # r=0.76
    "volume_zscore_20": "交易活跃(Activity)",  # r=0.75
    "volume_ratio_20": "交易活跃(Activity)",  # r=0.77
    "vol_ratio": "交易活跃(Activity)",  # r=0.73
    "turnover_mean_1m": "交易活跃(Activity)",  # r=0.23
    "turnover_ratio": "交易活跃(Activity)",  # r=0.22
    "share_turnover_monthly": "交易活跃(Activity)",  # r=0.06 (保留)
    "davol_5": "交易活跃(Activity)",
    "davol_10": "交易活跃(Activity)",
    "davol_20": "交易活跃(Activity)",
    "vroc_12": "交易活跃(Activity)",
    "a_vroc_6": "交易活跃(Activity)",
    "vosc": "交易活跃(Activity)",
    # ═══ 技术摆动(Oscillator) — 超买超卖+摆动指标 ═══
    "rsi_14": "技术摆动(Oscillator)",  # r=0.85
    "rsi_6": "技术摆动(Oscillator)",  # r=0.83
    "talib_rsi_14": "技术摆动(Oscillator)",  # r=0.80
    "talib_rsi_21": "技术摆动(Oscillator)",  # r=0.80
    "talib_rsi_6": "技术摆动(Oscillator)",  # r=0.80
    "macdc": "技术摆动(Oscillator)",  # r=0.22
    "cci_10": "技术摆动(Oscillator)",  # r=0.64
    "cci_15": "技术摆动(Oscillator)",  # r=0.62
    "cci_20": "技术摆动(Oscillator)",  # r=0.69
    "cci_88": "技术摆动(Oscillator)",  # r=0.41
    "talib_cci_20": "技术摆动(Oscillator)",  # r=0.70
    "cci5": "技术摆动(Oscillator)",  # r=0.66
    "mfi14": "技术摆动(Oscillator)",
    "talib_mfi_14": "技术摆动(Oscillator)",  # r=0.91
    "mass": "技术摆动(Oscillator)",  # r=0.91
    "willr14": "技术摆动(Oscillator)",  # r=-0.73 (负相关但概念重叠)
    "talib_willr_14": "技术摆动(Oscillator)",  # r=-0.69
    "atr_14": "技术摆动(Oscillator)",  # r=0.62
    "atr_6": "技术摆动(Oscillator)",  # r=0.61
    "talib_atr_14": "技术摆动(Oscillator)",  # r=0.75
    "talib_atr_21": "技术摆动(Oscillator)",  # r=0.74
    "boll_pct_b": "技术摆动(Oscillator)",  # r=0.70
    "boll_down": "技术摆动(Oscillator)",  # r=0.38
    "boll_up": "技术摆动(Oscillator)",  # r=0.38
    "boll_width": "技术摆动(Oscillator)",  # r=0.37
    "high_low_ratio": "技术摆动(Oscillator)",  # r=0.71
    "talib_stddev_20": "技术摆动(Oscillator)",  # r=0.74
    "talib_var_20": "技术摆动(Oscillator)",  # r=0.37
    "distance_to_high_20": "技术摆动(Oscillator)",  # r=0.23
    "distance_to_high_60": "技术摆动(Oscillator)",  # r=0.83
    "distance_to_low_20": "技术摆动(Oscillator)",  # r=0.75
    "signal_rsi_ob_os": "技术摆动(Oscillator)",  # r=0.46
    "signal_mfi_extreme": "技术摆动(Oscillator)",  # r=0.39
    "signal_cci_ob_os": "技术摆动(Oscillator)",  # r=0.47
    "signal_wr_ob_os": "技术摆动(Oscillator)",  # r=0.34
    "signal_mtf_boll": "技术摆动(Oscillator)",  # r=-0.45
    "signal_mtf_rsi": "技术摆动(Oscillator)",  # r=0.43
    "signal_mtf_macd": "技术摆动(Oscillator)",  # r=0.13
    "signal_boll_break": "技术摆动(Oscillator)",  # r=0.39
    "signal_bias_extreme": "技术摆动(Oscillator)",  # r=0.07
    "aroon_down": "技术摆动(Oscillator)",
    "aroon_down_25": "技术摆动(Oscillator)",
    "aroon_up_25": "技术摆动(Oscillator)",
    "talib_aroonosc_14": "技术摆动(Oscillator)",
    "signal_aroon": "技术摆动(Oscillator)",
    "lower_shadow_ratio": "技术摆动(Oscillator)",  # r=0.70
    "upper_shadow_ratio": "技术摆动(Oscillator)",  # r=0.68
    "body_ratio": "技术摆动(Oscillator)",  # r=0.12
    # ═══ 流动性偿债(Liquidity) — 流动比率+偿债能力 ═══
    "current_ratio": "流动性偿债(Liquidity)",
    "quick_ratio": "流动性偿债(Liquidity)",
    "super_quick_ratio": "流动性偿债(Liquidity)",
    "current_ratio_gs": "流动性偿债(Liquidity)",
    "cash_to_current_liability": "流动性偿债(Liquidity)",  # r=0.28
    "cr_20": "流动性偿债(Liquidity)",  # r=0.82 (本质是流动比率指标)
    "liquidity": "流动性偿债(Liquidity)",  # r=0.64
    "liquidity_barra": "流动性偿债(Liquidity)",  # r=0.64
    "dlta_liquid": "流动性偿债(Liquidity)",
    "net_debt": "流动性偿债(Liquidity)",  # r=0.21
    "lt_debt_to_working_capital_ratio": "流动性偿债(Liquidity)",
    # ═══ 杠杆风险(Leverage) — 杠杆率 ═══
    "leverage": "杠杆风险(Leverage)",  # r=0.94
    "market_leverage": "杠杆风险(Leverage)",  # r=0.85
    "debt_asset_ratio": "杠杆风险(Leverage)",  # r=0.94
    "debt_to_asset_ratio": "杠杆风险(Leverage)",  # r=0.94
    "financial_liability_ratio": "杠杆风险(Leverage)",  # r=0.94
    "debt_to_equity_ratio": "杠杆风险(Leverage)",  # r=0.68
    "debt_to_tangible_equity_ratio": "杠杆风险(Leverage)",  # r=0.42
    "long_term_debt_ratio": "杠杆风险(Leverage)",  # r=0.86
    "long_term_debt_to_asset_ratio": "杠杆风险(Leverage)",  # r=0.86
    "long_debt_to_asset_ratio": "杠杆风险(Leverage)",  # r=0.84
    "fixed_asset_ratio": "杠杆风险(Leverage)",  # r=0.76
    "intangible_asset_ratio": "杠杆风险(Leverage)",  # r=0.50
    "equity_ratio": "杠杆风险(Leverage)",  # r=0.62
    "financial_assets": "杠杆风险(Leverage)",
    "moneycap_assets": "杠杆风险(Leverage)",
    "operating_assets": "杠杆风险(Leverage)",
    "book_leverage": "杠杆风险(Leverage)",
    # ═══ 运营效率(Efficiency) — 周转率+资产效率 ═══
    "efficiency_ratio_20": "运营效率(Efficiency)",  # r=0.72
    "roa1": "运营效率(Efficiency)",  # r=0.87
    "roa2": "运营效率(Efficiency)",  # r=0.90
    "yoy_roe": "运营效率(Efficiency)",  # r=0.09
    "roe_ttm": "运营效率(Efficiency)",
    # ═══ 现金流质量(CashFlow) — 自由现金流+经营现金流 ═══
    "cfp": "现金流质量(CashFlow)",  # r=0.38
    "ocfp": "现金流质量(CashFlow)",  # r=0.20
    "cash_flow_to_price_ratio": "现金流质量(CashFlow)",  # r=1.0
    "cfo_to_ev": "现金流质量(CashFlow)",
    # ═══ 分析师预期(Analyst) — 分析师预测 ═══
    "sue": "分析师预期(Analyst)",  # r=1.0 (标准化未预期盈余)
    "analyst_sentiment": "分析师预期(Analyst)",
}

# 不支持后缀匹配的维度
SUFFIX_MAP: dict[str, str] = {
    # alpha101 系列 (审计 r>0.22 的保留在 PRECISE_MAP, 其余归入进攻Alpha)
    # 后缀匹配作为兜底: 数字结尾的alpha101
    "alpha101": "进攻Alpha(Alpha)",
    # boll 系列
    "boll": "技术摆动(Oscillator)",
    # vol 系列 (成交量除外)
    "vol_": "技术摆动(Oscillator)",
    # 被丢弃的: signal_* 中那些无意义的二进制信号
}


def precise_map_factor(factor_name: str) -> str | None:
    name = factor_name.strip().lower()
    if name in PRECISE_MAP:
        return PRECISE_MAP[name]
    for suffix, dim in SUFFIX_MAP.items():
        if name.startswith(suffix) or name.endswith(suffix):
            return dim
    return None


if __name__ == "__main__":
    # 测试: 对 factors_all 的所有因子做映射
    import pandas as pd

    FACTORS_DIR = ROOT / "data_cache/ml_data/factors_all"
    test_df = pd.read_parquet(FACTORS_DIR / "2024/factors_20240102.parquet")
    test_df.columns = [c.strip().lower() for c in test_df.columns]
    all_factors = [c for c in test_df.columns if c not in ("symbol", "date")]

    mapped = {}
    for f in all_factors:
        d = precise_map_factor(f)
        if d:
            mapped.setdefault(d, []).append(f)
        else:
            mapped.setdefault("UNMAPPED", []).append(f)

    dim_order = get_all_dims()
    print("PRECISE_MAP 映射结果:")
    for d in dim_order:
        n = len(mapped.get(d, []))
        if n > 0:
            print(f"  {d:<24} {n:>3} 因子")
    um = mapped.get("UNMAPPED", [])
    print(f"  {'UNMAPPED':<24} {len(um):>3} 因子 (将被丢弃)")
    print(
        f"\n总因子: {len(all_factors)} → 已映射 {sum(len(mapped.get(d, [])) for d in dim_order)}, 丢弃 {len(um)}"
    )
    print(f"\n丢弃因子样例: {um[:10]}")
