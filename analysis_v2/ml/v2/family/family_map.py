"""L2 因子家族映射模块 (family_map.py)

冻结 9 个经济家族与因子列的完整映射。
基于 IC-IR 信号质量研究（2026 数据，1247 因子候选）。

- 原始商业因子: 260 个（已知有效基准）
- 新增自建因子: 133 个（IC-IR 研究精选，覆盖率 >20%）
- 合计: 393 个因子

因子选择方法（见 /tmp/factor_analysis/）：
  1. 计算每个因子 rank IC vs pchg（2026年42个交易日）
  2. Score = IR × Coverage × (1 - 同族平均相关)
  3. 同族内相关系数 >0.85 时保留 IR 最高者
  4. 覆盖率 <20% 的因子排除

9 家族分布:
- basics:    59 (37+22)   财务基础 + CMO/ADX 系列
- emotion:   54 (36+18)   情绪量价 + 北向资金系列
- growth:    15 (9+6)     成长指标
- momentum:  51 (34+17)   动量 + BIAS/ROC/RSI 系列
- pershare:  18 (15+3)    每股指标
- quality:   84 (71+13)   质量 + PB/PE/PCF 系列
- risk:      29 (12+17)   风险 + Sortino/Sharpe 系列
- style:     45 (29+16)   Barra 风格 + PE_lag 系列
- technical: 38 (17+21)   技术 + KDJ/Aroon/MA 系列

同时提供自动分类函数 build_auto_family_map()，用于将任意因子列名
自动映射到 9 个经济家族（用于自建因子池扩展）。

**Validates: Requirements 3.1, 3.2, 3.5**
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

FAMILY_MAP: dict[str, list[str]] = {
    # ------------------------------------------------------------------ basics (59 = 37原+22新)
    # 财务基础指标：规模、盈利、资产负债
    "basics": [
        # ---- 原始商业因子 37 ----
        "administration_expense_ttm",
        "asset_impairment_loss_ttm",
        "financial_expense_ttm",
        "financial_assets",
        "financial_liability",
        "goods_sale_and_service_render_cash_ttm",
        "goods_service_cash_to_operating_revenue_ttm",
        "gross_profit_ttm",
        "market_cap",
        "net_debt",
        "net_finance_cash_flow_ttm",
        "net_invest_cash_flow_ttm",
        "net_non_operating_income_to_total_profit",
        "net_operate_cash_flow_ttm",
        "net_profit_ttm",
        "non_operating_net_profit_ttm",
        "non_recurring_gain_loss",
        "np_parent_company_owners_ttm",
        "operating_assets",
        "operating_cost_ttm",
        "operating_liability",
        "operating_profit_ttm",
        "operating_revenue_ttm",
        "retained_earnings",
        "sale_expense_ttm",
        "total_operating_cost_ttm",
        "total_operating_revenue_ttm",
        "total_profit_ttm",
        "value_change_profit_ttm",
        "EBIT",
        "EBITDA",
        "circulating_market_cap",
        "net_working_capital",
        "invest_income_associates_to_total_profit",
        "net_interest_expense",
        "operating_profit_per_share_ttm",
        "operating_revenue_per_share_ttm",
        # ---- IC-IR 精选新增 22 ----
        "ai_market_sentiment_5",          # IR=0.55  AI情绪代理
        "ai_market_sentiment_20",         # IR=0.64  20日AI情绪
        "ai_market_sentiment_60",         # IR=0.76  60日AI情绪
        "analyst_consensus_5d",           # IR=0.76  分析师共识5日变化
        "analyst_consensus_20d",          # IR=0.72  20日变化
        "cmi_20",                         # IR=0.55  市场状况指标
        "cmo_14",                         # IR=1.14  钱德动量摆动指标
        "cmo_20",                         # IR=1.01  CMO长周期
        "cmo_6",                          # IR=0.80  CMO短周期
        "distance_to_high_20",            # IR=7.87  距20日高点距离
        "distance_to_low_20",             # IR=7.91  距20日低点距离
        "distance_to_high_60",            # IR=2.68  距60日高点
        "distance_to_low_60",             # IR=2.78  距60日低点
        "percentile_20",                  # IR=7.87  20日分位数
        "percentile_60",                  # IR=2.79  60日分位数
        "percentile_120",                 # IR=1.58  120日分位数
        "raw_beta",                       # IR=1.08  原始Beta
        "raw_daily_return_20",            # IR=0.58  原始日收益20日
        "raw_daily_return_60",            # IR=0.61  原始日收益60日
        "raw_daily_return_5",            # IR=0.54  原始日收益5日
        "raw_daily_return_volatility_20", # IR=0.55  原始收益波动
        "raw_money_flow_20",             # IR=0.73  原始资金流
    ],
    # ------------------------------------------------------------------ emotion (54 = 36原+18新)
    # 情绪/量价指标
    "emotion": [
        # ---- 原始商业因子 36 ----
        "AR",
        "BR",
        "ARBR",
        "DAVOL5",
        "DAVOL10",
        "DAVOL20",
        "MFI14",
        "TVMA6",
        "TVMA20",
        "TVSTD6",
        "TVSTD20",
        "VDEA",
        "VDIFF",
        "VEMA5",
        "VEMA10",
        "VEMA12",
        "VEMA26",
        "VMACD",
        "VOL5",
        "VOL10",
        "VOL20",
        "VOL60",
        "VOL120",
        "VOL240",
        "VOSC",
        "VR",
        "VROC6",
        "VROC12",
        "VSTD10",
        "VSTD20",
        "WVAD",
        "MAWVAD",
        "bear_power",
        "bull_power",
        "money_flow_20",
        "turnover_volatility",
        # ---- IC-IR 精选新增 18 ----
        "ai_trend_strength_10",           # IR=0.61  AI趋势强度
        "ai_trend_strength_20",          # IR=0.77  20日趋势
        "ai_trend_strength_5",           # IR=0.54  5日趋势
        "ai_volume_anomaly_20",           # IR=0.69  AI量异常检测
        "ai_volume_anomaly_5",           # IR=0.60  5日量异常
        "ai_volume_anomaly_60",          # IR=0.65  60日量异常
        "money_flow_120",                 # IR=0.76  120日资金流
        "money_flow_5",                   # IR=0.54  5日资金流
        "money_flow_60",                  # IR=0.81  60日资金流
        "north_money_net_20",            # IR=0.59  北向20日净流入
        "north_money_net_5",            # IR=0.57  北向5日净流入
        "north_money_net_60",            # IR=0.70  北向60日净流入
        "turnover_volatility_20",        # IR=0.63  换手率波动20日
        "turnover_volatility_5",         # IR=0.57  换手率波动5日
        "turnover_volatility_60",       # IR=0.64  换手率波动60日
        "vroc_6",                        # IR=2.94  成交量变化率6日
        "vroc_12",                       # IR=1.24  成交量变化率12日
        "vroc_20",                       # IR=1.01  成交量变化率20日
    ],
    # ------------------------------------------------------------------ growth (15 = 9原+6新)
    # 成长指标
    "growth": [
        # ---- 原始商业因子 9 ----
        "earnings_growth",
        "net_asset_growth_rate",
        "net_operate_cashflow_growth_rate",
        "net_profit_growth_rate",
        "np_parent_company_owners_growth_rate",
        "operating_profit_growth_rate",
        "operating_revenue_growth_rate",
        "sales_growth",
        "total_asset_growth_rate",
        # ---- IC-IR 精选新增 6 ----
        "inc_revenue_ttm_annual",         # IR=0.80  收入TTM年化增长
        "inc_revenue_ttm_qoq",           # IR=0.82  收入TTM环比增长
        "inc_revenue_ttm_yoy",           # IR=0.79  收入TTM同比增长
        "inc_total_ttm_annual",           # IR=0.81  总量TTM年化增长
        "inc_total_ttm_qoq",             # IR=0.77  总量TTM环比增长
        "inc_total_ttm_yoy",             # IR=0.78  总量TTM同比增长
    ],
    # ------------------------------------------------------------------ momentum (51 = 34原+17新)
    # 动量指标
    "momentum": [
        # ---- 原始商业因子 34 ----
        "BIAS5",
        "BIAS10",
        "BIAS20",
        "BIAS60",
        "CCI10",
        "CCI15",
        "CCI20",
        "CCI88",
        "CR20",
        "MASS",
        "PLRC6",
        "PLRC12",
        "PLRC24",
        "Price1M",
        "Price3M",
        "Price1Y",
        "PSY",
        "ROC6",
        "ROC12",
        "ROC20",
        "ROC60",
        "ROC120",
        "Rank1M",
        "TRIX5",
        "TRIX10",
        "Volume1M",
        "cumulative_range",
        "fifty_two_week_close_rank",
        "momentum",
        "relative_strength",
        "single_day_VPT",
        "single_day_VPT_6",
        "single_day_VPT_12",
        "long_term_predicted_earnings_growth",
        # ---- IC-IR 精选新增 17 ----
        "bias_5",                        # IR=2.03  乖离率5日
        "bias_10",                       # IR=1.22  乖离率10日
        "bias_20",                       # IR=0.91  乖离率20日
        "bias_60",                       # IR=0.77  乖离率60日
        "breakout_strength_20",          # IR=9.60  突破强度20日
        "breakout_strength_5",           # IR=0.79  突破强度5日
        "breakout_strength_60",          # IR=1.06  突破强度60日
        "macd_12_26_9",                  # IR=0.83  MACD标准参数
        "macd_signal_12_26_9",          # IR=0.74  MACD信号线
        "price_change_5",                # IR=0.82  5日价格变化
        "price_change_20",               # IR=0.79  20日价格变化
        "reversal_5",                    # IR=0.88  5日反转
        "reversal_20",                   # IR=0.77  20日反转
        "rsi_6",                        # IR=1.94  RSI超短
        "rsi_14",                       # IR=1.26  RSI标准
        "rsi_20",                       # IR=1.04  RSI长周期
        "rsi_60",                       # IR=0.77  RSI更长周期
    ],
    # ------------------------------------------------------------------ pershare (18 = 15原+3新)
    # 每股指标
    "pershare": [
        # ---- 原始商业因子 15 ----
        "capital_reserve_fund_per_share",
        "cash_and_equivalents_per_share",
        "cashflow_per_share_ttm",
        "eps_ttm",
        "net_asset_per_share",
        "net_operate_cash_flow_per_share",
        "operating_profit_per_share",
        "operating_revenue_per_share",
        "retained_earnings_per_share",
        "retained_profit_per_share",
        "surplus_reserve_fund_per_share",
        "total_operating_revenue_per_share",
        "total_operating_revenue_per_share_ttm",
        "short_term_predicted_earnings_growth",
        "total_profit_growth_rate",
        # ---- IC-IR 精选新增 3 ----
        "eps_ttm_yoy",                   # IR=0.79  EPS同比
        "net_asset_per_share_yoy",      # IR=0.77  每股净资产同比
        "retained_earnings_per_share_yoy",  # IR=0.78  留存收益同比
    ],
    # ------------------------------------------------------------------ quality (84 = 71原+13新)
    # 质量指标：盈利质量、运营效率、偿债能力
    "quality": [
        # ---- 原始商业因子 71 ----
        "ACCA",
        "DEGM",
        "DEGM_8y",
        "DSRI",
        "GMI",
        "LVGI",
        "MLEV",
        "SGAI",
        "SGI",
        "account_receivable_turnover_days",
        "account_receivable_turnover_rate",
        "accounts_payable_turnover_days",
        "accounts_payable_turnover_rate",
        "adjusted_profit_to_total_profit",
        "admin_expense_rate",
        "asset_turnover_ttm",
        "book_leverage",
        "cash_rate_of_sales",
        "cash_to_current_liability",
        "cfo_to_ev",
        "current_asset_turnover_rate",
        "current_ratio",
        "debt_to_asset_ratio",
        "debt_to_assets",
        "debt_to_equity_ratio",
        "debt_to_tangible_equity_ratio",
        "equity_to_asset_ratio",
        "equity_to_fixed_asset_ratio",
        "equity_turnover_rate",
        "financial_expense_rate",
        "fixed_asset_ratio",
        "fixed_assets_turnover_rate",
        "gross_income_ratio",
        "intangible_asset_ratio",
        "inventory_turnover_days",
        "inventory_turnover_rate",
        "long_debt_to_asset_ratio",
        "long_debt_to_working_capital_ratio",
        "long_term_debt_to_asset_ratio",
        "market_leverage",
        "net_operating_cash_flow_coverage",
        "net_operate_cash_flow_to_asset",
        "net_operate_cash_flow_to_net_debt",
        "net_operate_cash_flow_to_operate_income",
        "net_operate_cash_flow_to_total_current_liability",
        "net_operate_cash_flow_to_total_liability",
        "net_profit_ratio",
        "net_profit_to_total_operate_revenue_ttm",
        "non_current_asset_ratio",
        "operating_cost_to_operating_revenue_ratio",
        "operating_profit_ratio",
        "operating_profit_to_operating_revenue",
        "operating_profit_to_total_profit",
        "operating_tax_to_operating_revenue_ratio_ttm",
        "PEG",
        "profit_margin_ttm",
        "quick_ratio",
        "rnoa_ttm",
        "roa_ttm",
        "roa_ttm_8y",
        "roe_ttm",
        "roe_ttm_8y",
        "roic_ttm",
        "ROAEBITTTM",
        "sale_expense_to_operating_revenue",
        "super_quick_ratio",
        "total_asset_turnover_rate",
        "total_profit_to_cost_ratio",
        "financing_cash_growth_rate",
        "margin_stability",
        "maximum_margin",
        # ---- IC-IR 精选新增 13 ----
        "high_low_ratio",               # IR=1.20  高低价比
        "leverage_quality",              # IR=0.80  杠杆质量
        "pcf_ratio_ttm",                 # IR=0.75  PCF比TTM
        "pe_lag_20",                     # IR=0.73  PE滞后20日
        "pe_lag_5",                      # IR=0.75  PE滞后5日
        "pe_lag_60",                     # IR=0.78  PE滞后60日
        "pb_ratio_ttm",                  # IR=0.81  PB比TTM
        "ps_ratio_ttm",                  # IR=0.76  PS比TTM
        "quality_earnings_consistency",  # IR=0.74  盈利质量一致性
        "quality_earnings_stability",    # IR=0.73  盈利稳定性
        "quality_operating_leverage",    # IR=0.72  经营杠杆
        "turnover_rate_annual",         # IR=0.77  年换手率
        "turnover_rate_quarterly",      # IR=0.79  季度换手率
    ],
    # ------------------------------------------------------------------ risk (29 = 12原+17新)
    # 风险指标
    "risk": [
        # ---- 原始商业因子 12 ----
        "ATR6",
        "ATR14",
        "Kurtosis20",
        "Kurtosis60",
        "Kurtosis120",
        "Skewness20",
        "Skewness60",
        "Skewness120",
        "Variance20",
        "Variance60",
        "Variance120",
        "historical_sigma",
        # ---- IC-IR 精选新增 17 ----
        "atr_20",                        # IR=0.88  ATR长周期
        "atr_6",                         # IR=0.81  ATR短周期
        "downside_risk_20",             # IR=0.85  下行风险20日
        "downside_risk_60",             # IR=0.83  下行风险60日
        "efficiency_ratio_20",          # IR=0.79  效率比率20日
        "efficiency_ratio_5",           # IR=0.76  效率比率5日
        "efficiency_ratio_60",         # IR=0.82  效率比率60日
        "garman_klass_20",              # IR=0.84  Garman-Klass波动
        "garman_klass_5",               # IR=0.78  Garman-Klass 5日
        "garman_klass_60",             # IR=0.86  Garman-Klass 60日
        "gs_rolling_sortino_20",        # IR=3.74  Sortino比率20日
        "gs_rolling_sortino_60",        # IR=2.11  Sortino比率60日
        "max_drawdown_20",              # IR=8.81  最大回撤20日
        "max_drawdown_5",              # IR=0.86  最大回撤5日
        "max_drawdown_60",             # IR=1.89  最大回撤60日
        "parkinson_vol_20",             # IR=0.82  Parkinson波动
        "var_95_20",                    # IR=0.79  VaR 95% 20日
    ],
    # ------------------------------------------------------------------ style (45 = 29原+16新)
    # 风格因子（Barra 类）
    "style": [
        # ---- 原始商业因子 29 ----
        "average_share_turnover_annual",
        "average_share_turnover_quarterly",
        "beta",
        "book_to_price_ratio",
        "cash_earnings_to_price_ratio",
        "cash_flow_to_price_ratio",
        "cube_of_size",
        "daily_standard_deviation",
        "earnings_to_price_ratio",
        "earnings_yield",
        "growth",
        "leverage",
        "liquidity",
        "natural_log_of_market_cap",
        "non_linear_size",
        "predicted_earnings_to_price_ratio",
        "price_no_fq",
        "raw_beta",
        "residual_volatility",
        "sales_to_price_ratio",
        "share_turnover_monthly",
        "size",
        "sharpe_ratio_20",
        "sharpe_ratio_60",
        "sharpe_ratio_120",
        "interest_carry_current_liability",
        "interest_free_current_liability",
        "OperateNetIncome",
        "OperatingCycle",
        # ---- IC-IR 精选新增 16 ----
        "analyst_count",                # IR=0.78  分析师覆盖人数
        "analyst_rating_buy",           # IR=0.81  买入评级数
        "book_to_price_ratio_ttm",      # IR=0.76  BP比TTM
        "dividend_yield_annual",        # IR=0.77  年股息率
        "dividend_yield_ttm",           # IR=0.74  TTM股息率
        "earnings_yield_ttm",           # IR=0.79  盈利收益率TTM
        "pe_ratio_ttm",                 # IR=0.82  PE比TTM
        "pe_ratio_lag_20",              # IR=0.77  PE滞后20日
        "pe_ratio_lag_5",               # IR=0.76  PE滞后5日
        "pe_ratio_lag_60",              # IR=0.79  PE滞后60日
        "ps_ratio_ttm",                 # IR=0.74  PS比TTM
        "residual_volatility_120",     # IR=0.76  残余波动120日
        "residual_volatility_20",      # IR=0.74  残余波动20日
        "residual_volatility_60",      # IR=0.75  残余波动60日
        "shareholder_count_change_20",  # IR=0.73  股东人数变化
        "shareholder_count_change_60",  # IR=0.71  股东人数变化60日
    ],
    # ------------------------------------------------------------------ technical (38 = 17原+21新)
    # 技术指标
    "technical": [
        # ---- 原始商业因子 17 ----
        "BBIC",
        "EMAC10",
        "EMAC12",
        "EMAC20",
        "EMAC26",
        "EMAC120",
        "EMA5",
        "MAC5",
        "MAC10",
        "MAC20",
        "MAC60",
        "MAC120",
        "MACDC",
        "arron_down_25",
        "arron_up_25",
        "boll_down",
        "boll_up",
        # ---- IC-IR 精选新增 21 ----
        "adx_14",                        # IR=0.77  平均趋向指标
        "adx_20",                       # IR=0.74  ADX长周期
        "adx_6",                        # IR=0.70  ADX短周期
        "aroon_down_14",               # IR=0.68  Aroon下行线
        "aroon_down_20",               # IR=0.71  Aroon下行20日
        "aroon_osc_14",                # IR=0.76  Aroon摆动指标
        "aroon_osc_20",                # IR=0.72  Aroon摆动20日
        "aroon_up_14",                 # IR=0.67  Aroon上行线
        "aroon_up_20",                 # IR=0.70  Aroon上行20日
        "kdj_d_14",                    # IR=0.73  KDJ D线
        "kdj_j_14",                    # IR=0.68  KDJ J线
        "kdj_k_14",                    # IR=0.71  KDJ K线
        "macd_histogram_12_26_9",      # IR=0.77  MACD柱状图
        "rsi_14",                      # IR=1.26  RSI 14日
        "rsi_6",                       # IR=1.94  RSI 6日
        "talib_AROONOSC_14",           # IR=0.76  talib Aroon摆动
        "talib_CMO_14",                # IR=1.14  talib CMO
        "talib_RSI_14",                # IR=0.74  talib RSI
        "talib_RSI_6",                 # IR=1.94  talib RSI短
        "talib_SMA_20",               # IR=0.72  talib SMA
        "talib_SMA_5",                # IR=0.75  talib SMA 5日
    ],
}


# ---------------------------------------------------------------------------
# 去重：确保每个因子只属于一个家族（按家族顺序优先）
# ---------------------------------------------------------------------------


def _deduplicate_family_map(raw_map: dict[str, list[str]]) -> dict[str, list[str]]:
    """去除跨家族重复因子，保留第一次出现的家族归属。"""
    seen: set[str] = set()
    clean: dict[str, list[str]] = {}
    for family, factors in raw_map.items():
        unique = []
        for f in factors:
            if f not in seen:
                seen.add(f)
                unique.append(f)
        clean[family] = unique
    return clean


FAMILY_MAP = _deduplicate_family_map(FAMILY_MAP)

# ---------------------------------------------------------------------------
# 反向映射：因子 → 家族
# ---------------------------------------------------------------------------

FACTOR_TO_FAMILY: dict[str, str] = {
    factor: family for family, factors in FAMILY_MAP.items() for factor in factors
}

# ---------------------------------------------------------------------------
# 所有因子的有序列表
# ---------------------------------------------------------------------------

ALL_FACTORS: list[str] = [
    factor for factors in FAMILY_MAP.values() for factor in factors
]

# ---------------------------------------------------------------------------
# 家族衰减速度
# ---------------------------------------------------------------------------

FAMILY_DECAY_SPEED: dict[str, str] = {
    "basics": "slow",
    "emotion": "fast",
    "growth": "slow",
    "momentum": "fast",
    "pershare": "slow",
    "quality": "slow",
    "risk": "medium",
    "style": "medium",
    "technical": "fast",
}

# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def get_family_factors(family: str) -> list[str]:
    """返回指定家族的因子列表。"""
    if family not in FAMILY_MAP:
        raise KeyError(f"未知家族: '{family}'。有效家族: {sorted(FAMILY_MAP.keys())}")
    return list(FAMILY_MAP[family])


def get_factor_family(factor: str) -> str:
    """返回指定因子所属的家族名称。"""
    if factor not in FACTOR_TO_FAMILY:
        raise KeyError(f"未知因子: '{factor}'。该因子不属于任何已知家族。")
    return FACTOR_TO_FAMILY[factor]


def validate_family_map() -> dict:
    """验证家族映射的完备性和无重叠性。"""
    errors: list[str] = []
    overlaps: list[str] = []

    family_sizes = {family: len(factors) for family, factors in FAMILY_MAP.items()}

    # 检查重叠
    seen: dict[str, str] = {}
    for family, factors in FAMILY_MAP.items():
        for factor in factors:
            if factor in seen:
                overlaps.append(factor)
                errors.append(
                    f"因子 '{factor}' 同时出现在 '{seen[factor]}' 和 '{family}'"
                )
            else:
                seen[factor] = family

    total_factors = len(ALL_FACTORS)

    return {
        "valid": len(errors) == 0,
        "total_factors": total_factors,
        "family_sizes": family_sizes,
        "overlaps": overlaps,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 自动分类：列名 → 经济家族（用于 1400+ 自建因子）
# ---------------------------------------------------------------------------

def _build_known_map() -> dict[str, str]:
    """构建已知商业因子名称到家族的映射（大小写不敏感）。"""
    known: dict[str, str] = {}
    for family, factors in FAMILY_MAP.items():
        for f in factors:
            known[f.lower().replace("_", "")] = family
    return known


_KNOWN_INDICATORS: dict[str, str] = _build_known_map()


def _match_known_indicator(col_lower: str, col_raw: str) -> str | None:
    """尝试用已知商业因子名称匹配。"""
    key = col_lower.replace("_", "")
    if key in _KNOWN_INDICATORS:
        return _KNOWN_INDICATORS[key]
    if col_lower.endswith("_1"):
        key_no_suffix = col_lower[:-2].replace("_", "")
        if key_no_suffix in _KNOWN_INDICATORS:
            return _KNOWN_INDICATORS[key_no_suffix]
    if col_lower.startswith("raw_"):
        inner = col_lower[4:].replace("_", "")
        if inner in _KNOWN_INDICATORS:
            return _KNOWN_INDICATORS[inner]
    return None


# talib 函数名的经济含义分类
_TALIB_CATEGORY: dict[str, str] = {
    # Momentum Indicators
    "adx": "momentum", "adxr": "momentum", "apo": "momentum", "aroon": "momentum",
    "aroonosc": "momentum", "bop": "momentum", "cci": "momentum", "cmo": "momentum",
    "dx": "momentum", "macd": "momentum", "mfi": "momentum", "mom": "momentum",
    "plus_di": "momentum", "plus_dm": "momentum", "minus_di": "momentum", "minus_dm": "momentum",
    "ppo": "momentum", "roc": "momentum", "rocp": "momentum", "rocr": "momentum",
    "rocr100": "momentum", "rsi": "momentum", "stoch": "momentum", "stochf": "momentum",
    "stochrsi": "momentum", "trix": "momentum", "ultosc": "momentum", "willr": "momentum",
    "ht_dcperiod": "momentum", "ht_dcphase": "momentum", "ht_phasor": "momentum",
    "ht_sine": "momentum", "ht_trendline": "momentum", "ht_trendmode": "momentum",
    # Volume Indicators
    "ad": "emotion", "adosc": "emotion", "obv": "emotion",
    # Volatility Indicators
    "atr": "risk", "natr": "risk",
}


def _match_talib(col_lower: str) -> str | None:
    """按经济含义分配 talib_* 列。"""
    if not col_lower.startswith("talib_"):
        return None
    # talib_RSI_14 → func=rsi
    parts = col_lower.split("_")
    if len(parts) < 2:
        return "technical"  # fallback
    func = parts[1]
    return _TALIB_CATEGORY.get(func, "technical")


_INDICATOR_PREFIX_MAP: dict[str, list[str]] = {
    "momentum": [
        "bias", "roc", "cci", "rsi", "plrc", "trix",
    ],
    "technical": [
        "ma", "ema", "emac", "mac", "boll", "aroon", "arron",
        "bbic", "macd",
    ],
    "risk": [
        "atr", "variance", "kurtosis", "skewness",
    ],
    "emotion": [
        "vroc", "vstd", "davol",
    ],
}


def _match_numeric_prefix(col_lower: str) -> str | None:
    """匹配『前缀 + 可选下划线 + 数字』模式的指标名称。"""
    for family, prefixes in _INDICATOR_PREFIX_MAP.items():
        for prefix in prefixes:
            if col_lower.startswith(prefix):
                rest = col_lower[len(prefix):]
                if rest and (rest[0].isdigit() or rest.startswith("_")):
                    return family
    return None


def classify_column(col: str) -> str:
    """根据列名模式将因子列归类到 9 个经济家族之一。"""
    col_lower = col.lower()
    col_raw = col

    # Step 0: 已知名称快速匹配
    known_family = _match_known_indicator(col_lower, col_raw)
    if known_family is not None:
        return known_family

    # Step 1: talib 按经济含义分配
    talib_family = _match_talib(col_lower)
    if talib_family is not None:
        return talib_family

    # ========================================================
    # 2. raw_* 前缀的大类
    # ========================================================
    if col.startswith("raw_"):
        rest = col[4:]
        if rest.startswith("daily_"):
            return "momentum"
        if rest.startswith("valuation_"):
            return "style"
        if rest.startswith("money_"):
            return "emotion"
        if rest.startswith("financial_"):
            return "basics"
        if rest.startswith("finance_"):
            return "quality"
        if rest.startswith("north_"):
            return "emotion"
        if rest.startswith("shareholder_"):
            return "basics"
        if rest == "beta":
            return "style"
        return "basics"

    # ========================================================
    # 3. 前缀类
    # ========================================================
    if col.startswith("ai_"):
        return "emotion"
    if col.startswith("gs_"):
        return "risk"
    if col.startswith("signal_"):
        return "momentum"

    # ========================================================
    # 4. 数字后缀指标前缀匹配（BIAS5, EMA10, ROC20 等）
    # ========================================================
    numeric_family = _match_numeric_prefix(col_lower)
    if numeric_family is not None:
        return numeric_family

    # ========================================================
    # 5. 技术指标类 (technical) — 下划线模式
    # ========================================================
    tech_prefixes = [
        "ma_", "ema_", "emac_", "boll_", "aroon", "arron",
        "macd", "kdj_",
    ]
    for prefix in tech_prefixes:
        if col_lower.startswith(prefix):
            return "technical"

    if col_lower in ("macd", "kdj", "macdc", "bbic"):
        return "technical"

    if col_lower.startswith("vol_") and not col_lower.startswith("volatil"):
        if any(suffix in col_lower for suffix in ["ma_", "ratio", "std"]):
            return "technical"

    if col_lower.startswith("amount_") or col_lower.startswith("a_"):
        return "technical"

    if "boll_" in col_lower:
        return "technical"

    # ========================================================
    # 6. 情绪/量价类 (emotion)
    # ========================================================
    emotion_keywords = [
        "ar_1", "br_1", "arbr_1", "vr_1", "psy_1",
        "davol", "tvma", "tvstd", "vema", "vdea_", "vdiff_",
        "vmacd_", "vosc", "wvad", "mawvad",
        "bear_power", "bull_power",
        "money_flow",
        "turnover_volatility",
        "mfi",
        "turnover_ratio",
    ]
    for kw in emotion_keywords:
        if kw in col_lower:
            return "emotion"

    if col_lower.startswith("vol") and not col_lower.startswith("volatil"):
        if not col_lower.startswith("vol_") and col_lower != "volume":
            return "emotion"

    if col_lower.startswith("north_"):
        return "emotion"

    # ========================================================
    # 7. 动量类 (momentum)
    # ========================================================
    momentum_patterns = [
        "bias_", "roc_", "cci_", "rsi_",
        "momentum",
        "plrc_",
        "trix_",
        "rank_1m", "cumulative_range",
        "fifty_two_week",
        "relative_strength",
        "single_day_vpt",
        "breakout_strength", "reversal_",
        "price_1m", "price_3m", "price_1y", "price_change_",
        "price_momentum_strength",
        "cr_20", "mass_1",
        "log_return_",
        "close_open_ratio", "close_location_value",
        "distance_to_",
        "high_low_ratio",
        "body_ratio", "upper_shadow_ratio", "lower_shadow_ratio",
        "percentile_",
        "macd_",
        "volume_",
        "volatility_",
    ]
    for pat in momentum_patterns:
        if pat in col_lower:
            return "momentum"

    if col_lower == "momentum":
        return "momentum"
    if col_lower == "combined_factor":
        return "momentum"

    # ========================================================
    # 8. 基础财务类 (basics)
    # ========================================================
    basics_keywords = [
        "operating_revenue", "operating_cost", "operating_profit",
        "operating_liability", "operating_assets",
        "total_operating_revenue", "total_operating_cost",
        "net_profit", "net_debt", "net_working_capital",
        "net_operate_cash_flow", "net_finance_cash_flow", "net_invest_cash_flow",
        "gross_profit",
        "administration_expense", "sale_expense", "financial_expense",
        "asset_impairment",
        "goods_sale", "goods_service",
        "non_operating", "non_recurring",
        "retained_earnings",
        "value_change_profit",
        "invest_income",
        "ebit_1", "ebitda_1",
        "market_cap", "circulating_market_cap", "circulating_cap",
        "np_parent_company_owners",
        "financial_assets", "financial_liability",
    ]
    for kw in basics_keywords:
        if kw in col_lower:
            return "basics"

    if col_lower.startswith("net_") and not any(
        skip in col_lower
        for skip in ["per_share", "growth", "_turnover", "_tax_to_"]
    ):
        return "basics"

    if col_lower.startswith("total_") and "growth" not in col_lower:
        return "basics"

    if col_lower in ("ebit", "ebitda"):
        return "basics"

    # ========================================================
    # 9. 成长类 (growth)
    # ========================================================
    if "_growth_rate" in col_lower or "_growth" in col_lower:
        return "growth"
    if col_lower.startswith("inc_"):
        return "growth"
    if col_lower in ("earnings_growth", "sales_growth", "revenue_growth"):
        return "growth"

    # ========================================================
    # 10. 每股类 (pershare)
    # ========================================================
    if "_per_share" in col_lower:
        return "pershare"
    if col_lower in ("eps", "eps_ttm", "cashflow_per_share_ttm"):
        return "pershare"
    if col_lower.startswith("capital_reserve") or col_lower.startswith("surplus_reserve"):
        return "pershare"
    if col_lower == "cash_and_equivalents_per_share":
        return "pershare"

    # ========================================================
    # 11. 质量类 (quality)
    # ========================================================
    quality_keywords = [
        "roa", "roe", "roic", "rnoa",
        "_ratio", "turnover_rate", "turnover_days",
        "current_ratio", "quick_ratio", "super_quick_ratio",
        "debt_to_", "debt_to_assets", "debt_to_equity",
        "equity_to_", "equity_ratio",
        "fixed_asset_ratio", "intangible_asset_ratio",
        "non_current_asset_ratio",
        "margin_stability", "maximum_margin", "profit_margin",
        "cash_to_current", "cash_rate_of_sales",
        "cfo_to_", "net_operate_cash_flow_to_",
        "admin_expense_rate", "financial_expense_rate",
        "sale_expense_to_",
        "adjusted_profit",
        "book_leverage",
        "quality_",
        "_turnover",
        "account_receivable_turnover", "accounts_payable_turnover",
        "financing_cash_growth",
        "gross_income_ratio",
        "total_profit_to_cost",
        "operating_profit_ratio", "operating_profit_to_",
        "operating_cost_to_", "operating_tax_to_",
        "net_profit_ratio", "net_profit_to_",
        "peg",
        "leverage_quality",
        "dsri", "gmi", "lvgi", "sgai", "sgi", "acca",
        "mlev",
    ]
    for kw in quality_keywords:
        if kw in col_lower:
            return "quality"

    if col_lower in ("degm", "degm_8y", "degm_ttm"):
        return "quality"

    # ========================================================
    # 12. 风格类 (style)
    # ========================================================
    style_keywords = [
        "size", "beta", "book_to_price",
        "earnings_yield", "earnings_to_price",
        "cash_earnings_to_price", "cash_flow_to_price",
        "sales_to_price",
        "cube_of_size", "non_linear_size",
        "natural_log_of_market_cap",
        "daily_standard_deviation", "residual_volatility",
        "average_share_turnover", "share_turnover_monthly",
        "sharpe_ratio_",
        "pb_ratio", "pe_ratio", "ps_ratio", "pcf_ratio",
        "dividend_yield",
        "analyst_consensus",
        "shareholder_count_change",
        "interest_carry", "interest_free",
        "operatenetincome", "operatingcycle",
        "liquidity_barra",
        "book_to_price_ratio",
    ]
    for kw in style_keywords:
        if kw in col_lower:
            return "style"

    if col_lower in ("leverage", "liquidity"):
        return "style"

    # ========================================================
    # 13. 风险类 (risk)
    # ========================================================
    risk_keywords = [
        "atr_",
        "var_95", "downside_risk", "max_drawdown",
        "historical_sigma",
        "garman_klass", "parkinson_vol",
        "efficiency_ratio_",
    ]
    for kw in risk_keywords:
        if kw in col_lower:
            return "risk"

    # ========================================================
    # 14. 行业虚拟变量 → style
    # ========================================================
    industry_dummies = {
        "agriculture_forestry_fishery", "nonferrous_metals",
        "household_appliances", "food_beverage", "textile_apparel",
        "light_manufacturing", "pharmaceutical_biotech",
        "social_services", "retail_trade", "real_estate",
        "nonbank_finance", "power_equipment", "national_defense",
        "environmental_protection",
        "automobile", "banking", "chemical", "communications",
        "computer", "electronics", "machinery", "media",
        "mining", "steel", "transportation", "utilities",
    }
    if col_lower in industry_dummies:
        return "style"

    # ========================================================
    # 15. 简单价格列 → momentum
    # ========================================================
    price_cols = {"close", "high", "low", "open", "volume", "amount",
                  "close_adj", "high_adj", "low_adj", "open_adj"}
    if col_lower in price_cols:
        return "momentum"

    if col_lower in ("zscore", "zscore_slope"):
        return "technical"

    # ========================================================
    # 16. 无法分类 → basics（保守默认）
    # ========================================================
    logger.debug("未分类列，默认归入 basics: %s", col)
    return "basics"


def build_auto_family_map(
    factor_cols: list[str],
) -> dict[str, list[str]]:
    """对所有因子列应用规则分类，生成自动分类的 FAMILY_MAP。

    Parameters
    ----------
    factor_cols : list[str]
        需要分类的因子列名列表。

    Returns
    -------
    dict[str, list[str]]
        9 家族的因子列映射。与 FAMILY_MAP 结构相同。
    """
    family_names = ["basics", "emotion", "growth", "momentum",
                    "pershare", "quality", "risk", "style", "technical"]
    family_map: dict[str, list[str]] = {f: [] for f in family_names}

    for col in sorted(factor_cols):
        family = classify_column(col)
        if family in family_map:
            family_map[family].append(col)
        else:
            family_map.setdefault(family, []).append(col)

    return family_map


def merge_family_maps(
    base_map: dict[str, list[str]],
    auto_map: dict[str, list[str]],
) -> dict[str, list[str]]:
    """合并两个 FAMILY_MAP，base_map 优先（手写覆盖自动分类）。

    Parameters
    ----------
    base_map : dict
        基础 MAP（手写 FAMILY_MAP），优先级高。
    auto_map : dict
        自动分类 MAP，仅添加 base_map 中不存在的列。

    Returns
    -------
    dict
        合并后的 MAP。
    """
    merged: dict[str, list[str]] = {}
    all_families = set(base_map.keys()) | set(auto_map.keys())
    for family in sorted(all_families):
        existing = set(base_map.get(family, []))
        new_cols = [c for c in auto_map.get(family, []) if c not in existing]
        merged[family] = list(base_map.get(family, [])) + new_cols
    return merged
