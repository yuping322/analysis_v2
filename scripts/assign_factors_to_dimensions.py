"""因子→维度映射逻辑 — 将因子分类到13个维度的启发式映射系统。

映射策略：
  1. alpha101 精确语义映射
  2. alpha191 前缀匹配
  3. qlib alpha158 后缀匹配（最长匹配优先）
  4. Category 默认映射
  5. 关键词启发式匹配
  6. Fallback → 进攻Alpha(Alpha)
"""

from __future__ import annotations

from typing import Any

# ── 13 个维度的定义 ──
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
    """返回全部 13 个维度列表。"""
    return list(_DIMENSIONS)


# ──────────────────────────────────────────────
# 1. alpha101 语义映射（枚举所有 101 个因子）
# ──────────────────────────────────────────────
_ALPHA101_MAP: dict[str, list[str]] = {}
_alpha_dims = [
    ["短线题材(Theme)", "进攻Alpha(Alpha)"],  # 001
    ["防御底仓(Defense)"],                     # 002
    ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],  # 003
    ["短线题材(Theme)"],                       # 004
    ["短线题材(Theme)", "交易活跃(Activity)"],  # 005
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],  # 006
    ["交易活跃(Activity)"],                    # 007
    ["短线题材(Theme)"],                       # 008
    ["防御底仓(Defense)"],                     # 009
    ["进攻Alpha(Alpha)"],                      # 010
    ["进攻Alpha(Alpha)"],                      # 011
    ["短线题材(Theme)"],                       # 012
    ["交易活跃(Activity)", "短线题材(Theme)"],  # 013
    ["交易活跃(Activity)"],                    # 014
    ["进攻Alpha(Alpha)"],                      # 015
    ["短线题材(Theme)"],                       # 016
    ["短线题材(Theme)", "进攻Alpha(Alpha)"],    # 017
    ["防御底仓(Defense)"],                     # 018
    ["进攻Alpha(Alpha)"],                      # 019
    ["交易活跃(Activity)"],                    # 020
    ["进攻Alpha(Alpha)", "短线题材(Theme)"],    # 021
    ["短线题材(Theme)"],                       # 022
    ["交易活跃(Activity)"],                    # 023
    ["交易活跃(Activity)", "技术摆动(Oscillator)"],  # 024
    ["短线题材(Theme)"],                       # 025
    ["进攻Alpha(Alpha)"],                      # 026
    ["防御底仓(Defense)", "技术摆动(Oscillator)"],  # 027
    ["防御底仓(Defense)"],                     # 028
    ["防御底仓(Defense)"],                     # 029
    ["防御底仓(Defense)"],                     # 030
    ["防御底仓(Defense)"],                     # 031
    ["进攻Alpha(Alpha)"],                      # 032
    ["进攻Alpha(Alpha)"],                      # 033
    ["技术摆动(Oscillator)", "进攻Alpha(Alpha)"],  # 034
    ["技术摆动(Oscillator)"],                   # 035
    ["技术摆动(Oscillator)"],                   # 036
    ["技术摆动(Oscillator)"],                   # 037
    ["技术摆动(Oscillator)", "短线题材(Theme)"],  # 038
    ["技术摆动(Oscillator)"],                   # 039
    ["交易活跃(Activity)"],                    # 040
    ["交易活跃(Activity)"],                    # 041
    ["进攻Alpha(Alpha)"],                      # 042
    ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],  # 043
    ["防御底仓(Defense)"],                     # 044
    ["防御底仓(Defense)"],                     # 045
    ["防御底仓(Defense)"],                     # 046
    ["防御底仓(Defense)"],                     # 047
    ["防御底仓(Defense)"],                     # 048
    ["技术摆动(Oscillator)"],                   # 049
    ["技术摆动(Oscillator)", "进攻Alpha(Alpha)"],  # 050
    ["交易活跃(Activity)"],                    # 051
    ["进攻Alpha(Alpha)"],                      # 052
    ["短线题材(Theme)"],                       # 053
    ["短线题材(Theme)"],                       # 054
    ["进攻Alpha(Alpha)"],                      # 055
    ["防御底仓(Defense)"],                     # 056
    ["防御底仓(Defense)", "进攻Alpha(Alpha)"],  # 057
    ["防御底仓(Defense)"],                     # 058
    ["防御底仓(Defense)"],                     # 059
    ["防御底仓(Defense)"],                     # 060
    ["短线题材(Theme)", "技术摆动(Oscillator)"],  # 061
    ["短线题材(Theme)"],                       # 062
    ["防御底仓(Defense)"],                     # 063
    ["短线题材(Theme)"],                       # 064
    ["交易活跃(Activity)"],                    # 065
    ["进攻Alpha(Alpha)"],                      # 066
    ["防御底仓(Defense)"],                     # 067
    ["短线题材(Theme)"],                       # 068
    ["短线题材(Theme)"],                       # 069
    ["进攻Alpha(Alpha)"],                      # 070
    ["短线题材(Theme)"],                       # 071
    ["进攻Alpha(Alpha)", "短线题材(Theme)"],    # 072
    ["防御底仓(Defense)"],                     # 073
    ["防御底仓(Defense)"],                     # 074
    ["交易活跃(Activity)"],                    # 075
    ["交易活跃(Activity)"],                    # 076
    ["交易活跃(Activity)"],                    # 077
    ["交易活跃(Activity)"],                    # 078
    ["交易活跃(Activity)"],                    # 079
    ["交易活跃(Activity)"],                    # 080
    ["交易活跃(Activity)"],                    # 081
    ["交易活跃(Activity)"],                    # 082
    ["短线题材(Theme)"],                       # 083
    ["短线题材(Theme)"],                       # 084
    ["短线题材(Theme)"],                       # 085
    ["短线题材(Theme)"],                       # 086
    ["短线题材(Theme)"],                       # 087
    ["短线题材(Theme)", "交易活跃(Activity)"],  # 088
    ["短线题材(Theme)"],                       # 089
    ["短线题材(Theme)"],                       # 090
    ["短线题材(Theme)"],                       # 091
    ["进攻Alpha(Alpha)"],                      # 092
    ["进攻Alpha(Alpha)", "防御底仓(Defense)"],  # 093
    ["进攻Alpha(Alpha)"],                      # 094
    ["进攻Alpha(Alpha)"],                      # 095
    ["进攻Alpha(Alpha)"],                      # 096
    ["进攻Alpha(Alpha)"],                      # 097
    ["进攻Alpha(Alpha)"],                      # 098
    ["进攻Alpha(Alpha)"],                      # 099
    ["进攻Alpha(Alpha)"],                      # 100
    ["进攻Alpha(Alpha)"],                      # 101
]
for i, dims in enumerate(_alpha_dims, start=1):
    _ALPHA101_MAP[f"alpha101_{i:03d}"] = dims


# ──────────────────────────────────────────────
# 2. alpha191 前缀匹配映射
# ──────────────────────────────────────────────
_ALPHA191_PREFIX_MAP: dict[str, list[str]] = {
    "alpha": ["进攻Alpha(Alpha)"],
    "beta": ["防御底仓(Defense)"],
    "size": ["小盘SMB(SMB)"],
    "momentum": ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"],
    "volatility": ["防御底仓(Defense)"],
    "liquidity": ["交易活跃(Activity)"],
    "value": ["防御底仓(Defense)"],
}

# ──────────────────────────────────────────────
# 3. QLIB alpha158 后缀匹配映射（最长匹配优先）
# ──────────────────────────────────────────────
QLIB_SUFFIX_MAP: dict[str, list[str]] = {
    "WVMA": ["交易活跃(Activity)"],
    "VSTD": ["交易活跃(Activity)"],
    "VMA": ["交易活跃(Activity)"],
    "STD": ["防御底仓(Defense)"],
    "MA": ["技术摆动(Oscillator)"],
    "KLEN": ["技术摆动(Oscillator)"],
    "KVOL": ["交易活跃(Activity)"],
    "SLOPE": ["进攻Alpha(Alpha)"],
}
"""QLIB alpha158 后缀→维度映射。

注意: 最长的 suffix 优先匹配（如 VSTD 在 STD 之前检查）。
"""


# ──────────────────────────────────────────────
# 4. Category 默认映射
# ──────────────────────────────────────────────
_CATEGORY_MAP: dict[str, list[str]] = {
    "valuation": ["防御底仓(Defense)"],
    "growth": ["成长性(Growth)"],
    "volume": ["交易活跃(Activity)"],
    "financial": ["会计质量(Accounting)"],
    "quality": ["会计质量(Accounting)"],
    "risk": ["防御底仓(Defense)"],
    "macro": ["防御底仓(Defense)"],
    "sentiment": ["短线题材(Theme)"],
}

# ──────────────────────────────────────────────
# 5. 关键词启发式匹配（按优先级排序）
# ──────────────────────────────────────────────
_KEYWORD_RULES: list[tuple[str, str]] = [
    # ── 会计质量(Accounting) ──
    ("aqi", "会计质量(Accounting)"),
    ("depi", "会计质量(Accounting)"),
    ("eq_offser", "会计质量(Accounting)"),
    ("tata", "会计质量(Accounting)"),
    ("f_score", "会计质量(Accounting)"),
    ("m_score", "会计质量(Accounting)"),
    ("adm_exp", "会计质量(Accounting)"),
    ("safexp", "会计质量(Accounting)"),
    ("grossprofit", "会计质量(Accounting)"),
    ("gross_profit", "会计质量(Accounting)"),
    ("gross_margin", "会计质量(Accounting)"),
    ("accrual", "会计质量(Accounting)"),
    ("dim_quality", "会计质量(Accounting)"),
    ("raw_financial_balance", "会计质量(Accounting)"),
    ("raw_financial_income", "会计质量(Accounting)"),
    ("profit_margin", "会计质量(Accounting)"),
    ("net_profit", "会计质量(Accounting)"),
    ("operating_profit", "会计质量(Accounting)"),
    ("retained_earnings", "会计质量(Accounting)"),
    ("financial_assets", "会计质量(Accounting)"),
    ("roe", "会计质量(Accounting)"),
    ("roa", "会计质量(Accounting)"),
    ("eps", "会计质量(Accounting)"),
    # ── 成长性(Growth) ──
    ("revenue_growth", "成长性(Growth)"),
    ("profit_growth", "成长性(Growth)"),
    ("net_profit_growth", "成长性(Growth)"),
    ("yoy", "成长性(Growth)"),
    ("degm", "成长性(Growth)"),
    ("sue", "成长性(Growth)"),
    ("roe_growth", "成长性(Growth)"),
    ("growth", "成长性(Growth)"),
    # ── 杠杆风险(Leverage) ──
    ("debt", "杠杆风险(Leverage)"),
    ("leverage", "杠杆风险(Leverage)"),
    ("liability_ratio", "杠杆风险(Leverage)"),
    ("financial_leverage", "杠杆风险(Leverage)"),
    ("interest_coverage", "杠杆风险(Leverage)"),
    # ── 流动性偿债(Liquidity) ──
    ("current_ratio", "流动性偿债(Liquidity)"),
    ("quick_ratio", "流动性偿债(Liquidity)"),
    ("cash_ratio", "流动性偿债(Liquidity)"),
    ("cash_to_current", "流动性偿债(Liquidity)"),
    ("current_liab", "流动性偿债(Liquidity)"),
    ("coverage", "流动性偿债(Liquidity)"),
    ("liquid", "流动性偿债(Liquidity)"),
    # ── 运营效率(Efficiency) ──
    ("asset_turnover", "运营效率(Efficiency)"),
    ("receivable_turnover", "运营效率(Efficiency)"),
    ("payable_turnover", "运营效率(Efficiency)"),
    ("inventory_turnover", "运营效率(Efficiency)"),
    ("fixed_asset_turnover", "运营效率(Efficiency)"),
    ("total_asset_turnover", "运营效率(Efficiency)"),
    ("inv_turnover", "运营效率(Efficiency)"),
    ("working_capital", "运营效率(Efficiency)"),
    # ── 现金流质量(CashFlow) ──
    ("cash_flow", "现金流质量(CashFlow)"),
    ("cashflow", "现金流质量(CashFlow)"),
    ("ocf", "现金流质量(CashFlow)"),
    ("ocfp", "现金流质量(CashFlow)"),
    ("free_cash", "现金流质量(CashFlow)"),
    ("ncf", "现金流质量(CashFlow)"),
    ("moneycap_assets", "现金流质量(CashFlow)"),
    ("cash_to_asset", "现金流质量(CashFlow)"),
    ("cash_to_liability", "现金流质量(CashFlow)"),
    ("operate_cash", "现金流质量(CashFlow)"),
    # ── 分析师预期(Analyst) ──
    ("analyst", "分析师预期(Analyst)"),
    ("forecast", "分析师预期(Analyst)"),
    ("target_price", "分析师预期(Analyst)"),
    ("rating", "分析师预期(Analyst)"),
    ("recommend", "分析师预期(Analyst)"),
    # ── 小盘SMB(SMB) ──
    ("market_cap", "小盘SMB(SMB)"),
    ("size", "小盘SMB(SMB)"),
    ("ln_cap", "小盘SMB(SMB)"),
    ("circulating_cap", "小盘SMB(SMB)"),
    ("capitalization", "小盘SMB(SMB)"),
    # ── 进攻Alpha(Alpha) ──
    ("roc_", "进攻Alpha(Alpha)"),
    ("momentum", "进攻Alpha(Alpha)"),
    ("reversal_", "进攻Alpha(Alpha)"),
    ("rank_1m", "进攻Alpha(Alpha)"),
    ("price_1", "进攻Alpha(Alpha)"),
    ("price_3", "进攻Alpha(Alpha)"),
    ("relative_strength", "进攻Alpha(Alpha)"),
    ("cumulative_range", "进攻Alpha(Alpha)"),
    ("alpha", "进攻Alpha(Alpha)"),
    # ── 防御底仓(Defense) ──
    ("atr", "防御底仓(Defense)"),
    ("atr_", "防御底仓(Defense)"),
    ("volatility", "防御底仓(Defense)"),
    ("pe_ratio", "防御底仓(Defense)"),
    ("pb_ratio", "防御底仓(Defense)"),
    ("ps_ratio", "防御底仓(Defense)"),
    ("pcf_ratio", "防御底仓(Defense)"),
    ("book_to_price", "防御底仓(Defense)"),
    ("dividend", "防御底仓(Defense)"),
    ("altman_z", "防御底仓(Defense)"),
    ("market_leverage", "防御底仓(Defense)"),
    ("beta", "防御底仓(Defense)"),
    # ── 交易活跃(Activity) ──
    ("turnover_rate", "交易活跃(Activity)"),
    ("volume", "交易活跃(Activity)"),
    ("turnover", "交易活跃(Activity)"),
    ("vpt", "交易活跃(Activity)"),
    ("fix_ratio", "交易活跃(Activity)"),
    ("amount", "交易活跃(Activity)"),
    # ── 短线题材(Theme) ──
    ("money_flow", "短线题材(Theme)"),
    ("vwap", "短线题材(Theme)"),
    ("sentiment", "短线题材(Theme)"),
    ("flow_net_mom", "短线题材(Theme)"),
    # ── 技术摆动(Oscillator) ──
    ("kdj", "技术摆动(Oscillator)"),
    ("rsi", "技术摆动(Oscillator)"),
    ("macd", "技术摆动(Oscillator)"),
    ("ma_", "技术摆动(Oscillator)"),
    ("bias", "技术摆动(Oscillator)"),
    ("bb", "技术摆动(Oscillator)"),
    ("cci", "技术摆动(Oscillator)"),
    ("william", "技术摆动(Oscillator)"),
    ("adx", "技术摆动(Oscillator)"),
    ("aroon", "技术摆动(Oscillator)"),
    ("stoch", "技术摆动(Oscillator)"),
    ("trix", "技术摆动(Oscillator)"),
    ("ultosc", "技术摆动(Oscillator)"),
    ("wr", "技术摆动(Oscillator)"),
    ("fifty_two_week", "技术摆动(Oscillator)"),
    ("bear_power", "技术摆动(Oscillator)"),
    ("bull_power", "技术摆动(Oscillator)"),
    ("cr_20", "技术摆动(Oscillator)"),
    ("mass_index", "技术摆动(Oscillator)"),
]

# ──────────────────────────────────────────────
# 6. 原始因子批量映射（raw_daily_* / raw_money_flow_* / raw_performance_* 命名）
#    放在关键词匹配之后、Fallback 之前
# ──────────────────────────────────────────────
_RAW_FACTOR_RULES: list[tuple[str, str]] = [
    ("raw_daily_amount", "交易活跃(Activity)"),
    ("raw_daily_volume", "交易活跃(Activity)"),
    ("raw_daily_turn", "交易活跃(Activity)"),
    ("raw_money_flow", "交易活跃(Activity)"),
    ("raw_daily_close", "技术摆动(Oscillator)"),
    ("raw_daily_high", "技术摆动(Oscillator)"),
    ("raw_daily_low", "技术摆动(Oscillator)"),
    ("raw_daily_vwap", "技术摆动(Oscillator)"),
    ("raw_daily_open", "防御底仓(Defense)"),
    ("raw_daily_ret", "进攻Alpha(Alpha)"),
    ("raw_daily_change", "短线题材(Theme)"),
    ("raw_daily_pct", "短线题材(Theme)"),
    ("raw_performance", "分析师预期(Analyst)"),
    ("raw_adjust", "防御底仓(Defense)"),
    # 额外衍生因子
    ("raw_daily_avg", "技术摆动(Oscillator)"),
    ("raw_daily_std", "技术摆动(Oscillator)"),
    ("raw_daily_max", "技术摆动(Oscillator)"),
    ("raw_daily_min", "技术摆动(Oscillator)"),
    ("raw_daily_median", "技术摆动(Oscillator)"),
]


def assign_dimensions(factor_name: str, category: str | None) -> list[str]:
    """将因子映射到 1-3 个维度。

    映射顺序:
      1. alpha101 精确匹配
      2. alpha191 前缀匹配
      3. qlib alpha158 后缀匹配（最长优先）
      4. Category 默认映射
      5. 关键词启发式匹配
      6. Fallback: ["进攻Alpha(Alpha)"]
    """
    name = factor_name.strip().lower()

    # 1. alpha101 精确语义映射
    if name in _ALPHA101_MAP:
        return _dedup(_ALPHA101_MAP[name])

    # 2. alpha191 前缀匹配
    if name.startswith("alpha191_") or (category and category == "alpha191"):
        _base = name.replace("alpha191_", "")
        for prefix, dims in sorted(_ALPHA191_PREFIX_MAP.items(), key=lambda x: -len(x[0])):
            if _base.startswith(prefix):
                return _dedup(dims)
        return ["进攻Alpha(Alpha)"]

    # 3. qlib alpha158 后缀匹配（最长优先）
    if name.startswith("qlib_alpha158_") or (category and category == "qlib"):
        _base = name.replace("qlib_alpha158_", "")
        for suffix in sorted(QLIB_SUFFIX_MAP, key=len, reverse=True):
            if _base.endswith(suffix.lower()):
                return _dedup(QLIB_SUFFIX_MAP[suffix])
        return ["防御底仓(Defense)"]

    # 4. Category 默认映射
    if category and category.strip().lower() in _CATEGORY_MAP:
        return _dedup(_CATEGORY_MAP[category.strip().lower()])

    # 5. 关键词启发式匹配
    for keyword, dim in _KEYWORD_RULES:
        if keyword in name:
            return [dim]


    # 5.5. 原始因子批量映射（raw_daily_* 命名）
    for prefix, dim in _RAW_FACTOR_RULES:
        if name.startswith(prefix):
            return [dim]

    # 6. No match — return empty list (no false catch-all)
    return []


def _dedup(dims: list[str]) -> list[str]:
    """去重但不改变顺序。"""
    seen: set[str] = set()
    result: list[str] = []
    for d in dims:
        if d not in seen:
            seen.add(d)
            result.append(d)
    return result
