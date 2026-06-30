"""
硬性过滤规则 — 参考 docs/etf_fund_evaluation_framework.md 第4.3节
"""
from typing import Dict, Optional

# ── 流动性过滤门槛 (万元/日) ──
LIQUIDITY_THRESHOLDS: Dict[str, float] = {
    "宽基-沪深300": 200,
    "宽基-中证500": 200,
    "宽基-中证1000": 200,
    "宽基-科创板": 200,
    "宽基-创业板": 200,
    "宽基-A500": 200,
    "宽基-A50": 200,
    "宽基-上证50": 200,
    "宽基-其他": 200,
    "策略-红利": 200,
    "策略-SmartBeta": 200,
    "主题-科技": 200,
    "主题-宏观": 200,
    "跨境-港股": 100,
    "跨境-美股": 100,
    "跨境-其他": 100,
    "利率债ETF": 100,
    "信用债ETF": 50,
    "公司债ETF": 50,
    "科创债ETF": 50,
    "可转债ETF": 100,
    "短融ETF": 100,
    "货币ETF": 500,
    "商品ETF": 100,
    "REITs": 10,
    "增强型ETF": 100,
    "其他ETF": 50,
}

# ── 规模过滤门槛 (万元) ──
SIZE_THRESHOLDS: Dict[str, float] = {
    "DEFAULT": 5000,  # 默认 < 5000万 有清盘风险
}

# ── 存续期过滤 (年) ──
MIN_AGE_YEARS: float = 0.5  # 至少6个月


def check_size(size_yuan: float, category: str = "DEFAULT") -> tuple:
    """检查规模是否达标。返回 (pass, reason)"""
    threshold = SIZE_THRESHOLDS.get(category, SIZE_THRESHOLDS["DEFAULT"])
    if size_yuan < threshold * 10000:
        return False, f"规模{size_yuan/10000:.0f}万 < {threshold}万"
    return True, ""


def check_liquidity(avg_daily_turnover_wan: float, category: str) -> tuple:
    """检查流动性是否达标"""
    threshold = LIQUIDITY_THRESHOLDS.get(category, 50)
    if avg_daily_turnover_wan < threshold:
        return False, f"日均成交{avg_daily_turnover_wan:.0f}万 < {threshold}万"
    return True, ""


def check_age(age_years: float) -> tuple:
    """检查成立年限"""
    if age_years < MIN_AGE_YEARS:
        return False, f"成立仅{age_years:.1f}年 < {MIN_AGE_YEARS}年"
    return True, ""


def check_data_completeness(n_days: int, category: str) -> tuple:
    """检查数据完整度"""
    min_days = 20
    if n_days < min_days:
        return False, f"仅{n_days}个交易日 < {min_days}"
    return True, ""
