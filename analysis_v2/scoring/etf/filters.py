"""硬性过滤 — 流动性 / 存续期 / 数据完整度 / 异常检测"""
from __future__ import annotations
from datetime import datetime, timedelta
from typing import Optional

from .config import MIN_TRADING_DAYS, MIN_FUND_SIZE, LIQUIDITY_PARAMS
from .categories import classify_etf


def liquidity_filter(adv_20d: float, category: str) -> tuple[bool, str]:
    """
    流动性过滤。
    Returns: (pass, reason_if_failed)
    """
    thresholds = LIQUIDITY_PARAMS["filters"]
    threshold = thresholds.get(category, 100)  # default 100万/日
    if adv_20d < threshold:
        return False, f"日均成交{adv_20d:.0f}万 < {threshold}万门槛"
    return True, ""


def size_filter(fund_size: float, category: str) -> tuple[bool, str]:
    """规模过滤（亿）"""
    min_size = 0.5  # 5000万
    if fund_size < min_size:
        return False, f"规模{fund_size:.2f}亿 < {min_size:.2f}亿"
    return True, ""


def age_filter(listing_date: Optional[str]) -> tuple[bool, str]:
    """存续期过滤"""
    if listing_date is None:
        return False, "无成立日期"
    try:
        dt = datetime.strptime(listing_date[:10], "%Y-%m-%d")
        age_days = (datetime.today() - dt).days
        if age_days < 180:
            return False, f"成立不满半年({age_days}天)"
    except:
        return False, "成立日期格式错误"
    return True, ""


def data_integrity_filter(n_trading_days: int, n_periods: int) -> tuple[bool, str]:
    """数据完整度过滤"""
    if n_trading_days < MIN_TRADING_DAYS and n_periods < 3:
        return False, f"仅{n_trading_days}个交易日+{n_periods}个周期，数据不足"
    return True, ""


def hard_filters(code: str, name: str, category: str,
                 n_trading_days: int = 0, adv_20d: float = 0,
                 fund_size: float = 0,
                 listing_date: Optional[str] = None,
                 n_achievement_periods: int = 0,
                 is_active_fund: bool = False) -> tuple[bool, list[str]]:
    """
    执行所有硬性过滤。
    Returns: (pass, failure_reasons)
    """
    failures = []

    if not is_active_fund:
        # 流动性过滤（ETF特有）
        passed, reason = liquidity_filter(adv_20d, category)
        if not passed:
            failures.append(reason)

        # 规模过滤
        passed, reason = size_filter(fund_size, category)
        if not passed:
            failures.append(reason)

    # 存续期
    passed, reason = age_filter(listing_date)
    if not passed:
        failures.append(reason)

    # 数据完整度
    passed, reason = data_integrity_filter(n_trading_days, n_achievement_periods)
    if not passed:
        failures.append(reason)

    return len(failures) == 0, failures
