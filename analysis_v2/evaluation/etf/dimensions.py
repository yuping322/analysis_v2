# -*- coding: utf-8 -*-
"""
ETF 六大维度评分函数

提供:
  - score_return(close_prices, category)        → 收益分
  - score_risk(close_prices, category)           → 风险分
  - score_liquidity(amount_series)               → 流动性分
  - score_cost(name, category)                   → 成本分
  - score_stability(close_prices, category)      → 稳定分
  - score_tracking(...)                          → 跟踪分
  - linear_score, tanh_score, percentile_score   → 工具函数
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, Optional

from .config import (
    BOND_STABILITY_VOL_SCALE,
    RETURN_WEIGHTS_HIST,
    RETURN_RANK_SLOPE,
    RISK_MDD_LINEAR,
    RISK_VOL_LINEAR,
    RISK_CALMAR_TANH_LAMBDA,
    RISK_VAR_LINEAR,
    BOND_MDD_LINEAR,
    BOND_VOL_LINEAR,
    BOND_CALMAR_TANH_LAMBDA,
    BOND_VAR_LINEAR,
    BOND_LIQ_ADV_LINEAR,
    RISK_WEIGHTS,
    LIQ_ADV_LINEAR,
    COST_FEE_LINEAR,
    COST_PREMIUM_LINEAR,
    STABILITY_RANK_SLOPE,
    STABILITY_STD_SLOPE,
    STABILITY_MAX_BONUS,
    INDEXED_FUNDS_MGMT_FEE,
    CUSTODIAN_FEE_DEFAULT,
)
from .categories import get_risk_profile


# ═══════════════════════════════════════════════
#  工具函数
# ═══════════════════════════════════════════════

def linear_score(value: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """线性插值评分"""
    if value <= x1:
        return y1
    if value >= x2:
        return y2
    return y1 + (value - x1) / (x2 - x1) * (y2 - y1)


def tanh_score(value: float, lam: float = 2.0) -> float:
    """Tanh 压缩评分 → [0, 100]"""
    return np.tanh(value / lam) * 100


def percentile_score(values: np.ndarray, reverse: bool = True) -> np.ndarray:
    """百分位评分 (品类内), reverse=True 时值越大分越高"""
    ranks = np.argsort(np.argsort(values))
    if not reverse:
        ranks = len(values) - 1 - ranks
    scores = 100 * (1 - ranks / max(1, len(values) - 1) * 1.2)
    return np.clip(scores, 0, 100)


def _safe_ret(ret: Optional[float], default: float = 0.0) -> float:
    if ret is None or np.isnan(ret) or np.isinf(ret):
        return default
    return float(ret)


# ═══════════════════════════════════════════════
#  1. 收益维度
# ═══════════════════════════════════════════════

def score_return(close_prices: pd.Series, category: str = "其他ETF") -> Dict:
    """
    收益评分 (0-100)
    
    基于多周期收益 + 品类内百分位
    
    Returns:
        {"score": float, "ret_1m": float, "ret_3m": float, ...}
    """
    if close_prices is None or len(close_prices) < 20:
        return {"score": 50.0, "ret_1m": None, "ret_3m": None,
                "ret_6m": None, "ret_1y": None, "ret_ytd": None}

    prices = close_prices.dropna().values
    if len(prices) < 20:
        return {"score": 50.0}

    # 各周期收益
    ret_1m = (prices[-1] / prices[-22] - 1) * 100 if len(prices) >= 22 else None
    ret_3m = (prices[-1] / prices[-64] - 1) * 100 if len(prices) >= 64 else None
    ret_6m = (prices[-1] / prices[-126] - 1) * 100 if len(prices) >= 126 else None
    ret_1y = (prices[-1] / prices[-252] - 1) * 100 if len(prices) >= 252 else None

    # 今年以来 (假设首个交易日是1月第一个交易日)
    ret_ytd = None
    if isinstance(close_prices.index, pd.DatetimeIndex):
        year_start = close_prices[close_prices.index.year ==
                                  close_prices.index[-1].year]
        if len(year_start) > 0:
            ret_ytd = (prices[-1] / year_start.iloc[0] - 1) * 100
    if ret_ytd is None:
        # 无 DatetimeIndex 时用第一个可用值近似
        ret_ytd = (prices[-1] / prices[0] - 1) * 100

    # 原始收益分: 多周期加权
    raw = 0.0
    w_sum = 0.0
    period_weights = RETURN_WEIGHTS_HIST
    for period, ret in [("1m", ret_1m), ("3m", ret_3m),
                        ("6m", ret_6m), ("1y", ret_1y), ("ytd", ret_ytd)]:
        if ret is not None:
            w = period_weights.get(period, 0.0)
            raw += _safe_ret(ret) * w
            w_sum += w

    if w_sum > 0:
        raw = raw / w_sum

    # 如果是 < 63天（约3个月）的数据，只用已有权重
    score = max(0, min(100, raw + 50))

    return {
        "score": round(float(score), 1),
        "ret_1m": round(_safe_ret(ret_1m), 2) if ret_1m is not None else None,
        "ret_3m": round(_safe_ret(ret_3m), 2) if ret_3m is not None else None,
        "ret_6m": round(_safe_ret(ret_6m), 2) if ret_6m is not None else None,
        "ret_1y": round(_safe_ret(ret_1y), 2) if ret_1y is not None else None,
        "ret_ytd": round(_safe_ret(ret_ytd), 2) if ret_ytd is not None else None,
    }


# ═══════════════════════════════════════════════
#  2. 风险维度
# ═══════════════════════════════════════════════

def score_risk(close_prices: pd.Series, category: str = "其他ETF") -> Dict:
    """
    风险评分 (0-100)
    
    指标: MDD, Calmar, 年化波动率, VaR 95%
    权重按品类风险画像: equity / bond / reits
    """
    detail = {"score": 50.0}

    if close_prices is None or len(close_prices) < 20:
        return detail

    prices = close_prices.dropna().values
    if len(prices) < 20:
        return detail

    # 日收益率
    returns = np.diff(prices) / prices[:-1]

    # 根据品类调整风险评估参数
    profile = get_risk_profile(category)
    if profile == "bond":
        mdd_params = BOND_MDD_LINEAR
        vol_params = BOND_VOL_LINEAR
        calmar_lam = BOND_CALMAR_TANH_LAMBDA
        var_params = BOND_VAR_LINEAR
    else:
        mdd_params = RISK_MDD_LINEAR
        vol_params = RISK_VOL_LINEAR
        calmar_lam = RISK_CALMAR_TANH_LAMBDA
        var_params = RISK_VAR_LINEAR

    # 最大回撤
    peak = np.maximum.accumulate(prices)
    drawdown = (prices - peak) / peak
    max_dd = abs(float(np.min(drawdown))) * 100  # %

    # 年化波动率
    vol = float(np.std(returns)) * np.sqrt(252) * 100  # %

    # 下行波动率
    neg_rets = returns[returns < 0]
    down_vol = float(np.std(neg_rets)) * np.sqrt(252) * 100 if len(neg_rets) > 5 else vol

    # Calmar 比率
    ann_ret = float(np.mean(returns)) * 252 * 100  # %
    calmar = abs(ann_ret) / max_dd if max_dd > 0.01 else 3.0

    # VaR 95%
    var95 = abs(float(np.percentile(returns, 5))) * np.sqrt(252) * 100  # %

    # 分项评分
    mdd_s = linear_score(max_dd, **mdd_params)  # type: ignore
    vol_s = linear_score(vol, **vol_params)  # type: ignore
    calmar_s = tanh_score(calmar, calmar_lam)
    var_s = linear_score(var95, **var_params)  # type: ignore

    # 按品类选风险权重
    w = RISK_WEIGHTS.get(profile, RISK_WEIGHTS["equity"])

    total = (mdd_s * w["mdd"] + calmar_s * w["calmar"] +
             vol_s * w["vol"] + var_s * w["var"])

    return {
        "score": round(float(total), 1),
        "mdd": round(max_dd, 2),
        "calmar": round(calmar, 2),
        "vol": round(vol, 2),
        "var95": round(var95, 2),
    }


# ═══════════════════════════════════════════════
#  3. 流动性维度
# ═══════════════════════════════════════════════

def score_liquidity(amount_series: Optional[pd.Series], category: str = '其他ETF') -> Dict:
    """
    流动性评分 (0-100)
    
    指标: ADV_20d, ADV_60d, 成交额稳定性
    """
    detail = {"score": 50.0, "adv_20d": None, "adv_60d": None, "grade": "未知"}

    if amount_series is None or len(amount_series) < 5:
        return detail

    amount = amount_series.dropna().values
    if len(amount) < 5:
        return detail

    # 日均成交额 (万元)
    adv_20d = float(np.mean(amount[-20:])) / 10000 if len(amount) >= 20 else float(np.mean(amount)) / 10000
    adv_60d = float(np.mean(amount[-60:])) / 10000 if len(amount) >= 60 else adv_20d

    # 成交额稳定性: CV (越小越稳定)
    cv = float(np.std(amount[-20:]) / np.mean(amount[-20:])) if len(amount) >= 20 else 0.5

    # ADV 评分 (债券用更细粒度参数)
    from .categories import get_risk_profile
    if get_risk_profile(category) == "bond":
        adv_s = linear_score(adv_20d, **BOND_LIQ_ADV_LINEAR)  # type: ignore
    else:
        adv_s = linear_score(adv_20d, **LIQ_ADV_LINEAR)  # type: ignore
    # 稳定性评分
    stability_s = max(0, 100 * (1 - cv))

    # 综合
    total = adv_s * 0.7 + stability_s * 0.3

    # 流动性等级
    if adv_20d >= 10000:
        grade = "A+"
    elif adv_20d >= 500:
        grade = "A"
    elif adv_20d >= 100:
        grade = "B"
    elif adv_20d >= 10:
        grade = "C"
    else:
        grade = "D"

    return {
        "score": round(float(total), 1),
        "adv_20d": round(adv_20d, 0),
        "adv_60d": round(adv_60d, 0),
        "grade": grade,
    }


# ═══════════════════════════════════════════════
#  4. 成本维度
# ═══════════════════════════════════════════════

def score_cost(name: str, category: str = "其他ETF",
               real_mgmt_fee: Optional[float] = None,
               real_cust_fee: Optional[float] = None) -> Dict:
    """
    成本评分 (0-100)
    
    优先使用真实费率, 否则从名称推估
    """
    if real_mgmt_fee is not None:
        mgmt_fee = real_mgmt_fee
    else:
        # 从名称推估
        mgmt_fee = 0.50  # 默认
        for keyword, fee in sorted(INDEXED_FUNDS_MGMT_FEE.items(),
                                    key=lambda x: -len(x[0])):
            if keyword in name:
                mgmt_fee = fee
                break

    cust_fee = real_cust_fee if real_cust_fee is not None else CUSTODIAN_FEE_DEFAULT
    total_fee = mgmt_fee + cust_fee

    fee_s = linear_score(total_fee, **COST_FEE_LINEAR)  # type: ignore

    # 跨境ETF: 额外考虑溢价成本 (框架: 跨境= fee*0.5+premium*0.5, 普通=fee)
    premium_s = 100.0  # 无溢价数据时默认满分

    if category in ("跨境ETF", "港股ETF", "美股ETF"):
        premium_s = linear_score(0.0, **COST_PREMIUM_LINEAR)  # type: ignore
        score = fee_s * 0.5 + premium_s * 0.5
    else:
        score = fee_s

    return {
        "score": round(float(score), 1),
        "mgmt_fee": mgmt_fee,
        "cust_fee": cust_fee,
        "total_fee": round(total_fee, 3),
    }


# ═══════════════════════════════════════════════
#  5. 稳定性维度
# ═══════════════════════════════════════════════

def score_stability(close_prices: pd.Series, category: str = "其他ETF") -> Dict:
    """
    稳定性评分 (0-100)
    
    策略:
      - 短数据 (< 60天): 使用5日滚动收益波动率 + 胜率
      - 长数据 (≥60天): 多段收益一致性
    """
    detail = {"score": 50.0}

    if close_prices is None or len(close_prices) < 20:
        return detail

    prices = close_prices.dropna().values
    if len(prices) < 20:
        return detail

    n = len(prices)
    daily_rets = np.diff(prices) / prices[:-1]

    # 短数据 (< 60天): 使用滚动收益波动率 + 胜率
    if n < 60:
        rolling_window = 5
        rolling_rets = np.array([
            (prices[i] / prices[i-rolling_window] - 1) * 100
            for i in range(rolling_window, n)
        ])
        if len(rolling_rets) < 5:
            return {"score": 50.0, "note": "数据不足"}

        ret_vol = float(np.std(rolling_rets))
        win_rate = float((daily_rets > 0).mean()) * 100

        # 低滚动波动 = 高稳定性
        from .categories import get_risk_profile
        if get_risk_profile(category) == "bond":
            vol_scale = BOND_STABILITY_VOL_SCALE
        else:
            vol_scale = 3.0
        score = max(0, min(100, 100 - ret_vol * vol_scale))
        # 胜率加分
        if win_rate > 55:
            score += 5
        elif win_rate < 40:
            score -= 5
        score = max(0, min(100, score))

        return {
            "score": round(float(score), 1),
            "win_rate": round(win_rate, 1),
            "rolling_ret_vol": round(ret_vol, 2),
            "note": "短周期近似",
        }

    # 长数据 (≥60天): 多段收益一致性
    seg_size = n // 3
    if seg_size < 10:
        return detail

    seg_rets = []
    for i in range(3):
        start = i * seg_size
        end = (i + 1) * seg_size if i < 2 else n
        if end > start + 1:
            r = (prices[end - 1] / prices[start] - 1) * 100
            seg_rets.append(r)

    if len(seg_rets) < 2:
        return detail

    ret_std = float(np.std(seg_rets))
    ret_mean = float(np.mean(seg_rets))

    trend_bonus = 10 if ret_mean > 0 else 0
    # For bonds: use rolling volatility instead of multi-segment consistency
    # (better differentiation within category)
    from .categories import get_risk_profile
    if get_risk_profile(category) == "bond":
        rolling_window = 5
        rolling_rets = np.array([
            (prices[i] / prices[i-rolling_window] - 1) * 100
            for i in range(rolling_window, n)
        ])
        ret_vol = float(np.std(rolling_rets))
        win_rate = float((daily_rets > 0).mean()) * 100
        vol_score = max(0, min(100, 100 - ret_vol * BOND_STABILITY_VOL_SCALE))
        if win_rate > 80:
            vol_score += 5
        elif win_rate < 60:
            vol_score -= 5
        vol_score = max(0, min(100, vol_score))
        return {
            "score": round(float(vol_score), 1),
            "rolling_vol": round(ret_vol, 3),
            "win_rate": round(win_rate, 1),
        }

    stability = max(0, 100 - ret_std * 5) + trend_bonus
    stability = min(100, stability)

    return {
        "score": round(float(stability), 1),
        "seg_rets": [round(r, 2) for r in seg_rets],
        "ret_std": round(ret_std, 2),
    }


# ═══════════════════════════════════════════════
#  6. 跟踪质量维度 (可选)
# ═══════════════════════════════════════════════

def score_tracking(close_prices: pd.Series,
                   index_prices: Optional[pd.Series] = None) -> Dict:
    """
    跟踪质量评分 (0-100)
    
    当前无指数数据时返回默认分 (50)
    待接入指数行情后启用
    """
    detail = {"score": 50.0, "tracking_error": None, "tracking_diff": None}

    if close_prices is None or index_prices is None:
        detail["note"] = "无指数数据, 默认分"
        return detail

    # 对齐数据
    common = close_prices.dropna().align(index_prices.dropna(), join="inner")
    if len(common[0]) < 20:
        detail["note"] = "数据不足"
        return detail

    etf_rets = common[0].pct_change().dropna()
    idx_rets = common[1].pct_change().dropna()

    if len(etf_rets) < 20:
        detail["note"] = "收益率数据不足"
        return detail

    # 跟踪偏离 (均值差)
    td = float((etf_rets - idx_rets).mean() * 100)  # %

    # 跟踪误差 (标准差)
    te = float((etf_rets - idx_rets).std() * np.sqrt(252) * 100)  # %

    td_s = linear_score(abs(td), 0.01, 100, 0.5, 0)
    te_s = linear_score(te, 0.1, 100, 3.0, 0)

    score = td_s * 0.5 + te_s * 0.5

    return {
        "score": round(float(score), 1),
        "tracking_diff": round(td, 3),
        "tracking_error": round(te, 3),
    }
