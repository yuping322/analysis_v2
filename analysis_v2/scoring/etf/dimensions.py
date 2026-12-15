"""六大维度评分实现"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COST_PARAMS, LIQUIDITY_PARAMS, RISK_PARAMS

# ════════════════════════════════════════════════════════════════
# 1. 收益维度 Return
# ════════════════════════════════════════════════════════════════


def _safe_pct(a, b):
    if b is None or b == 0 or np.isnan(b):
        return None
    return (a / b - 1) * 100


def score_return_from_hist(hist_df: pd.DataFrame, weights: dict | None = None) -> float:
    """
    从日行情数据计算收益分（百分位法，由调用方做品类内归一化）。
    返回 (raw_score, metrics_dict)
    """
    if weights is None:
        weights = {"1m": 0.15, "3m": 0.25, "6m": 0.35, "ytd": 0.25}

    df = hist_df.sort_values("date")
    closes = df["close"].values
    first_close = closes[0]
    last_close = closes[-1]

    # 多周期收益
    result = {}
    n = len(closes)
    try:
        result["1m"] = _safe_pct(last_close, closes[-21]) if n >= 22 else None
        result["3m"] = _safe_pct(last_close, closes[-63]) if n >= 64 else None
        result["6m"] = _safe_pct(last_close, closes[-126]) if n >= 127 else None
    except Exception:
        pass
    result["ytd"] = _safe_pct(last_close, first_close)  # full period proxy

    # 加权收益
    total_w = 0
    weighted_ret = 0
    for period, w in weights.items():
        if (
            period in result
            and result[period] is not None
            and not np.isnan(result[period])
        ):
            weighted_ret += result[period] * w
            total_w += w

    if total_w == 0:
        return 0, {"weighted_return": 0}

    return weighted_ret / total_w, {
        "period_returns": result,
        "weighted_return": weighted_ret / total_w,
    }


def score_return_from_achievement(ach_df: pd.DataFrame) -> tuple[float, dict]:
    """
    从雪球多周期业绩数据计算收益。
    返回 (weighted_return, metrics_dict)
    """
    metrics = {}
    total_w = 0
    weighted_ret = 0

    # 年度收益
    for year in range(2023, 2026):  # 2023-2025
        year_str = str(year)
        rows = ach_df[ach_df["周期"] == year_str]
        if not rows.empty:
            ret = rows.iloc[0]["本产品区间收益"]
            if pd.notna(ret):
                w = 0.35 if year == 2025 else (0.25 if year == 2024 else 0.15)
                weighted_ret += ret * w
                total_w += w
                metrics[f"R_{year}"] = ret

    # YTD
    ytd = ach_df[ach_df["周期"] == "今年以来"]
    if not ytd.empty:
        ret = ytd.iloc[0]["本产品区间收益"]
        if pd.notna(ret):
            weighted_ret += ret * 0.25
            total_w += 0.25
            metrics["R_ytd"] = ret

    metrics["weighted_return"] = weighted_ret / total_w if total_w > 0 else 0
    return metrics["weighted_return"], metrics


# ════════════════════════════════════════════════════════════════
# 2. 风险维度 Risk
# ════════════════════════════════════════════════════════════════


def compute_risk_metrics_from_daily(hist_df: pd.DataFrame) -> dict:
    """从日行情计算各种风险指标"""
    df = hist_df.sort_values("date")
    if len(df) < 5:
        return {"vol": 0, "mdd": 0, "calmar": 0, "var_95": 0, "downside_vol": 0}

    closes = df["close"].values
    daily_ret = np.diff(closes) / closes[:-1]

    # 年化波动率
    vol = float(np.std(daily_ret) * np.sqrt(252) * 100) if len(daily_ret) > 1 else 0

    # 最大回撤
    peak = np.maximum.accumulate(closes)
    drawdown = (closes - peak) / peak * 100
    mdd = float(np.min(drawdown))

    # Calmar比率
    total_period_days = (df["date"].iloc[-1] - df["date"].iloc[0]).days or 1
    ann_return = (
        (closes[-1] / closes[0]) ** (252 / total_period_days) - 1
        if total_period_days > 0
        else 0
    )
    calmar = ann_return / abs(mdd) if mdd < -0.5 else 0

    # VaR 95%
    var_95 = (
        float(np.percentile(daily_ret, 5) * np.sqrt(252) * 100)
        if len(daily_ret) > 1
        else 0
    )

    # 下行波动率
    downside = daily_ret[daily_ret < 0]
    downside_vol = (
        float(np.std(downside) * np.sqrt(252) * 100) if len(downside) > 1 else 0
    )

    return {
        "vol": vol,
        "mdd": mdd,
        "calmar": calmar,
        "var_95": var_95,
        "downside_vol": downside_vol,
        "daily_returns_std": float(np.std(daily_ret)) if len(daily_ret) > 1 else 0,
    }


def linear_score(value, x1, y1, x2, y2):
    """线性插值，截断到 [0, 100]"""
    if x2 == x1:
        return 50
    score = y1 + (value - x1) * (y2 - y1) / (x2 - x1)
    return float(max(0, min(100, score)))


def score_risk(risk_metrics: dict, category: str) -> tuple[float, dict]:
    """计算风险综合分"""
    params = RISK_PARAMS

    # 各子指标
    mdd_score = linear_score(
        abs(risk_metrics.get("mdd", 0)),
        params["mdd_linear"]["x1"],
        params["mdd_linear"]["y1"],
        params["mdd_linear"]["x2"],
        params["mdd_linear"]["y2"],
    )

    vol_score = linear_score(
        risk_metrics.get("vol", 0),
        params["vol_linear"]["x1"],
        params["vol_linear"]["y1"],
        params["vol_linear"]["x2"],
        params["vol_linear"]["y2"],
    )

    calmar = abs(risk_metrics.get("calmar", 0))
    calmar_score = max(0, np.tanh(calmar / params["calmar_tanh_lambda"]) * 100)

    var_score = linear_score(
        abs(risk_metrics.get("var_95", 0)),
        params["var_linear"]["x1"],
        params["var_linear"]["y1"],
        params["var_linear"]["x2"],
        params["var_linear"]["y2"],
    )

    # 品类自适应权重
    if "债" in category:
        w_mdd, w_calmar, w_vol, w_var = 0.20, 0.30, 0.40, 0.10
    elif "REIT" in category:
        w_mdd, w_calmar, w_vol, w_var = 0.40, 0.30, 0.30, 0.00
    else:
        w_mdd, w_calmar, w_vol, w_var = 0.35, 0.25, 0.25, 0.15

    total = (
        mdd_score * w_mdd
        + calmar_score * w_calmar
        + vol_score * w_vol
        + var_score * w_var
    )

    return total, {
        "mdd_score": mdd_score,
        "vol_score": vol_score,
        "calmar_score": calmar_score,
        "var_score": var_score,
        "risk_total": total,
    }


# ════════════════════════════════════════════════════════════════
# 3. 流动性维度 Liquidity
# ════════════════════════════════════════════════════════════════


def compute_liquidity_metrics(hist_df: pd.DataFrame) -> dict:
    """从日行情计算流动性指标"""
    df = hist_df.sort_values("date")
    if len(df) < 5:
        return {"adv_20d": 0, "stability": 0, "spread_approx": 0}

    # 日均成交额（万）
    amounts = df["amount"].values * 10000  # 万
    adv_20d = (
        float(np.mean(amounts[-20:])) if len(amounts) >= 20 else float(np.mean(amounts))
    )

    # 成交额稳定性 (CV - 越小越稳定)
    stability = (
        1 - min(1, float(np.std(amounts) / np.mean(amounts)))
        if np.mean(amounts) > 0
        else 0
    )

    # 价差近似
    spreads = (df["high"].values - df["low"].values) / df["close"].values
    spread_approx = float(np.mean(spreads)) * 100  # %

    return {"adv_20d": adv_20d, "stability": stability, "spread_approx": spread_approx}


def score_liquidity(liquidity_metrics: dict) -> tuple[float, dict]:
    """流动性综合分"""
    params = LIQUIDITY_PARAMS
    adv = liquidity_metrics.get("adv_20d", 0)
    adv_score = linear_score(
        adv,
        params["adv_linear"]["x1"],
        params["adv_linear"]["y1"],
        params["adv_linear"]["x2"],
        params["adv_linear"]["y2"],
    )

    stability_score = float(max(0, liquidity_metrics.get("stability", 0) * 100))

    total = adv_score * 0.7 + stability_score * 0.3
    return total, {
        "adv_score": adv_score,
        "stability_score": stability_score,
        "liquidity_total": total,
    }


def liquidity_grade(adv_20d: float) -> str:
    """流动性等级"""
    if adv_20d >= 10000:
        return "A+"
    if adv_20d >= 500:
        return "A"
    if adv_20d >= 100:
        return "B"
    if adv_20d >= 10:
        return "C"
    return "D"


# ════════════════════════════════════════════════════════════════
# 4. 成本维度 Cost
# ════════════════════════════════════════════════════════════════


def score_cost(
    management_fee: float,
    custodian_fee: float,
    avg_premium: float = 0,
    is_cross_border: bool = False,
) -> tuple[float, dict]:
    """成本综合分"""
    params = COST_PARAMS
    total_fee = management_fee + custodian_fee

    fee_score = linear_score(
        total_fee,
        params["fee_linear"]["x1"],
        params["fee_linear"]["y1"],
        params["fee_linear"]["x2"],
        params["fee_linear"]["y2"],
    )

    if is_cross_border:
        premium_score = linear_score(
            avg_premium,
            params["premium_linear"]["x1"],
            params["premium_linear"]["y1"],
            params["premium_linear"]["x2"],
            params["premium_linear"]["y2"],
        )
        total = fee_score * 0.5 + premium_score * 0.5
    else:
        total = fee_score
        premium_score = 100  # N/A

    return total, {
        "fee_score": fee_score,
        "premium_score": premium_score,
        "total_fee": total_fee,
        "cost_total": total,
    }


# ════════════════════════════════════════════════════════════════
# 5. 稳定性维度 Stability
# ════════════════════════════════════════════════════════════════


def score_stability_from_achievement(ach_df: pd.DataFrame) -> tuple[float, dict]:
    """从雪球多周期数据计算稳定性"""
    from .config import STABILITY_PARAMS as P

    df = ach_df.copy()
    # 年度排名
    annual_ranks = []
    for year in range(2023, 2026):
        rows = df[df["周期"] == str(year)]
        if not rows.empty:
            rank_str = rows.iloc[0]["周期收益同类排名"]
            if pd.notna(rank_str):
                try:
                    n, d = str(rank_str).split("/")
                    rank_pct = int(n) / int(d)
                    annual_ranks.append(rank_pct)
                except Exception:
                    pass

    if len(annual_ranks) < 2:
        return 50, {
            "rank_level_score": 50,
            "stability_bonus": 0,
            "total": 50,
            "note": "数据不足2年",
        }

    mean_rank = np.mean(annual_ranks)
    std_rank = np.std(annual_ranks)

    # 排名水平
    rank_level = max(0, 100 * (1 - mean_rank * P["rank_slope"]))

    # 排名稳定性加分
    stability_bonus = max(0, P["max_bonus"] * (1 - std_rank * P["std_penalty_slope"]))

    total = rank_level + stability_bonus
    return float(min(100, total)), {
        "mean_rank": float(mean_rank),
        "std_rank": float(std_rank),
        "rank_level_score": float(rank_level),
        "stability_bonus": float(stability_bonus),
        "n_years": len(annual_ranks),
    }


# ════════════════════════════════════════════════════════════════
# 6. 跟踪质量维度 Tracking Quality
# ════════════════════════════════════════════════════════════════


def compute_tracking_quality(
    hist_df: pd.DataFrame,
    index_hist: pd.DataFrame | None = None,
    premium_data: list | None = None,
) -> tuple[float, dict]:
    """
    简化的跟踪质量评分（无指数数据时报NA）。
    """
    # 折溢价波动 (来自 spot 数据)
    premium_vol = 0
    if premium_data and len(premium_data) > 0:
        premium_vol = float(np.std(premium_data))

    # 无指数数据时用折溢价波动做简化评分
    p_score = linear_score(
        premium_vol,
        COST_PARAMS["premium_linear"]["x1"],
        100,
        COST_PARAMS["premium_linear"]["x2"],
        0,
    )

    # 无指数数据时，跟踪维度降权处理
    score = (
        p_score if index_hist is None else (p_score * 0.5 + 50)
    )  # placeholder for future
    return score, {
        "premium_vol": premium_vol,
        "td": 0,
        "te": 0,
        "tracking_total": score,
    }
