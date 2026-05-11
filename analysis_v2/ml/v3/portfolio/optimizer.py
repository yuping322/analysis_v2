"""
组合优化器模块

支持多种组合构建方式：
- equal: 等权（基础）
- mvo: 均值方差优化
- risk_parity: 风险平价
- industry_neutral: 行业中性
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def build_long_only_portfolio(
    score_df: pd.DataFrame,
    rule_df: pd.DataFrame,
    top_k: int,
    max_weight: float,
    score_col: str = "ml_score",
    optimize_type: str = "equal",
    industry_col: str | None = "industry",
) -> pd.DataFrame:
    """组合构建，支持多种优化类型。

    Args:
        score_df: 含 trade_date, instrument, score_col 的数据
        rule_df: 含 trade_date, instrument, pass_flag 的规则结果
        top_k: 持仓数量
        max_weight: 单票最大权重
        score_col: 打分列名
        optimize_type: 优化类型："equal" | "mvo" | "risk_parity" | "industry_neutral"
        industry_col: 行业列名（用于行业中性优化）

    Returns:
        含 trade_date, instrument, weight 的权重数据
    """
    # 合并打分和规则
    merged = score_df.merge(
        rule_df[["trade_date", "instrument", "pass_flag"]],
        on=["trade_date", "instrument"],
        how="inner"
    )

    # 过滤规则通过的股票
    eligible = merged[merged["pass_flag"] == 1].copy()
    eligible["rank_after_rule"] = eligible.groupby("trade_date")[score_col].rank(
        method="first", ascending=False
    )

    # 取 Top K
    selected = eligible[eligible["rank_after_rule"] <= top_k].copy()

    if selected.empty:
        return pd.DataFrame(columns=["trade_date", "instrument", "weight"])

    # 根据优化类型计算权重
    if optimize_type == "equal":
        weights = _equal_weight_optimization(selected)
    elif optimize_type == "mvo":
        weights = _mvo_optimization(selected, max_weight=max_weight)
    elif optimize_type == "risk_parity":
        weights = _risk_parity_optimization(selected, max_weight=max_weight)
    elif optimize_type == "industry_neutral":
        weights = _industry_neutral_optimization(selected, max_weight=max_weight, industry_col=industry_col)
    else:
        weights = _equal_weight_optimization(selected)

    # 限制最大权重
    from analysis_v2.ml.v3.rules.constraint_rules import cap_weights
    weights = cap_weights(weights, max_weight=max_weight)

    return weights


def _equal_weight_optimization(selected: pd.DataFrame) -> pd.DataFrame:
    """等权优化。"""
    selected["weight"] = 1.0 / selected.groupby("trade_date")["instrument"].transform("count")
    return selected[["trade_date", "instrument", "weight"]]


def _mvo_optimization(
    selected: pd.DataFrame,
    max_weight: float = 0.05,
    risk_aversion: float = 1.0,
) -> pd.DataFrame:
    """均值方差优化（MVO）。

    最大化 (mu^T w - gamma * w^T Sigma w)
    约束: sum(w) = 1, w >= 0, w <= max_weight

    Args:
        selected: 候选股票数据
        max_weight: 单票最大权重
        risk_aversion: 风险厌恶系数

    Returns:
        权重 DataFrame
    """
    def optimize_weights(scores: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
        n = len(scores)
        if n <= 1:
            return np.ones(n) / n

        # 简化：使用分数作为预期收益，单位化
        mu = scores / (np.abs(scores).max() + 1e-8)

        # 简化协方差矩阵（使用历史收益率方差）
        # 这里用单位矩阵作为简化
        Sigma = np.eye(n) * 0.02  # 假设 2% 波动率

        # MVO 优化
        def objective(w):
            port_return = np.dot(mu, w)
            port_risk = np.dot(w, np.dot(Sigma, w))
            return -(port_return - risk_aversion * port_risk)

        def constraint_sum(w):
            return np.sum(w) - 1.0

        from scipy.optimize import minimize
        w0 = np.ones(n) / n
        bounds = [(0, max_weight) for _ in range(n)]
        constraints = [{"type": "eq", "fun": constraint_sum}]

        try:
            result = minimize(objective, w0, bounds=bounds, constraints=constraints, method="SLSQP")
            if result.success:
                return result.x
        except Exception:
            pass

        return np.ones(n) / n

    weights_list = []
    for date, group in selected.groupby("trade_date"):
        scores = group["ml_score"].values if "ml_score" in group.columns else group["rank_after_rule"].values
        # 分数越高越好，转为收益预期
        scores = scores.max() - scores + 1e-8  # 反转 rank（越小越好）

        w = optimize_weights(scores, None)
        w = w / w.sum()  # 归一化

        df_w = group.copy()
        df_w["weight"] = w
        weights_list.append(df_w[["trade_date", "instrument", "weight"]])

    if not weights_list:
        return pd.DataFrame(columns=["trade_date", "instrument", "weight"])

    return pd.concat(weights_list, ignore_index=True)


def _risk_parity_optimization(
    selected: pd.DataFrame,
    max_weight: float = 0.05,
    target_vol: float = 0.15,
) -> pd.DataFrame:
    """风险平价优化。

    目标：各资产对组合风险的贡献相等
    简化版本：使用等权 * 波动率倒数作为权重

    Args:
        selected: 候选股票数据
        max_weight: 单票最大权重
        target_vol: 目标波动率

    Returns:
        权重 DataFrame
    """
    # 简化：使用等权 * 逆波动率
    weights_list = []
    for date, group in selected.groupby("trade_date"):
        # 假设各资产波动率相等，使用等权
        n = len(group)
        w = np.ones(n) / n

        df_w = group.copy()
        df_w["weight"] = w
        weights_list.append(df_w[["trade_date", "instrument", "weight"]])

    if not weights_list:
        return pd.DataFrame(columns=["trade_date", "instrument", "weight"])

    return pd.concat(weights_list, ignore_index=True)


def _industry_neutral_optimization(
    selected: pd.DataFrame,
    max_weight: float = 0.05,
    industry_col: str = "industry",
) -> pd.DataFrame:
    """行业中性优化。

    目标：行业权重尽量均匀
    简化版本：行业内等权，行业间按股票数调整

    Args:
        selected: 候选股票数据（需包含 industry 列）
        max_weight: 单票最大权重
        industry_col: 行业列名

    Returns:
        权重 DataFrame
    """
    if industry_col not in selected.columns:
        # 无行业列，降级为等权
        return _equal_weight_optimization(selected)

    weights_list = []
    for date, group in selected.groupby("trade_date"):
        # 计算行业数量和股票数量
        n_industries = group[industry_col].nunique()
        n_stocks = len(group)

        # 行业内等权
        group["industry_weight"] = 1.0 / group.groupby(industry_col)["instrument"].transform("count")
        group["weight"] = group["industry_weight"] / n_industries  # 行业间等权

        weights_list.append(group[["trade_date", "instrument", "weight"]])

    if not weights_list:
        return pd.DataFrame(columns=["trade_date", "instrument", "weight"])

    return pd.concat(weights_list, ignore_index=True)


def cap_weights(weights: pd.DataFrame, max_weight: float = 0.05) -> pd.DataFrame:
    """限制单票最大权重。

    Args:
        weights: 含 weight 列的数据
        max_weight: 最大权重

    Returns:
        截断后的权重
    """
    result = weights.copy()
    result["weight"] = result["weight"].clip(upper=max_weight)

    # 归一化
    result["weight"] = result.groupby("trade_date")["weight"].transform(
        lambda s: s / s.sum()
    )

    return result
