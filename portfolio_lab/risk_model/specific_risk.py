"""Step 3b — Δ 特异风险（T6 §3.5）：EWMA → 结构化模型 → 贝叶斯收缩。

① 残差波动 EWMA          σ_u,i 的指数加权估计
② 结构化模型              log(σ_u) ~ 市值 + 流动性 + 行业，填补样本不足的股票
③ 贝叶斯收缩              向同市值分组均值收缩，强度与样本量反相关
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def ewma_specific_vol(
    residuals: pd.DataFrame, halflife: float = 90.0, min_obs: int = 10
) -> tuple[pd.Series, pd.Series]:
    """逐股票对 Step 2 输出的残差面板做 EWMA 波动估计。

    Returns:
        (sigma_u, n_obs) — sigma_u 是标准差口径的 EWMA 波动；n_obs 是该股票
        参与估计的有效残差观测数（用于 Step ③ 贝叶斯收缩的强度）。样本数
        < min_obs 的股票在 sigma_u 中缺席（留给 Step ② 结构化模型填补）。
    """
    sigma: dict[str, float] = {}
    n_obs: dict[str, int] = {}
    for symbol in residuals.columns:
        s = residuals[symbol].dropna()
        n_obs[symbol] = len(s)
        if len(s) < min_obs:
            continue
        n = len(s)
        lam = 0.5 ** (1.0 / halflife)
        age = np.arange(n)[::-1]
        w = lam**age
        w = w / w.sum()
        var = float((w * s.to_numpy(dtype=float) ** 2).sum())
        sigma[symbol] = float(np.sqrt(max(var, 1e-18)))
    return (
        pd.Series(sigma, index=residuals.columns, dtype=float),
        pd.Series(n_obs, index=residuals.columns, dtype=float),
    )


def structural_model_fill(
    sigma_u: pd.Series,
    log_size: pd.Series,
    liquidity: pd.Series,
    industry: pd.Series,
    min_fit_obs: int = 20,
) -> pd.Series:
    """结构化模型：log(σ_u) ~ 市值 + 流动性 + 行业，填补样本不足的股票。

    只用已有 σ_u 估计的股票拟合回归，再用回归系数预测缺失股票的 σ_u——
    样本不足不等于风险为 0，必须用同类股票的特征外推，而不是留 NaN 传播
    到 Δ 对角线里。
    """
    known = sigma_u.dropna()
    result = sigma_u.copy()
    missing_idx = sigma_u.index[sigma_u.isna()]
    if len(missing_idx) == 0 or len(known) < min_fit_obs:
        return result

    y = np.log(known.clip(lower=1e-12))
    X = pd.DataFrame(
        {
            "size": log_size.reindex(known.index),
            "liquidity": liquidity.reindex(known.index),
        }
    )
    ind_dummies = pd.get_dummies(
        industry.reindex(known.index), prefix="ind", drop_first=True, dtype=float
    )
    X = pd.concat([X, ind_dummies], axis=1)

    fit_mask = X.notna().all(axis=1) & y.notna()
    if fit_mask.sum() < min_fit_obs:
        return result

    X_fit = sm.add_constant(X.loc[fit_mask].astype(float))
    model = sm.OLS(y.loc[fit_mask], X_fit).fit()

    X_pred = pd.DataFrame(
        {
            "size": log_size.reindex(missing_idx),
            "liquidity": liquidity.reindex(missing_idx),
        }
    )
    ind_pred = pd.get_dummies(
        industry.reindex(missing_idx), prefix="ind", drop_first=True, dtype=float
    )
    ind_pred = ind_pred.reindex(columns=ind_dummies.columns, fill_value=0.0)
    X_pred = pd.concat([X_pred, ind_pred], axis=1)
    pred_mask = X_pred.notna().all(axis=1)
    if pred_mask.sum() == 0:
        return result

    X_pred_fit = sm.add_constant(
        X_pred.loc[pred_mask].astype(float), has_constant="add"
    )
    X_pred_fit = X_pred_fit.reindex(columns=X_fit.columns, fill_value=0.0)
    pred_log_sigma = model.predict(X_pred_fit)
    result.loc[pred_mask.index[pred_mask]] = np.exp(pred_log_sigma)
    return result


def bayesian_shrinkage(
    sigma_u: pd.Series,
    market_cap: pd.Series,
    n_obs: pd.Series,
    n_groups: int = 10,
    n0: float = 60.0,
) -> pd.Series:
    """贝叶斯收缩：向同市值分组均值收缩，收缩强度与样本量反相关。

    收缩权重 ``w = n / (n + n0)``：样本量 n 越大越信任个股自身估计
    （w→1），越小越向分组均值收缩（w→0）。``n0`` 是"半衰"样本量——
    n=n0 时权重恰好 0.5。

    分组用市值十分位（Barra 标准做法：同一市值分组内特异波动的横截面
    分布相对同质，均值是合理的收缩目标）。
    """
    sigma_u = sigma_u.copy()
    cap = market_cap.reindex(sigma_u.index)
    n = n_obs.reindex(sigma_u.index).fillna(0.0)

    valid_cap = cap.notna() & (cap > 0) & sigma_u.notna()
    if valid_cap.sum() == 0:
        return sigma_u

    groups = pd.Series(index=sigma_u.index, dtype="float64")
    n_bins = min(n_groups, valid_cap.sum())
    if n_bins < 2:
        group_mean = pd.Series(sigma_u[valid_cap].mean(), index=sigma_u.index)
    else:
        groups.loc[valid_cap] = pd.qcut(
            cap[valid_cap].rank(method="first"), int(n_bins), labels=False
        )
        group_mean_by_bin = sigma_u[valid_cap].groupby(groups[valid_cap]).mean()
        group_mean = groups.map(group_mean_by_bin)
        group_mean = group_mean.fillna(sigma_u[valid_cap].mean())

    w = n / (n + n0)
    w = w.clip(0.0, 1.0)
    shrunk = w * sigma_u + (1.0 - w) * group_mean
    return shrunk.where(sigma_u.notna(), sigma_u)


def estimate_specific_risk(
    residuals: pd.DataFrame,
    log_size: pd.Series,
    liquidity: pd.Series,
    industry: pd.Series,
    market_cap: pd.Series,
    halflife: float = 90.0,
    min_obs: int = 10,
    n_groups: int = 10,
    shrinkage_n0: float = 60.0,
) -> pd.Series:
    """三步串联的完整 Δ 特异风险估计流水线，返回标准差口径的 Series。"""
    sigma_u, n_obs = ewma_specific_vol(residuals, halflife=halflife, min_obs=min_obs)
    sigma_u = structural_model_fill(sigma_u, log_size, liquidity, industry)
    return bayesian_shrinkage(
        sigma_u, market_cap, n_obs, n_groups=n_groups, n0=shrinkage_n0
    )


__all__ = [
    "bayesian_shrinkage",
    "estimate_specific_risk",
    "ewma_specific_vol",
    "structural_model_fill",
]
