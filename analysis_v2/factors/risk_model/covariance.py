"""Step 3a — Σf 估计（T6 §3.4）：EWMA → Newey-West → 特征值调整。

三步缺一不可：
    ① EWMA 协方差（波动半衰期短、相关半衰期长）
    ② Newey-West 自相关调整（日频因子收益普遍一阶自相关，不修正会低估长周期风险）
    ③ 特征值调整（蒙特卡洛偏误修正）—— **必需项**：QP 优化器会系统性地在
       Σf 最小特征值方向上超配，这是它"吃掉"估计误差的数学必然，不做这步
       优化出的组合预测 TE 会稳定低于实际 TE。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ewma_weights(n: int, halflife: float) -> np.ndarray:
    """长度为 n 的 EWMA 权重，index 0 = 最早观测，index n-1 = 最新观测。"""
    lam = 0.5 ** (1.0 / halflife)
    age = np.arange(n)[::-1]  # 最新观测 age=0
    w = lam**age
    return w / w.sum()


def _project_psd(matrix: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """把（数值上）接近对称的矩阵投影到半正定锥：特征值裁剪到 ``floor`` 以上再重建。

    Newey-West 的滞后修正项之和在有限样本下不保证半正定，可能留下极小的
    负特征值（浮点噪声量级）。不处理的话，下游 `w' Σ w` 对齐在负特征值
    方向上的权重向量会算出负方差，`sqrt` 直接产出 NaN——这不是特征值调整
    步骤本身的职责，是每一步协方差估计都该有的数值卫生。
    """
    sym = (matrix + matrix.T) / 2
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, floor, None)
    projected = (eigvecs * eigvals) @ eigvecs.T
    return (projected + projected.T) / 2


def ewma_covariance(
    factor_returns: pd.DataFrame,
    halflife_vol: float = 42.0,
    halflife_corr: float = 200.0,
) -> pd.DataFrame:
    """EWMA 协方差：波动率与相关系数分别用不同半衰期估计再合成。

    Σ[i,j] = corr_ewma[i,j] * σ_ewma[i] * σ_ewma[j]

    波动半衰期短（对新信息敏感）、相关半衰期长（相关结构更稳定）是 Barra
    的标准做法（§3.4）。
    """
    F = factor_returns.dropna(how="all")
    if len(F) < 2:
        raise ValueError(f"因子收益历史样本数不足 2（实际 {len(F)}），无法估计协方差")
    F = F.fillna(0.0)
    X = F.to_numpy(dtype=float)
    n = len(F)

    def _weighted_cov(halflife: float) -> np.ndarray:
        w = _ewma_weights(n, halflife)
        mu = w @ X
        Xc = X - mu
        return (Xc * w[:, None]).T @ Xc

    cov_vol = _weighted_cov(halflife_vol)
    sigma = np.sqrt(np.clip(np.diag(cov_vol), 1e-18, None))

    cov_corr = _weighted_cov(halflife_corr)
    sigma_corr = np.sqrt(np.clip(np.diag(cov_corr), 1e-18, None))
    denom = np.outer(sigma_corr, sigma_corr)
    corr = np.divide(cov_corr, denom, out=np.zeros_like(cov_corr), where=denom > 1e-18)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)

    Sigma = corr * np.outer(sigma, sigma)
    Sigma = (Sigma + Sigma.T) / 2
    return pd.DataFrame(Sigma, index=F.columns, columns=F.columns)


def newey_west_adjust(
    factor_returns: pd.DataFrame,
    cov: pd.DataFrame,
    halflife_vol: float = 42.0,
    max_lags: int = 5,
) -> pd.DataFrame:
    """在 EWMA 协方差基础上叠加 Newey-West 自相关调整。

    加上滞后 1..max_lags 阶的（加权）自协方差矩阵，Bartlett 核加权：
        Σ_nw = Σ_ewma + Σ_l w_l * (Γ_l + Γ_l')， w_l = 1 - l/(max_lags+1)

    Γ_l 用与 ①同一半衰期的 EWMA 权重估计，保证"当前协方差"与"滞后修正项"
    的时间衰减口径一致。
    """
    F = factor_returns.dropna(how="all").fillna(0.0)
    n = len(F)
    X = F.to_numpy(dtype=float)
    w_full = _ewma_weights(n, halflife_vol)
    mu = w_full @ X
    Xc = X - mu

    Sigma = cov.reindex(index=F.columns, columns=F.columns).to_numpy(dtype=float).copy()

    for lag in range(1, max_lags + 1):
        if n - lag < 2:
            break
        bartlett = 1.0 - lag / (max_lags + 1)
        Xt = Xc[lag:]
        Xtl = Xc[:-lag]
        w_lag = w_full[lag:]
        w_lag = w_lag / w_lag.sum()
        Gamma = (Xt * w_lag[:, None]).T @ Xtl
        Sigma += bartlett * (Gamma + Gamma.T)

    Sigma = _project_psd(Sigma)
    return pd.DataFrame(Sigma, index=cov.index, columns=cov.columns)


def eigenfactor_adjust(
    cov: pd.DataFrame,
    n_periods: int,
    n_simulations: int = 1000,
    scale: float = 1.4,
    seed: int | None = 0,
) -> pd.DataFrame:
    """特征值调整（Menchero-Orr 蒙特卡洛偏误修正，T6 §3.4 ③，必需项）。

    原理：用估计出的 Σf 作为"真实"协方差模拟一批长度 n_periods 的因子收益
    序列，对每次模拟重新估计样本协方差并做特征分解；比较"模拟协方差在其
    自身特征向量方向上的方差"与"真实 Σf 投影到同一方向上的方差"，得到
    每个特征值方向的偏误系数。样本估计的协方差矩阵最小特征值方向系统性
    低估（估计误差被优化器放大），此处按偏误系数放大对应特征值。

    ``scale`` 是偏误修正的阻尼系数（Barra 文献典型取 1.2~1.4），完全不做
    阻尼（scale=1 等价于直接乘偏误系数）在小样本下会过度修正。

    Args:
        n_periods: 模拟序列长度，应取估计 Σf 时实际使用的有效样本数
            （近似为 EWMA 半衰期量级的观测数），过小会低估偏误、过大会
            高估偏误。
        n_simulations: 蒙特卡洛次数，次数越多偏误系数估计越稳定，但开销
            线性增长——可按周更新而不必每日重算（见任务文档"风险与回滚"）。
    """
    Sigma = cov.to_numpy(dtype=float)
    Sigma = (Sigma + Sigma.T) / 2
    k = Sigma.shape[0]

    eigvals, eigvecs = np.linalg.eigh(Sigma)
    eigvals = np.clip(eigvals, 1e-12, None)
    # 用裁剪后的特征值重建一份严格 PSD 的 Σ，后面全程只用这份——EWMA/
    # Newey-West 叠加后的原始 Σ 数值上可能有极小的负特征值（有限样本下
    # Newey-West 项不保证半正定），直接拿它去投影会在对应方向算出负的
    # "真实方差"，sqrt 出 NaN。
    Sigma_psd = (eigvecs * eigvals) @ eigvecs.T

    rng = np.random.default_rng(seed)
    bias_sq_sum = np.zeros(k)
    n_obs = max(n_periods, k + 2)

    for _ in range(n_simulations):
        z = rng.standard_normal((n_obs, k))
        f_sim = z * np.sqrt(eigvals) @ eigvecs.T  # cov(f_sim) ≈ Sigma_psd
        f_sim -= f_sim.mean(axis=0)
        sim_cov = (f_sim.T @ f_sim) / n_obs
        sim_cov = (sim_cov + sim_cov.T) / 2
        sim_eigvals, sim_eigvecs = np.linalg.eigh(sim_cov)

        # 把"真实"（模拟时当作真值用的）Σ 投影到模拟样本特征基下，看每个
        # 方向的真实方差是多少：b_k = sqrt(mean(真实方差 / 样本特征值))。
        # 样本特征值本身系统性地比真实值更分散（最小的偏低、最大的偏高），
        # 所以最小特征值方向上这个比值 > 1——用它去放大 Σ 自身对应秩次的
        # 特征值，才是"纠正低估"而不是"加剧低估"。
        sim_eigvals = np.clip(sim_eigvals, 1e-12, None)
        true_in_sim_basis = np.einsum(
            "ik,ij,jk->k", sim_eigvecs, Sigma_psd, sim_eigvecs
        )
        true_in_sim_basis = np.clip(true_in_sim_basis, 1e-12, None)
        bias_sq_sum += true_in_sim_basis / sim_eigvals

    bias = np.sqrt(bias_sq_sum / n_simulations)
    damped_bias = 1.0 + scale * (bias - 1.0)
    damped_bias = np.clip(damped_bias, 0.1, None)

    eigvals_adj = eigvals * damped_bias**2
    Sigma_adj = (eigvecs * eigvals_adj) @ eigvecs.T
    Sigma_adj = (Sigma_adj + Sigma_adj.T) / 2
    return pd.DataFrame(Sigma_adj, index=cov.index, columns=cov.columns)


def effective_sample_size(n: int, halflife: float) -> int:
    """EWMA 权重的有效样本量（Kish's effective sample size：1/Σw²）。

    蒙特卡洛偏误修正模拟的序列长度必须用**有效**样本量，不是原始历史行数：
    EWMA 对老观测指数降权，真实可用的独立信息量远小于行数本身——用行数
    当模拟长度会让模拟协方差比真实 EWMA 估计"更准"，从而系统性低估偏误、
    修正力度不够。
    """
    w = _ewma_weights(n, halflife)
    return max(round(1.0 / np.sum(w**2)), 2)


def estimate_factor_cov(
    factor_returns: pd.DataFrame,
    halflife_vol: float = 42.0,
    halflife_corr: float = 200.0,
    newey_west_lags: int = 5,
    apply_eigenfactor_adjustment: bool = True,
    eigenfactor_simulations: int = 1000,
    eigenfactor_scale: float = 1.4,
    seed: int | None = 0,
) -> pd.DataFrame:
    """三步串联的完整 Σf 估计流水线。

    ``apply_eigenfactor_adjustment=False`` 仅用于偏误检验的对照组
    （判据 3：关闭时标准化残差标准差应显著 >1.1，开启后落入 [0.9, 1.1]），
    生产路径必须为 True。
    """
    cov = ewma_covariance(
        factor_returns, halflife_vol=halflife_vol, halflife_corr=halflife_corr
    )
    cov = newey_west_adjust(
        factor_returns, cov, halflife_vol=halflife_vol, max_lags=newey_west_lags
    )
    if apply_eigenfactor_adjustment:
        n_obs = len(factor_returns.dropna(how="all"))
        n_periods = effective_sample_size(n_obs, halflife_vol)
        cov = eigenfactor_adjust(
            cov,
            n_periods=n_periods,
            n_simulations=eigenfactor_simulations,
            scale=eigenfactor_scale,
            seed=seed,
        )
    return cov


__all__ = [
    "eigenfactor_adjust",
    "estimate_factor_cov",
    "ewma_covariance",
    "newey_west_adjust",
]
