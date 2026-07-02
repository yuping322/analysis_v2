"""Deflated Sharpe Ratio (DSR) — Harvey-Liu-Zhu Multiple Testing Adjustment.

DSR 校正了多重检验对 Sharpe Ratio 的通胀效应。

    DSR = SR_adj / sqrt((1 + gamma^2 * SR^2) / (T - 1)) - ...

简化实现：按 Bailey & de Prado (2014) 的闭式解，
通过 N（多重检验次数/账本真实提交次数）对 IC 进行 deflation。

用法：
    dsr, p_value = compute_dsr(ic_series, n_trials=42)
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def compute_dsr(
    ic_series: np.ndarray,
    n_trials: int = 1,
) -> tuple[float, float]:
    """计算 Deflated Sharpe Ratio (DSR)。

    基于 IC 序列计算统计显著性，然后用 n_trials 做多重检验 deflation。
    返回 (z_score, p_value)：z_score > 0 表示通过 deflation。

    Args:
        ic_series: IC 序列
        n_trials: 多重检验次数

    Returns:
        (z_score, p_value): z_score 是无量纲 deflated 统计量（不是年化 IR）
    """
    ic_series = np.asarray(ic_series, dtype=float)
    ic_series = ic_series[~np.isnan(ic_series)]
    T = len(ic_series)
    if T < 10:
        return 0.0, 1.0

    mean_ic = float(np.mean(ic_series))
    std_ic = float(np.std(ic_series, ddof=1))
    if std_ic < 1e-10:
        return 0.0, 1.0

    sr = mean_ic / std_ic  # raw Sharpe-type ratio

    if n_trials <= 1:
        z = sr * np.sqrt(T)
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        return float(z), float(p)

    # Bailey & de Prado (2014) DSR
    # E[max_Z] using Euler-Mascheroni approximation
    gamma = 0.5772
    inv_n = 1.0 / n_trials
    z_max_coarse = stats.norm.ppf(1 - inv_n)
    z_max_fine = stats.norm.ppf(1 - inv_n * np.exp(-1))
    e_max_z = (1 - gamma) * z_max_coarse + gamma * z_max_fine

    # std(SR_hat) ≈ 1/sqrt(T)
    std_sr = 1.0 / np.sqrt(T - 1)

    adjusted_sr = (sr - e_max_z * std_sr) / std_sr
    z_score = adjusted_sr
    p_val = 1.0 - stats.norm.cdf(z_score)

    return float(z_score), float(p_val)


def dsr_pass(ic_series: np.ndarray, n_trials: int, threshold: float = 0.5) -> bool:
    """DSR 是否通过阈值。"""
    dsr_val, _ = compute_dsr(ic_series, n_trials)
    return dsr_val >= threshold
