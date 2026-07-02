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
    """计算 Deflated Sharpe Ratio。

    基于 IC 序列计算年化 IR，然后用 n_trials 做多重检验 deflation。

    Args:
        ic_series: IC 序列（一维数组，dtype=float）
        n_trials: 多重检验次数（来自账本 ledger.count()）

    Returns:
        (dsr, p_value): Deflated Sharpe Ratio 和对应 p-value
    """
    ic_series = np.asarray(ic_series, dtype=float)
    ic_series = ic_series[~np.isnan(ic_series)]
    T = len(ic_series)
    if T < 5:
        return 0.0, 1.0

    # 年化 IR: mean(IC) / std(IC) * sqrt(252)（假设日频）
    mean_ic = float(np.mean(ic_series))
    std_ic = float(np.std(ic_series, ddof=1))
    if std_ic < 1e-10:
        return mean_ic * np.sqrt(252), 0.0 if mean_ic > 0 else 1.0

    sr = mean_ic / std_ic  # 信息比率（IC 层面）
    ir_annual = sr * np.sqrt(252)

    # Bailey & de Prado (2014) DSR 闭式解
    # E[max_Z] ≈ (1 - gamma) * Phi^{-1}(1 - 1/N) + gamma * Phi^{-1}(1 - 1/N * e^{-1})
    # 简化: 用 (max of N i.i.d. normals) approximation
    if n_trials <= 1:
        dsr = sr
        p_val = 2 * (1 - stats.norm.cdf(abs(sr)))
        return float(dsr), float(p_val)

    gamma = 0.5772  # Euler-Mascheroni constant
    # 最大期望统计量（Euler-Mascheroni + 标准正态分位数近似）
    inv_n = 1.0 / n_trials
    z_max_coarse = stats.norm.ppf(1 - inv_n)
    z_max_fine = stats.norm.ppf(1 - inv_n * np.exp(-1))
    e_max_z = (1 - gamma) * z_max_coarse + gamma * z_max_fine

    # DSR = (SR_est - E[max_Z]) / std(SR)
    # std(SR)  ≈ sqrt((1 + gamma^2 * SR^2) / (T - 1))
    std_sr_est = np.sqrt((1 + gamma * gamma * sr * sr) / (T - 1))
    if std_sr_est < 1e-10:
        return float(ir_annual), 0.0

    adjusted_sr = (sr - e_max_z) / std_sr_est
    dsr = adjusted_sr * np.sqrt(252)
    p_val = 1.0 - stats.norm.cdf(adjusted_sr)

    return float(dsr), float(p_val)


def dsr_pass(ic_series: np.ndarray, n_trials: int, threshold: float = 0.5) -> bool:
    """DSR 是否通过阈值。"""
    dsr_val, _ = compute_dsr(ic_series, n_trials)
    return dsr_val >= threshold
