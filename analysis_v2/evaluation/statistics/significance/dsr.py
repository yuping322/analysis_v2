"""Deflated Sharpe Ratio (DSR) — Bailey & López de Prado (2014) 修正实现。

修复原实现的三处问题：
  1. 增加方向对齐（align_direction / direction），避免反向有效因子因负均值直接失败；
  2. 增加 Newey-West HAC 长期方差估计与有效样本量 N_eff 校正，消除多日重叠收益导致的 t 值虚高；
  3. 完整引入 Bailey & López de Prado (2014) 的偏度（skewness）与峰度（kurtosis）方差修正项。
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def newey_west_tstat(x: np.ndarray, max_lag: int = 5) -> tuple[float, float, float]:
    """Newey-West HAC t 检验，返回 (t_stat, two_sided_p_value, n_eff)。"""
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 15:
        return 0.0, 1.0, float(n)
    mu = float(np.mean(arr))
    e = arr - mu
    gamma0 = float(np.dot(e, e) / n)
    if gamma0 <= 1e-18:
        return 0.0, 1.0, float(n)

    lrv = gamma0
    L = min(max(int(max_lag), 0), n // 4)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gl = float(np.dot(e[lag:], e[:-lag]) / n)
        lrv += 2.0 * w * gl
    lrv = max(lrv, gamma0 * 0.25)
    se = math.sqrt(lrv / n)
    t_stat = mu / se if se > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=max(n - 1, 1))))
    n_eff = float(n * (gamma0 / lrv))
    return float(t_stat), p_val, n_eff


def compute_dsr(
    ic_series: np.ndarray,
    n_trials: int = 1,
    *,
    max_lag: int = 5,
    direction: int | None = None,
    align_direction: bool = True,
) -> tuple[float, float]:
    """计算经 HAC 有效样本量 + 高阶矩修正的 Deflated Sharpe Ratio (DSR)。

    Args:
        ic_series: 逐日 IC 序列
        n_trials: 多重检验次数 N（账本/候选池规模）
        max_lag: Newey-West HAC 最大滞后阶数（建议等于预测周期 horizon）
        direction: 显式方向 (+1 / -1)；None 且 align_direction=True 时由样本前半段自动锁定
        align_direction: 是否自动对齐反向因子方向

    Returns:
        (z_score, p_value): z_score > 0 表示通过多重检验 deflation
    """
    arr = np.asarray(ic_series, dtype=float)
    arr = arr[np.isfinite(arr)]
    T = len(arr)
    if T < 10:
        return 0.0, 1.0

    if direction in (1, -1):
        sign = int(direction)
    elif align_direction:
        half = max(T // 2, 1)
        is_m = float(np.mean(arr[:half]))
        ref = is_m if abs(is_m) > 1e-10 else float(np.mean(arr))
        sign = 1 if ref >= 0 else -1
    else:
        sign = 1

    x = arr * sign
    mean_ic = float(np.mean(x))
    std_ic = float(np.std(x, ddof=1))
    if std_ic < 1e-10:
        return 0.0, 1.0

    sr = mean_ic / std_ic
    _, _, n_eff = newey_west_tstat(x, max_lag=max_lag)
    n_eff = max(n_eff, 10.0)

    skew = float(stats.skew(x)) if T >= 20 else 0.0
    kurt = float(stats.kurtosis(x, fisher=False)) if T >= 20 else 3.0
    denom_sq = max(1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr**2), 0.1)

    if n_trials <= 1:
        z = sr * math.sqrt(n_eff - 1.0) / math.sqrt(denom_sq)
        p = float(1.0 - stats.norm.cdf(z))
        return float(z), p

    # Bailey & López de Prado (2014) E[max_Z] Euler-Mascheroni 近似
    gamma_em = 0.5772156649
    nt = max(int(n_trials), 2)
    z1 = float(stats.norm.ppf(1.0 - 1.0 / nt))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (nt * math.e)))
    e_max_z = (1.0 - gamma_em) * z1 + gamma_em * z2
    sr0 = e_max_z / math.sqrt(n_eff)

    z_score = (sr - sr0) * math.sqrt(n_eff - 1.0) / math.sqrt(denom_sq)
    p_val = float(1.0 - stats.norm.cdf(z_score))
    return float(z_score), p_val


def dsr_pass(
    ic_series: np.ndarray,
    n_trials: int,
    threshold: float = 0.5,
    *,
    max_lag: int = 5,
    direction: int | None = None,
) -> bool:
    """DSR 是否通过阈值。"""
    dsr_val, _ = compute_dsr(ic_series, n_trials, max_lag=max_lag, direction=direction)
    return dsr_val >= threshold
