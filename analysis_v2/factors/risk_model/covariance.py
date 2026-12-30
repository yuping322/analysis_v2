"""因子协方差矩阵估计 — 委托给 quant_core.risk.covariance

保留原函数签名与默认值（含 ``seed`` 参数）以确保 analysis_v2 既有调用方零破坏，
底层数值实现统一由 ``quant_core.risk.covariance`` 提供（已通过 Golden 与 SciPy/sklearn 对拍）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from quant_core.risk.covariance import (
    effective_sample_size as _qc_effective_sample_size,
)
from quant_core.risk.covariance import (
    eigenfactor_adjust as _qc_eigenfactor_adjust,
)
from quant_core.risk.covariance import (
    estimate_factor_cov as _qc_estimate_factor_cov,
)
from quant_core.risk.covariance import (
    ewma_covariance as _qc_ewma_covariance,
)
from quant_core.risk.covariance import (
    newey_west_adjust as _qc_newey_west_adjust,
)
from quant_core.risk.covariance import (
    project_psd as _qc_project_psd,
)


def _ewma_weights(n: int, halflife: float) -> np.ndarray:
    """生成归一化指数衰减权重（最近日期权重最大）。"""
    decay = 0.5 ** (1.0 / halflife)
    exponents = np.arange(n - 1, -1, -1, dtype=float)
    weights = decay**exponents
    return weights / weights.sum()


def _project_psd(matrix: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """投影至对称半正定矩阵。"""
    return _qc_project_psd(matrix, floor=floor)


def ewma_covariance(
    factor_returns: pd.DataFrame,
    halflife_vol: float = 42.0,
    halflife_corr: float = 200.0,
) -> pd.DataFrame:
    """双半衰期 EWMA 因子协方差估计。"""
    return _qc_ewma_covariance(
        factor_returns, halflife_vol=halflife_vol, halflife_corr=halflife_corr
    )


def newey_west_adjust(
    factor_returns: pd.DataFrame,
    cov: pd.DataFrame,
    halflife_vol: float = 42.0,
    max_lags: int = 5,
) -> pd.DataFrame:
    """Newey-West 自相关修正。"""
    return _qc_newey_west_adjust(
        factor_returns, cov, halflife_vol=halflife_vol, max_lags=max_lags
    )


def eigenfactor_adjust(
    cov: pd.DataFrame,
    n_periods: int,
    n_simulations: int = 1000,
    scale: float = 1.4,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Barra USE4 特征因子蒙特卡洛偏差调整。"""
    rng = np.random.default_rng(seed)
    return _qc_eigenfactor_adjust(
        cov, n_periods=n_periods, rng=rng, n_simulations=n_simulations, scale=scale
    )


def effective_sample_size(n: int, halflife: float) -> int:
    """EWMA 有效样本数。"""
    return _qc_effective_sample_size(n, halflife=halflife)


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
    """完整因子协方差估计管线（EWMA -> Newey-West -> 特征因子调整）。"""
    rng = np.random.default_rng(seed)
    return _qc_estimate_factor_cov(
        factor_returns,
        rng=rng,
        halflife_vol=halflife_vol,
        halflife_corr=halflife_corr,
        newey_west_lags=newey_west_lags,
        apply_eigenfactor_adjustment=apply_eigenfactor_adjustment,
        eigenfactor_simulations=eigenfactor_simulations,
        eigenfactor_scale=eigenfactor_scale,
    )
