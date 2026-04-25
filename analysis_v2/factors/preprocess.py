"""
factors/preprocess.py
因子预处理函数：winsorize_med, standardlize, neutralize

用于因子数据的去极值、标准化和中性化处理。
"""

from typing import Optional, List, Union
import warnings

import numpy as np
import pandas as pd


def winsorize_med(
    series: pd.Series,
    n: float = 3.0,
    fill_value: Optional[float] = None,
) -> pd.Series:
    """
    MAD-based winsorization.
    Clips values beyond n * MAD from median.

    Parameters
    ----------
    series : pd.Series
        Input factor values.
    n : float, default 3.0
        Number of MADs beyond which values are clipped.
    fill_value : float, optional
        Unused; kept for API compatibility.

    Returns
    -------
    pd.Series
        Winsorized series.
    """
    s = series.copy()
    s = s.replace([np.inf, -np.inf], np.nan)

    valid = s.dropna()
    if len(valid) == 0:
        return s

    med = valid.median()
    mad = (valid - med).abs().median()

    if mad == 0:
        mad = valid.std() / 1.4826
        if mad == 0:
            return s

    upper = med + n * mad * 1.4826
    lower = med - n * mad * 1.4826

    return s.clip(lower=lower, upper=upper)


def standardlize(
    series: pd.Series,
    winsorize: bool = True,
    winsorize_n: float = 3.0,
) -> pd.Series:
    """
    Z-Score standardization.
    Optionally winsorizes first.

    Parameters
    ----------
    series : pd.Series
        Input factor values.
    winsorize : bool, default True
        Whether to apply winsorization before standardization.
    winsorize_n : float, default 3.0
        MAD multiplier for winsorization.

    Returns
    -------
    pd.Series
        Standardized series with mean=0, std=1.
    """
    s = series.copy()
    s = s.replace([np.inf, -np.inf], np.nan)

    if winsorize:
        s = winsorize_med(s, n=winsorize_n)

    mean = s.mean()
    std = s.std()

    if std == 0 or np.isnan(std):
        return s

    return (s - mean) / std


def neutralize(
    series: pd.Series,
    market_cap: Optional[pd.Series] = None,
    industry_dummies: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """
    Neutralize factor values against market cap and/or industry.
    Uses OLS regression and returns residuals.

    Parameters
    ----------
    series : pd.Series
        Factor values to neutralize. Index should align with
        market_cap / industry_dummies.
    market_cap : pd.Series, optional
        Market cap values (raw, will be log-transformed internally).
    industry_dummies : pd.DataFrame, optional
        Industry dummy matrix (one-hot encoded).

    Returns
    -------
    pd.Series
        Residuals from OLS regression (neutralized factor).
    """
    securities = series.index.tolist()

    X_parts: List[np.ndarray] = []

    if market_cap is not None:
        mc = np.log(market_cap.reindex(securities).fillna(market_cap.mean()))
        X_parts.append(mc.values.reshape(-1, 1))

    if industry_dummies is not None:
        ind = industry_dummies.reindex(securities).fillna(0)
        X_parts.append(ind.values)

    if not X_parts:
        return series

    X = np.column_stack(X_parts)
    X = np.column_stack([np.ones(X.shape[0]), X])

    y = series.values
    valid_mask = ~(np.isnan(y) | np.any(np.isnan(X), axis=1))

    result = series.copy()

    if valid_mask.sum() > X.shape[1]:
        X_valid = X[valid_mask]
        y_valid = y[valid_mask]
        try:
            beta = np.linalg.lstsq(X_valid, y_valid, rcond=None)[0]
            residual = y_valid - X_valid @ beta
            result.loc[valid_mask] = residual
        except np.linalg.LinAlgError:
            pass

    return result


__all__ = [
    "winsorize_med",
    "standardlize",
    "neutralize",
]
