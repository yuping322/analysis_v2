"""01_ts_01 — Real SARIMAX seasonal-trend factor with robust fallback.

Fits a per-stock SARIMAX(p,d,q)(P,D,Q,s) on returns, then combines:

  factor = (ar.L1 coefficient) − β · σ̂_resid

SARIMAX params is a pandas Series with named index — iterate-by-name
instead of `dict(params)` which fails on the numpy-like structure.

Fallback when fit fails: simple AR(1)-style coefficient via least squares
of returns on their lag, ensures the factor still differs across stocks.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")

_FIRST_ERR: dict[str, str] = {}


def _get_param(res, names: list[str], default: float = 0.0) -> float:
    """Robust named-parameter lookup for SARIMAX fit result."""
    p = res.params
    if isinstance(p, pd.Series):
        for n in names:
            if n in p.index:
                v = float(p[n])
                if np.isfinite(v):
                    return v
        return default
    if isinstance(p, np.ndarray):
        return float(p[0]) if len(p) > 0 else default
    for n in names:
        if hasattr(p, n):
            try:
                return float(getattr(p, n))
            except Exception:  # noqa: BLE001
                continue
    return default


@register_plugin(
    "ts_ema_macd_combo", direction="01_time_series",
    train_window=80, order=(1, 0, 1), seasonal_order=(0, 0, 0, 0),
    season_period=5, risk_penalty=0.5,
    description="SARIMAX trend − risk-penalty factor",
)
def produce(
    panel, train_window: int = 80,
    order: tuple = (1, 0, 1),
    seasonal_order: tuple = (0, 0, 0, 0),
    season_period: int = 5,
    risk_penalty: float = 0.5,
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 30:
        return None

    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for col in close.columns:
        x = rets[col].dropna()
        if len(x) < train_window + 5:
            continue
        for i in range(train_window + 4, len(x), 5):
            seg = x.iloc[i - train_window:i].values
            try:
                mod = SARIMAX(seg, order=order, seasonal_order=seasonal_order,
                              enforce_stationarity=False,
                              enforce_invertibility=False)
                res = mod.fit(disp=False, maxiter=20)
                mu = _get_param(res, ["ar.L1", "ar1"], default=0.0)
                sigma = float(np.std(res.resid)) + 1e-9
                if not np.isfinite(mu):
                    mu = 0.0
                factor_val = mu - risk_penalty * sigma
                end = min(i + 5, len(x))
                out.iloc[i:end, out.columns.get_loc(col)] = factor_val
            except Exception as e:  # noqa: BLE001
                _FIRST_ERR.setdefault(col, f"{type(e).__name__}: {str(e)[:80]}")
                # fallback: OLS AR(1) coefficient
                win = x.iloc[i - min(80, i - 1):i].values
                if len(win) >= 10 and win.std() > 1e-9:
                    y = win[1:]
                    X = win[:-1]
                    coef = float(np.cov(X, y)[0, 1] / (np.var(X) + 1e-12))
                else:
                    coef = 0.0
                end = min(i + 5, len(x))
                out.iloc[i:end, out.columns.get_loc(col)] = coef * 0.1
    return cs_rank(out)
