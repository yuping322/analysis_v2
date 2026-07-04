"""01_ts_02 — Real ARIMA-based Bollinger-style breakout factor.

Fits a per-stock ARIMA(p,d,q) on the trailing price window (returns),
then computes a standardized residual. The fitted residual / sigma
ratio is the breakout signal.

The residual fraction is meaningful even if fit quality varies — so we
keep going with a robustness fallback (residual / vol) when ARIMA fit
fails for some sub-periods.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")

_FIRST_ERR: dict[str, str] = {}


def _safe_sigma(res, fallback_window: int = 20) -> float:
    """Get fitted sigma2 robustly: ARIMA params is ndarray, not a dict."""
    try:
        if hasattr(res, "sigma2") and np.isfinite(res.sigma2):
            return float(np.sqrt(res.sigma2))
    except Exception:  # noqa: BLE001
        pass
    return float(np.std(res.resid[-fallback_window:])) + 1e-9


@register_plugin(
    "ts_boll_breakout", direction="01_time_series",
    train_window=80, arima_order=(1, 1, 1),
    description="ARIMA(1,1,1) standardized residual breakout",
)
def produce(
    panel, train_window: int = 80, arima_order: tuple = (1, 1, 1),
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 5:
        return None

    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=rets.index, columns=close.columns, dtype=float)

    for col in close.columns:
        x = rets[col].dropna()
        if len(x) < train_window + 2:
            continue
        for i in range(train_window, len(x)):
            seg = x.iloc[i - train_window:i].values
            try:
                mod = ARIMA(seg, order=arima_order,
                            enforce_stationarity=False,
                            enforce_invertibility=False)
                res = mod.fit(method_kwargs={"warn_convergence": False})
                resid = float(res.resid[-1])
                sigma = _safe_sigma(res, fallback_window=min(20, train_window // 2))
                z = resid / max(sigma, 1e-9)
            except Exception as e:  # noqa: BLE001
                _FIRST_ERR.setdefault(col, f"{type(e).__name__}: {str(e)[:80]}")
                # fallback: z-score of latest return vs trailing std
                win = x.iloc[i - 20:i].values
                if win.std() < 1e-9:
                    z = 0.0
                else:
                    z = float((x.iloc[i] - win.mean()) / win.std())
            out.iat[i, out.columns.get_loc(col)] = z
    return cs_rank(out)
