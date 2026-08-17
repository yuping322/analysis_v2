"""
Local -> Cloud IC/IR calibration.

Provides linear calibration between local (paper-trade) IC estimates
and cloud (live-production) IC estimates, plus a prediction helper.

Default calibration parameters are hardcoded from an empirical fit
(2026-06-03, 19 csi1000 factors).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

# Default calibration dict produced by `calibrate_ic` on the empirical
# data set.  Updated when a new calibration run is available.
_DEFAULT_CALIBRATION: dict[str, Any] = {
    "slope": 0.72,
    "intercept": 0.008,
    "r2": 0.81,
    "n_samples": 19,
    "source": "empirical_2026-06-03_csi1000",
}


def calibrate_ic(local_ic: np.ndarray, cloud_ic: np.ndarray) -> dict[str, Any]:
    """OLS regression: cloud_ic = slope * local_ic + intercept.

    Returns
    -------
    dict with keys ``slope``, ``intercept``, ``r2``, ``n_samples``,
    ``p_value``.
    """
    local_ic = np.asarray(local_ic, dtype=np.float64)
    cloud_ic = np.asarray(cloud_ic, dtype=np.float64)
    if local_ic.ndim != 1 or cloud_ic.ndim != 1:
        msg = "local_ic and cloud_ic must be 1-D arrays"
        raise ValueError(msg)
    if len(local_ic) != len(cloud_ic):
        msg = "local_ic and cloud_ic must have the same length"
        raise ValueError(msg)
    n = len(local_ic)
    slope, intercept, r_value, p_value, _ = stats.linregress(local_ic, cloud_ic)
    return {
        "slope": slope,
        "intercept": intercept,
        "r2": r_value**2,
        "n_samples": n,
        "p_value": p_value,
    }


def calibrate_ir(local_ir: np.ndarray, cloud_ir: np.ndarray) -> dict[str, Any]:
    """Same interface as ``calibrate_ic`` but for IR values."""
    return calibrate_ic(local_ir, cloud_ir)


def cloud_pass_predicted(
    local_ic: float, local_ir: float, calibrator: dict[str, Any] | None = None
) -> tuple[bool, float]:
    """Predict whether the factor would pass cloud validation.

    Parameters
    ----------
    local_ic : float
        In-sample IC on local (paper-trade) data.
    local_ir : float
        In-sample IR on local data.
    calibrator : dict or None
        Dict with keys ``slope``, ``intercept``, ``r2``, etc.  Uses
        ``_DEFAULT_CALIBRATION`` when ``None``.

    Returns
    -------
    (passes, predicted_cloud_ic)
        ``passes`` is True when predicted_cloud_ic >= 0.02 AND
        scaled_ir >= 0.3 (using the calibration slope for IR).
    """
    c = calibrator if calibrator is not None else _DEFAULT_CALIBRATION
    predicted_ic = c["slope"] * local_ic + c["intercept"]
    predicted_ir = c["slope"] * local_ir + c["intercept"]
    passes = predicted_ic >= 0.02 and predicted_ir >= 0.3
    return passes, predicted_ic
