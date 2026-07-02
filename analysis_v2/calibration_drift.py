"""Deprecated shim — use analysis_v2.evaluation.calibration_drift instead."""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.calibration_drift is deprecated; "
    "use analysis_v2.evaluation.calibration_drift instead.",
    DeprecationWarning, stacklevel=2,
)

from analysis_v2.evaluation.statistics.calibration_drift import *  # noqa: F403
