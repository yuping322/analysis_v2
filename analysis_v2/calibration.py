"""Deprecated shim — use analysis_v2.evaluation.calibration instead."""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.calibration is deprecated; "
    "use analysis_v2.evaluation.calibration instead.",
    DeprecationWarning, stacklevel=2,
)

from analysis_v2.evaluation.statistics.calibration import *  # noqa: F403
