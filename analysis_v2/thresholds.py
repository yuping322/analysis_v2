"""Deprecated shim — use analysis_v2.evaluation.thresholds instead."""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.thresholds is deprecated; "
    "use analysis_v2.evaluation.thresholds instead.",
    DeprecationWarning, stacklevel=2,
)

from analysis_v2.evaluation.statistics.thresholds import *  # noqa: F403
