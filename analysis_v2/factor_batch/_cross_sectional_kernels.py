"""Deprecated shim — use analysis_v2.indicators.kernels.cross_sectional instead."""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.factor_batch._cross_sectional_kernels is deprecated; "
    "use analysis_v2.indicators.kernels.cross_sectional instead.",
    DeprecationWarning, stacklevel=2,
)

from analysis_v2.indicators.kernels.cross_sectional import *  # noqa: F403
