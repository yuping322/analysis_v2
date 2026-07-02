"""Deprecated shim — use analysis_v2.indicators.kernels.group_rolling instead."""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.factor_batch._group_rolling is deprecated; "
    "use analysis_v2.indicators.kernels.group_rolling instead.",
    DeprecationWarning, stacklevel=2,
)

from analysis_v2.indicators.kernels.group_rolling import *  # noqa: F403
