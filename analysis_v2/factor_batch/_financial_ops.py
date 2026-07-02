"""Deprecated shim — use analysis_v2.indicators.kernels.financial_ops instead."""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.factor_batch._financial_ops is deprecated; "
    "use analysis_v2.indicators.kernels.financial_ops instead.",
    DeprecationWarning, stacklevel=2,
)

from analysis_v2.indicators.kernels.financial_ops import *  # noqa: F403
