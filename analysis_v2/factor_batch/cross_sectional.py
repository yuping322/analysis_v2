"""Deprecated shim — use analysis_v2.factors.cross_sectional_transforms instead."""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.factor_batch.cross_sectional is deprecated; "
    "use analysis_v2.factors.cross_sectional_transforms instead.",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.factors.cross_sectional_transforms import *  # noqa: E402, F403
from analysis_v2.factors.cross_sectional_transforms import (  # noqa: E402, F401
    CROSS_SECTIONAL_REGISTRY,
)
