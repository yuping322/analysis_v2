"""Deprecated shim — use analysis_v2.factors._panel_ctx instead."""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.factor_batch._panel_context is deprecated; "
    "use analysis_v2.factors._panel_ctx instead.",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.factors._panel_ctx import *  # noqa: E402, F403
from analysis_v2.factors._panel_ctx import _pd_factorize  # noqa: E402, F401
