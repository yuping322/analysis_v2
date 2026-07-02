"""Deprecated shim — use analysis_v2.factors._data_loaders instead."""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.factor_batch._data_loaders is deprecated; "
    "use analysis_v2.factors._data_loaders instead.",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.factors._data_loaders import *  # noqa: E402, F403
