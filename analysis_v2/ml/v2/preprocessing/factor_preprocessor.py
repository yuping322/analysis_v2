"""
Re-export shim for analysis_v2.ml.v2.preprocessing.factor_preprocessor.

All functionality has been migrated to analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor.
This shim re-exports the platform implementation for backward compatibility.

DEPRECATED - remove in next iteration.
"""

from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.ml.v2.preprocessing.factor_preprocessor is deprecated. Use analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor instead.",
    DeprecationWarning,  # 截止 2026-08 迭代删除
    stacklevel=3,
)

from analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor import (  # noqa: F401, F403
    add_temporal_features,
    impute_factors,
    neutralize_factors,
    standardize_factors,
    winsorize_cross_section,
)
