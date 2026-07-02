"""Platform primitives — pure-function building blocks."""

from analysis_v2.ml.platform.primitives.ma import ema, sma, wma
from analysis_v2.ml.platform.primitives.expression import (
    safe_eval_factor,
    safe_eval_series,
    safe_eval_wide,
)
from analysis_v2.ml.platform.primitives.percentile import (
    cross_sectional_rank,
    rolling_rank,
    rolling_zscore,
)
from analysis_v2.ml.platform.primitives.returns import (
    log_return,
    pct_change,
    rolling_volatility,
)
from analysis_v2.ml.platform.primitives.rolling_stats import (
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_std,
    rolling_sum,
)

__all__ = [
    "safe_eval_factor",
    "safe_eval_series",
    "safe_eval_wide",
    "cross_sectional_rank",
    "ema",
    "log_return",
    "pct_change",
    "rolling_max",
    "rolling_mean",
    "rolling_min",
    "rolling_rank",
    "rolling_std",
    "rolling_sum",
    "rolling_volatility",
    "rolling_zscore",
    "sma",
    "wma",
]
