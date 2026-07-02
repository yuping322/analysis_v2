"""Expression evaluation — thin reference layer proxying alpha_lab's safe_eval.

This module re-exports ``safe_eval_factor``, ``safe_eval_series``, and
``safe_eval_wide`` from ``analysis_v2.ml.alpha_lab.evaluation.safe_eval``
so platform users can import expression evaluation from a single location
without depending on the alpha_lab package structure.

Usage::

    from analysis_v2.ml.platform.primitives import safe_eval_factor

    wide = safe_eval_factor("rank(roc(close, 20))", panel)
"""

from __future__ import annotations

from analysis_v2.ml.alpha_lab.evaluation.safe_eval import (
    safe_eval_factor,
    safe_eval_series,
    safe_eval_wide,
)

__all__ = [
    "safe_eval_factor",
    "safe_eval_series",
    "safe_eval_wide",
]
