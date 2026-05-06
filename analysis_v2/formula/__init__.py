"""DEPRECATED: This module has been merged into expression/.

All imports are available from analysis_v2.expression:
    from analysis_v2.expression import compile_formula, compute_formula, ...
"""
import warnings

warnings.warn(
    "analysis_v2.formula is deprecated, use analysis_v2.expression instead. "
    "formula/ has been merged into expression/.",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.expression.compiler import (
    compile_formula, validate_formula, get_available_functions,
)
from analysis_v2.expression.compute import compute_formula

__all__ = ["compile_formula", "validate_formula", "get_available_functions", "compute_formula"]
