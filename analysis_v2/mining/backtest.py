"""Factor expression evaluation — delegates to core.expr_eval."""

from __future__ import annotations

from analysis_v2.core.expr_eval import SAFE, safe_eval

__all__ = ["SAFE", "safe_eval"]
