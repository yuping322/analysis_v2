"""Backward-compatibility shim for qlib_alpha (now split into qlib/ package).

The original 12,421-line monolith has been split into:
  qlib/_alpha_utils.py  — shared helper functions
  qlib/_alpha158.py     — Alpha101 factors
  qlib/_alpha191.py     — Alpha191 factors

This shim re-exports everything so existing imports continue to work.
"""

from .qlib import *  # noqa: F401, F403
