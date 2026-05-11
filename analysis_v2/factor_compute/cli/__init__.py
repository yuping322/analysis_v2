"""Factor CLI — thin adapter for factor computation and evaluation.

All logic lives in factor_compute/ and evaluation/ layers.
This module only wires argparse arguments to execution-layer functions.
"""

from __future__ import annotations

from .adapter import register

__all__ = ["register"]
