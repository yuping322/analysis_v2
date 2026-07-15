"""Rebalance scheduling — re-export of selection.apply_rebalance_mask.

Kept as a separate module so future rebalance logic (e.g. signal-triggered
rebalance, drift-band rebalance) has a clear home without bloating
``selection.py``.
"""

from analysis_v2.strategies._runtime.selection import apply_rebalance_mask

__all__ = ["apply_rebalance_mask"]
