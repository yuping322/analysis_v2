"""
Single source of truth for all evaluation thresholds.

Pool-aware IR threshold scales as ~1/sqrt(n) to account for IC noise.
"""

from __future__ import annotations

import math

L0_IC_MIN = 0.02
L0_IR_MIN = 0.3
OOS_HL_MIN = 10
OOS_HL_MAX = 365
OOS_IC_IR_MIN = 0.15
OOS_DIRECTION_CONSISTENCY = 0.75

_POOL_AWARE_THRESHOLD_POOLS: set[str] = {"small_scale", "test", "smoke"}

DEFAULT_POOLS: list[str] = ["csi500", "csi1000", "csi2000", "hs300", "sz50"]
TEST_POOLS: list[str] = ["small_scale", "test", "smoke"]

# Reference stock count for the base IR threshold (csi500 ~ 500 stocks)
_REF_N_STOCKS = 500


def adjusted_ir_threshold(n_stocks: int, base: float = L0_IR_MIN) -> float:
    """Scale IR threshold by sqrt(n_stocks / _REF_N_STOCKS).

    IC noise scales as 1/sqrt(n), so the minimum detectable IR is
    approximately proportional to 1/sqrt(n).  A pool with 50 stocks
    needs ~sqrt(500/50) = ~3.16x higher IR to reach the same
    statistical significance as a 500-stock pool.
    """
    if n_stocks <= 0:
        return base
    ratio = math.sqrt(_REF_N_STOCKS / n_stocks)
    return base * ratio


def get_pool_thresholds(pool_name: str) -> dict:
    """Return a dict of adjusted thresholds for *pool_name*.

    Test pools (small_scale / test / smoke) use the base constants
    directly; production pools scale the IR threshold by pool size.
    """
    n_stocks = _pool_size(pool_name)
    if pool_name in _POOL_AWARE_THRESHOLD_POOLS:
        return {
            "ic_min": L0_IC_MIN,
            "ir_min": L0_IR_MIN,
            "oos_hl_min": OOS_HL_MIN,
            "oos_hl_max": OOS_HL_MAX,
            "oos_ic_ir_min": OOS_IC_IR_MIN,
            "oos_direction_consistency": OOS_DIRECTION_CONSISTENCY,
        }
    return {
        "ic_min": L0_IC_MIN,
        "ir_min": adjusted_ir_threshold(n_stocks),
        "oos_hl_min": OOS_HL_MIN,
        "oos_hl_max": OOS_HL_MAX,
        "oos_ic_ir_min": OOS_IC_IR_MIN,
        "oos_direction_consistency": OOS_DIRECTION_CONSISTENCY,
    }


def _pool_size(pool_name: str) -> int:
    """Best-known stock count for common pools.  Falls back to _REF_N_STOCKS."""
    sizes = {
        "sz50": 50,
        "hs300": 300,
        "csi500": 500,
        "csi1000": 1000,
        "csi2000": 2000,
        "small_scale": 50,
        "test": 50,
        "smoke": 50,
    }
    return sizes.get(pool_name, _REF_N_STOCKS)
