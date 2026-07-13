"""statistics.significance — 显著性主题包。

回答"这么多因子里几个是真的"：FDR 多重比较校正、DSR（Deflated Sharpe Ratio）
过拟合概率、评估阈值的唯一事实来源。
"""

from __future__ import annotations

from .dsr import compute_dsr, dsr_pass
from .fdr import FDRController
from .thresholds import (
    DEFAULT_POOLS,
    L0_IC_MIN,
    L0_IR_MIN,
    OOS_DIRECTION_CONSISTENCY,
    OOS_HL_MAX,
    OOS_HL_MIN,
    OOS_IC_IR_MIN,
    adjusted_ir_threshold,
    get_pool_thresholds,
)

__all__ = [
    "DEFAULT_POOLS",
    "L0_IC_MIN",
    "L0_IR_MIN",
    "OOS_DIRECTION_CONSISTENCY",
    "OOS_HL_MAX",
    "OOS_HL_MIN",
    "OOS_IC_IR_MIN",
    "FDRController",
    "adjusted_ir_threshold",
    "compute_dsr",
    "dsr_pass",
    "get_pool_thresholds",
]
