from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 涨跌停判定（4 个板块阈值常量 + identify_stock_type + check_price_limit）
# 2026-08-15 下沉到 `indicators/price_limit.py`。评估侧 `evaluation/pool_filters.py`
# 按协议 A1.1 要复用同一实现，留在 Layer 2 就逼着评估层反向 import 回测层
# （tach 判违规，代码里当时是靠函数体内延迟 import 遮掩的）。那段代码只依赖
# numpy/pandas、没有任何回测语义，放 Layer 1 两边都能正大光明地依赖。

def check_volume_feasibility(
    trade_value: pd.Series,
    adv: pd.Series,
    max_participation: float = 0.05,
) -> pd.Series:
    if adv.empty:
        result = pd.Series(index=trade_value.index, dtype=bool)
        result[:] = True
        return result
    ratio = trade_value / adv.replace(0, np.nan)
    return ratio.fillna(True) <= max_participation  # noqa: FBT003


@dataclass
class ExecutionConfig:
    price_limit_check: bool = True
    volume_check: bool = True
    max_adv_participation: float = 0.05
