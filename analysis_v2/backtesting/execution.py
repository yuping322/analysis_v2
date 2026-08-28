from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis_v2.indicators.price_limit import check_price_limit, identify_stock_type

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
    return ratio.fillna(True) <= max_participation


@dataclass
class ExecutionConfig:
    price_limit_check: bool = True
    volume_check: bool = True
    max_adv_participation: float = 0.05


def apply_tradability_mask(
    weights: pd.DataFrame,
    prev_weights: pd.DataFrame,
    status_panel: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """在权重进入 ``execute_weights`` 之前冻结不可交易的仓位（T7 §3.3）。

    独立的前置步骤，不塞进 ``execute_weights`` 内部：执行核心只做
    权重×收益-成本的会计，可交易性是组合构建阶段的约束，不是会计规则。这与
    T4 优化器的停牌冻结约束是同一件事在两个层面的体现——那边是事前约束，
    这里是事后兜底。涨跌停判定复用 ``indicators/price_limit.py`` 已有的
    ``check_price_limit`` / ``identify_stock_type``（与 ``evaluation/pool_filters.py``
    协议 A1.1 同一实现）。

    Args:
        weights: date x symbol 目标权重（``Strategy.generate()`` 的输出）。
        prev_weights: date x symbol 的"前一日权重"参照序列（通常是
            ``weights.shift(1).fillna(0.0)``），调用方显式传入以便第一行也有
            明确的冻结基准（例如衔接上一次调仓的实际持仓）。
        status_panel: 至少含 ``"close"``（date x symbol 收盘价，用于判定
            涨跌停）；可选 ``"suspended"``（同形状布尔 DataFrame，
            True=当日停牌）——缺失时按 ``close`` 是否为 NaN 推断停牌。

    Returns:
        掩码后的权重矩阵，index/columns 与 ``weights`` 对齐：
        - 涨停（无法买入）：权重不高于 ``prev_weights``（可以减仓，不能加仓/新建）
        - 跌停（无法卖出）：权重不低于 ``prev_weights``（可以加仓，不能减仓/清仓）
        - 停牌：权重冻结在 ``prev_weights``
    """
    idx = weights.index
    cols = weights.columns
    close = status_panel["close"].reindex(index=idx, columns=cols)
    suspended_input = status_panel.get("suspended")
    if suspended_input is not None:
        suspended = (
            suspended_input.reindex(index=idx, columns=cols).fillna(False).astype(bool)
        )
    else:
        suspended = close.isna()

    prev_w = prev_weights.reindex(index=idx, columns=cols).fillna(0.0)
    w = weights.reindex(columns=cols).fillna(0.0)
    prev_close = close.shift(1)
    limit_pcts = identify_stock_type([str(c) for c in cols])

    masked = w.copy()
    for date in idx:
        limit_up, limit_down = check_price_limit(
            close.loc[date], prev_close.loc[date], limit_pcts
        )
        row = w.loc[date].to_numpy(dtype=float)
        prev_row = prev_w.loc[date].to_numpy(dtype=float)
        up_mask = limit_up.reindex(cols).fillna(False).to_numpy(dtype=bool)
        down_mask = limit_down.reindex(cols).fillna(False).to_numpy(dtype=bool)
        susp_mask = suspended.loc[date].reindex(cols).fillna(False).to_numpy(dtype=bool)

        row = np.where(up_mask, np.minimum(row, prev_row), row)
        row = np.where(down_mask, np.maximum(row, prev_row), row)
        row = np.where(susp_mask, prev_row, row)
        masked.loc[date] = row
    return masked
