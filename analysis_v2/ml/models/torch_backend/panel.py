"""(date x symbol) 因子面板组 -> (N, lookback, n_factors) 序列张量。

这一层不依赖 torch（纯 numpy/pandas），未装 torch 的环境也能正常使用
（可复用于任何序列模型，不限于本包的 GRU 骨架）。

**防前视是本模块唯一的正确性要求**：标签日为 ``d`` 的样本，只允许使用
半开区间 ``[d - lookback + 1, d]``（闭区间，含 d 本身）内的因子数据，
绝不允许触碰 ``d`` 之后的任何行。见
``tests/ml/torch_backend/test_panel_to_sequence.py`` 的跳变测试。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def panel_to_sequence(
    factor_panels: dict[str, pd.DataFrame],
    lookback: int,
) -> tuple[np.ndarray, pd.MultiIndex]:
    """把若干 (date x symbol) 因子面板打包成序列模型输入张量。

    Args:
        factor_panels: ``{因子名: date x symbol DataFrame}``，至少一个
            因子。各面板的 (index, columns) 取交集对齐——调用方不需要
            预先对齐；因子顺序按 dict 的插入顺序（Python 3.7+ 保证），
            决定输出张量最后一维的排列，调用方需自行记录该顺序。
        lookback: 时间窗长度（含当天），必须 >= 1。

    Returns:
        ``(X, index)``：

        - ``X``: float64 数组，形状 ``(N, lookback, n_factors)``。
          ``X[k, -1, :]`` 是样本 k 标签日当天的因子值，``X[k, 0, :]``
          是 ``lookback - 1`` 天之前的因子值——只使用
          ``[标签日 - lookback + 1, 标签日]`` 闭区间内的数据，不含标签日
          之后任何信息。
        - ``index``: 长度 N 的 ``(date, symbol)`` MultiIndex，与 ``X``
          第 0 维一一对应；date 为外层（慢变化）、symbol 为内层，均按
          升序排列。

    Raises:
        ValueError: ``lookback < 1``、``factor_panels`` 为空、公共日期数
            少于 ``lookback``，或各面板之间没有公共 symbol。
    """
    if lookback < 1:
        msg = f"lookback must be >= 1, got {lookback}"
        raise ValueError(msg)
    if not factor_panels:
        msg = "factor_panels must not be empty"
        raise ValueError(msg)

    factor_names = list(factor_panels.keys())

    common_dates: set | None = None
    common_symbols: set | None = None
    for panel in factor_panels.values():
        panel_dates = set(panel.index)
        panel_symbols = set(panel.columns)
        common_dates = (
            panel_dates if common_dates is None else common_dates & panel_dates
        )
        common_symbols = (
            panel_symbols if common_symbols is None else common_symbols & panel_symbols
        )

    dates = sorted(common_dates) if common_dates else []
    symbols = sorted(common_symbols) if common_symbols else []

    if len(dates) < lookback:
        msg = (
            f"insufficient common dates for lookback={lookback}: "
            f"only {len(dates)} common dates across factor_panels"
        )
        raise ValueError(msg)
    if not symbols:
        msg = "no common symbols across factor_panels"
        raise ValueError(msg)

    # (n_dates, n_symbols, n_factors)，因子顺序沿最后一维，即 factor_names 顺序
    stacked = np.stack(
        [
            factor_panels[name]
            .reindex(index=dates, columns=symbols)
            .to_numpy(dtype=np.float64)
            for name in factor_names
        ],
        axis=-1,
    )

    n_symbols = stacked.shape[1]
    n_factors = stacked.shape[2]

    # window i (沿 axis=0, 即日期轴) 覆盖原始行 [i, i+lookback)，
    # 也就是 dates[i : i+lookback]——严格只用窗口内的历史数据，
    # 天然不含窗口结束日之后的信息。
    windows = np.lib.stride_tricks.sliding_window_view(
        stacked, window_shape=lookback, axis=0
    )  # shape: (n_dates - lookback + 1, n_symbols, n_factors, lookback)
    windows = np.ascontiguousarray(windows.transpose(0, 1, 3, 2))
    # shape 现在: (n_windows, n_symbols, lookback, n_factors)

    n_windows = windows.shape[0]
    label_dates = dates[lookback - 1 :]

    x = windows.reshape(n_windows * n_symbols, lookback, n_factors)

    index = pd.MultiIndex.from_product([label_dates, symbols], names=["date", "symbol"])

    return x, index
