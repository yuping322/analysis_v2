"""天级标签构建：未来 N 日收益率标签，支持截面 rank 变换。"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_labels(
    df: pd.DataFrame,
    horizon: int = 1,
    label_type: str = "raw",  # "raw" | "rank" | "zscore"
    date_col: str = "trade_date",
    instrument_col: str = "instrument",
    close_col: str = "close",
    return_col: str | None = None,
) -> pd.DataFrame:
    """构建未来 N 日收益率标签。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument / close 的日频数据。
    horizon : int
        预测期（交易日数），默认 1。
    label_type : str
        标签类型：
        - "raw"：原始未来收益率
        - "rank"：截面 rank 标准化（rank / N - 0.5）
        - "zscore"：截面 zscore 标准化
    date_col, instrument_col, close_col : str
        列名。
    return_col : str | None
        若已有未来收益列，直接使用（跳过计算）。

    返回
    ----
    pd.DataFrame
        新增 label 列的数据框。
    """
    out = df.copy()
    label_col = f"label_{horizon}d"

    # 若已有指定收益列，直接使用
    if return_col and return_col in out.columns:
        out[label_col] = out[return_col]
        logger.info("使用已有列 %s 作为标签", return_col)
    elif f"future_return_{horizon}d" in out.columns:
        out[label_col] = out[f"future_return_{horizon}d"]
        logger.info("使用已有列 future_return_%dd 作为标签", horizon)
    elif close_col in out.columns:
        out = out.sort_values([instrument_col, date_col])
        out[label_col] = (
            out.groupby(instrument_col)[close_col]
            .transform(lambda s: s.shift(-horizon) / s - 1)
        )
        logger.info("从 close 计算 %d 日未来收益标签", horizon)
    else:
        logger.warning("无法构建标签：缺少 close 列和 future_return_%dd 列", horizon)
        out[label_col] = np.nan
        return out

    # 标签变换
    if label_type == "rank":
        out[label_col] = (
            out.groupby(date_col)[label_col]
            .transform(lambda s: s.rank(pct=True) - 0.5)
        )
    elif label_type == "zscore":
        out[label_col] = (
            out.groupby(date_col)[label_col]
            .transform(lambda s: (s - s.mean()) / (s.std() + 1e-8))
        )

    n_valid = out[label_col].notna().sum()
    logger.info("标签构建完成：%s，非空=%d (%.1f%%)", label_col, n_valid, 100 * n_valid / len(out))
    return out


def build_multi_horizon_labels(
    df: pd.DataFrame,
    horizons: list[int] | None = None,
    label_type: str = "rank",
) -> pd.DataFrame:
    """构建多期标签。"""
    if horizons is None:
        horizons = [1, 5, 10]
    out = df.copy()
    for h in horizons:
        out = build_labels(out, horizon=h, label_type=label_type)
    return out
