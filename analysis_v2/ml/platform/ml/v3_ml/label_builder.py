"""天级标签构建：未来 N 日收益率标签，支持截面 rank 变换。"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_labels(
    df: pd.DataFrame,
    horizon: int = 1,
    label_type: str = "raw",  # "raw" | "rank" | "zscore" | "extreme"
    date_col: str = "trade_date",
    instrument_col: str = "instrument",
    close_col: str = "close",
    return_col: str | None = None,
    extreme_pct: float = 0.10,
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
        - "extreme"：极端样本训练 —— 只保留截面收益率 top/bottom extreme_pct 的样本，
          中间样本设为 NaN。经验证可平均提升 IC +0.027（见 scripts/research/verify_extreme_sample.py）
    date_col, instrument_col, close_col : str
        列名。
    return_col : str | None
        若已有未来收益列，直接使用（跳过计算）。
    extreme_pct : float
        极端样本比例，默认 0.10（保留 top 10% + bottom 10%）。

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
        out[label_col] = out.groupby(instrument_col)[close_col].transform(
            lambda s: s.shift(-horizon) / s - 1
        )
        logger.info("从 close 计算 %d 日未来收益标签", horizon)
    else:
        logger.warning("无法构建标签：缺少 close 列和 future_return_%dd 列", horizon)
        out[label_col] = np.nan
        return out

    # 标签变换
    if label_type == "rank":
        out[label_col] = out.groupby(date_col)[label_col].transform(
            lambda s: s.rank(pct=True) - 0.5
        )
    elif label_type == "zscore":
        out[label_col] = out.groupby(date_col)[label_col].transform(
            lambda s: (s - s.mean()) / (s.std() + 1e-8)
        )
    elif label_type == "extreme":
        out[label_col] = _extreme_sample_filter(out, date_col, label_col, extreme_pct)

    n_valid = out[label_col].notna().sum()
    logger.info(
        "标签构建完成：%s，非空=%d (%.1f%%)，label_type=%s",
        label_col,
        n_valid,
        100 * n_valid / len(out),
        label_type,
    )
    return out


def _extreme_sample_filter(
    df: pd.DataFrame,
    date_col: str,
    label_col: str,
    extreme_pct: float = 0.10,
) -> pd.Series:
    """极端样本过滤：每日期只保留收益率 top/bottom extreme_pct。

    经验证（见 verify_extreme_sample.py）：
      - 75% 因子-阈值组合 IC 提升
      - 平均 ΔIC +0.0273
      - 5% 阈值效果最强（平均 ΔIC +0.0451）
    """
    result = df[label_col].copy()

    def _filter_group(s: pd.Series) -> pd.Series:
        valid = s.dropna()
        if len(valid) < 10:
            return s
        threshold = int(max(1, len(valid) * extreme_pct))
        lower_bound = valid.nsmallest(threshold).max()
        upper_bound = valid.nlargest(threshold).min()
        return s.where((s <= lower_bound) | (s >= upper_bound))

    result = df.groupby(date_col)[label_col].transform(_filter_group)
    return result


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
