"""
.. module:: extreme_label_builder
    :platform: Unix, Windows
    :synopsis: 极端样本训练标签构建器。

.. moduleauthor:: analysis_v2

该模块在 ML 训练标签层做改进——只保留截面收益率最极端（top/bottom pct）
的样本，过滤掉中间段噪声样本。经验证可提升 ML 模型 IC +0.027 均值。

核心用途
--------
- 训练 ML 时忽略"平稳期"样本，只学"转折点"模式
- 75% 因子-阈值组合 IC 提升
- 5% 阈值效果最强（平均 ΔIC +0.0451）

用法
----
>>> from analysis_v2.ml.primitives.extreme_label_builder import ExtremeLabelBuilder
>>> builder = ExtremeLabelBuilder(extreme_pct=0.10, label_type="raw")
>>> labels = builder.build(df)  # 返回带 label 列的 DataFrame

参考
----
- `analysis_v2.ml.platform.ml.v3_ml.label_builder.build_labels` (label_type="extreme")
- `scripts/research/verify_extreme_sample.py`
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ExtremeLabelBuilder:
    """极端样本训练标签构建器。

    在 ML 训练阶段，只保留截面未来收益率 top/bottom ``extreme_pct``
    的样本作为有效训练数据。中间样本权重设为 0（或自定义降权比例）。

    Parameters
    ----------
    extreme_pct : float
        每期保留的极端样本比例。如 ``0.10`` = 保留 top 10% + bottom 10%，
        合计 20% 样本。默认 0.10。
    horizon : int
        未来收益率预测期（交易日数），默认 1。
    label_type : str
        标签变换方式，默认 "raw"。
        - ``"raw"``：原始未来收益率
        - ``"rank"``：截面 rank 标准化
        - ``"zscore"``：截面 zscore 标准化
    weight_middle : float
        中间样本的权重值（0 = 完全过滤，>0 = 降权保留），默认 0.0。
    """

    def __init__(
        self,
        extreme_pct: float = 0.10,
        horizon: int = 1,
        label_type: str = "raw",
        weight_middle: float = 0.0,
    ):
        self.extreme_pct = extreme_pct
        self.horizon = horizon
        self.label_type = label_type
        self.weight_middle = weight_middle

    def build(
        self,
        df: pd.DataFrame,
        close_col: str = "close",
        date_col: str = "trade_date",
        instrument_col: str = "instrument",
    ) -> pd.DataFrame:
        """构建极端样本标签。

        Parameters
        ----------
        df : pd.DataFrame
            含 ``close``（或 ``trade_date``, ``instrument``）的日频面板数据。
        close_col : str
            收盘价列名（默认 "close"）。
        date_col : str
            日期列名（默认 "trade_date"）。
        instrument_col : str
            证券代码列名（默认 "instrument"）。

        Returns
        -------
        pd.DataFrame
            含 ``label``、``label_rank``、``sample_weight`` 列的数据框。
        """
        from analysis_v2.ml.contracts import LabelSpec
        from analysis_v2.ml.labels import build_forward_labels

        label_col = f"label_{self.horizon}d"
        if date_col not in df or instrument_col not in df or close_col not in df:
            msg = "df must contain date, instrument, and close columns"
            raise ValueError(msg)
        close = df.pivot(index=date_col, columns=instrument_col, values=close_col)
        raw, _, _ = build_forward_labels(
            close,
            LabelSpec(
                horizon=self.horizon,
                execution_delay=0,
                transform="raw",
                clip_quantiles=None,
            ),
        )
        df_out = df.copy()
        df_out[label_col] = [
            raw.at[d, s] if d in raw.index and s in raw.columns else np.nan
            for d, s in zip(df_out[date_col], df_out[instrument_col], strict=False)
        ]
        if self.label_type == "rank":
            df_out[label_col] = df_out.groupby(date_col)[label_col].rank(pct=True)
        elif self.label_type == "zscore":
            grouped = df_out.groupby(date_col)[label_col]
            df_out[label_col] = (
                df_out[label_col] - grouped.transform("mean")
            ) / grouped.transform("std")

        # 构建样本权重：极端样本 weight=1，中间样本 weight=middle_weight
        df_out["sample_weight"] = self._compute_weights(df_out, label_col, date_col)

        # 如果 label_type="extreme"，对标签再做 rank 变换
        if self.label_type == "extreme":
            if label_col in df_out.columns:
                df_out[f"{label_col}_raw"] = df_out[label_col]
                df_out[label_col] = df_out.groupby(date_col)[label_col].transform(
                    lambda s: s.rank(pct=True) - 0.5
                )

        n_extreme = (df_out["sample_weight"] > 0).sum()
        n_total = len(df_out)
        logger.info(
            "ExtremeLabelBuilder: kept %d/%d extreme samples (%.1f%%), middle_weight=%.2f",
            n_extreme,
            n_total,
            100 * n_extreme / max(n_total, 1),
            self.weight_middle,
        )

        return df_out

    def _compute_weights(
        self,
        df: pd.DataFrame,
        label_col: str,
        date_col: str,
    ) -> pd.Series:
        """按日期截面计算样本权重（极端=1, 中间=weight_middle）。"""
        weights = pd.Series(0.0, index=df.index)

        for _date, group in df.groupby(date_col):
            lbl = group[label_col].dropna()
            if len(lbl) < 10:
                weights.loc[lbl.index] = 1.0
                continue

            n_extreme = max(1, int(len(lbl) * self.extreme_pct))
            lower = lbl.nsmallest(n_extreme)
            upper = lbl.nlargest(n_extreme)
            extreme_idx = pd.concat([lower, upper]).index

            date_idx = group.index
            is_extreme = date_idx.isin(extreme_idx)
            weights.loc[date_idx] = np.where(
                is_extreme,
                1.0,
                self.weight_middle,
            )

        return weights


__all__ = ["ExtremeLabelBuilder"]
