"""
.. module:: str_factor_feature
    :platform: Unix, Windows
    :synopsis: STR (Salience Theory) 凸显性因子特征构建。

.. moduleauthor:: analysis_v2

STR 因子（Salience Theory 凸显性理论）是行为金融学因子，
衡量股票近期收益率的"凸显性"（大涨幅 vs 大跌幅的可注意程度）。

**核心原理**
    STR = Σ(|r_i|^δ · sign(r_i)) / Σ(|r_i|^δ)

    STR > 0 表示正收益更凸显 → 过度反应 → 预期反转下跌
    STR < 0 表示负收益更凸显 → 过度反应 → 预期反转上涨

**已知结果**
    - window=5, δ=1: 均值 IC ≈ +0.356, IR ≈ 63.5
    - 窗口 3-10 天均有正向预测能力
    - 与其他因子相关性低，提供了独特的"行为金融"暴露

**在 ML Platform 中的用途**
    该模块是 ML pipeline 的**输入特征层**改进。
    与 ``registered_factor`` Component 的区别：
    - ``registered_factor("str_salience")``：加载预计算因子（alpha 信号）
    - ``STRFactorFeature``：从 ohlcv 在线计算，**标准化后** 作为 ML 特征

用法
----
>>> from analysis_v2.ml.primitives.str_factor_feature import STRFactorFeature
>>> str_feat = STRFactorFeature(window=5, delta=1.0)
>>> str_panel = str_feat.compute(ohlcv_panel)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class STRFactorFeature:
    """STR (Salience Theory) 凸显性因子特征构建。

    将 STR 作为 ML 训练输入特征（而非 alpha 信号），
    输出标准化后的特征 panel。

    Parameters
    ----------
    window : int
        STR 计算窗口（交易日数），默认 5。
    delta : float
        凸显性曲率参数，默认 1.0。
        δ=1：线性凸显（等比例权重）
        δ>1：极端收益更凸显
        δ<1：小幅收益更凸显
    normalize : bool
        是否对输出做截面 rank 标准化，默认 True。
    """

    def __init__(
        self,
        window: int = 5,
        delta: float = 1.0,
        normalize: bool = True,
    ):
        self.window = window
        self.delta = delta
        self.normalize = normalize

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """从 OHLCV panel 计算 STR 因子。

        Parameters
        ----------
        ohlcv : pd.DataFrame
            MultiIndex(date, symbol) × {close, ...} 的行情面板。
            必须包含 ``close`` 列（或其他收益率可计算的列）。

        Returns
        -------
        pd.DataFrame
            含 ``str_feature`` 列的面板，若 *normalize=True* 则值为截面 rank。
        """
        if "close" in ohlcv.columns:
            close = ohlcv["close"]
        elif isinstance(ohlcv.columns, pd.MultiIndex) or len(ohlcv.columns) > 0:
            close = ohlcv.iloc[:, 0]
        else:
            msg = "STRFactorFeature: cannot find close prices in ohlcv"
            raise ValueError(msg)

        logger.info(
            "STRFactorFeature: computing STR(window=%d, delta=%.1f)",
            self.window,
            self.delta,
        )

        if isinstance(close.index, pd.MultiIndex):
            str_val = self._compute_multiindex(close)
        else:
            str_val = self._compute_singleindex(close)

        result = str_val.to_frame("str_feature")

        if self.normalize:
            # 截面 rank 标准化
            if isinstance(result.index, pd.MultiIndex):
                date_level = result.index.names[0]
                result["str_feature"] = result.groupby(level=date_level)[
                    "str_feature"
                ].transform(lambda s: s.rank(pct=True) - 0.5)
            else:
                result["str_feature"] = result["str_feature"].rank(pct=True) - 0.5

        return result

    def _compute_multiindex(self, close: pd.Series) -> pd.Series:
        """MultiIndex(date, symbol) 分组的 STR 计算。"""
        ret = close.groupby(level="symbol").pct_change()
        abs_ret = ret.abs() ** self.delta
        sign_ret = ret.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))

        num = (
            (abs_ret * sign_ret)
            .groupby(level="symbol")
            .rolling(self.window, min_periods=max(2, self.window // 2))
            .sum()
            .droplevel("symbol")
            .sort_index()
        )
        den = (
            abs_ret.groupby(level="symbol")
            .rolling(self.window, min_periods=max(2, self.window // 2))
            .sum()
            .droplevel("symbol")
            .sort_index()
        )

        str_val = num / den.replace(0, np.nan)
        str_val.name = "str_feature"
        return str_val

    def _compute_singleindex(self, close: pd.Series) -> pd.Series:
        """单索引（日期索引）的 STR 计算。"""
        ret = close.pct_change()
        abs_ret = ret.abs() ** self.delta
        sign_ret = np.sign(ret)

        num = (
            (abs_ret * sign_ret)
            .rolling(self.window, min_periods=max(2, self.window // 2))
            .sum()
        )
        den = abs_ret.rolling(self.window, min_periods=max(2, self.window // 2)).sum()

        return num / den.replace(0, np.nan)


__all__ = ["STRFactorFeature"]
