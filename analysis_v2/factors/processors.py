"""
截面数据处理算子模块

统一使用 preprocess.py 中的函数，消除重复实现。
"""
from __future__ import annotations

import pandas as pd
import numpy as np
import logging
from .preprocess import (
    cross_sectional_rank,
    winsorize_cross_section,
    standardize_cross_section,
    neutralize_cross_section,
)

logger = logging.getLogger(__name__)


class CrossSectionalProcessor:
    """
    提供各种截面处理算子：排名、中性化、去极值、标准化等。
    所有操作均在 DataFrame (index=Date, columns=Symbols) 矩阵上进行。

    底层逻辑统一委托给 preprocess 模块。
    """

    @staticmethod
    def rank(df: pd.DataFrame) -> pd.DataFrame:
        """截面排名百分比化"""
        return cross_sectional_rank(df)

    @staticmethod
    def winsorize(df: pd.DataFrame, n: float = 3.0) -> pd.DataFrame:
        """
        截面去极值 (MAD 方法)

        Args:
            df: 因子矩阵
            n: 偏离倍数，默认 3
        """
        return winsorize_cross_section(df, n=n)

    @staticmethod
    def standardize(
        df: pd.DataFrame,
        method: str = "zscore",
        winsorize_first: bool = True,
    ) -> pd.DataFrame:
        """
        截面标准化 (Z-Score)

        Args:
            df: 因子矩阵
            method: 标准化方法
            winsorize_first: 是否先去极值
        """
        return standardize_cross_section(
            df, method=method, winsorize=winsorize_first
        )

    @staticmethod
    def neutralize(
        df: pd.DataFrame,
        industry_series: pd.Series,
        size_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        截面中性化

        Args:
            df: 因子矩阵
            industry_series: 行业分类序列
            size_df: 市值矩阵
        """
        return neutralize_cross_section(df, industry_series, size_df)
