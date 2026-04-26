"""因子计算管道 — 统一的批量计算和后处理

将原本分散在 engine.py 和 query.py 中的批量计算与后处理逻辑合并为单一管道，
消除重复实现，确保截面处理行为一致。

架构分层:
    Layer 1: FactorPipeline      ← 编排计算和后处理
    Layer 2: FactorBase.compute  ← 时序计算（单股）
    Layer 3: DataSource          ← 数据获取

使用方式:
    pipeline = FactorPipeline()
    result = pipeline.run(
        factors=["ma_5", "rsi_14"],
        symbols=["000001.SZ", "000002.SZ"],
        end_date="2024-01-30",
        postprocess=[PostProcessStep("winsorize"), PostProcessStep("standardize")],
    )
    # result: {factor_name: DataFrame(index=Date, columns=Symbols)}

后处理标准流程:
    1. winsorize（去极值）
    2. neutralize（行业+市值中性化，size 因子自动跳过）
    3. standardize（标准化）
    4. rank（截面排名，可选）
"""

import logging
from typing import List, Optional, Dict, Any

import pandas as pd
import numpy as np

from .base import FactorRegistry, FactorBase
from .preprocess import (
    winsorize_cross_section,
    standardize_cross_section,
    neutralize_cross_section,
    cross_sectional_rank,
)

logger = logging.getLogger(__name__)

# Barra 风格因子中不做中性化的因子（它们本身就是中性化的自变量）
NEUTRALIZE_SKIP_FACTORS = {"size", "non_linear_size"}


class PostProcessStep:
    """后处理步骤定义"""

    def __init__(self, name: str, **kwargs):
        self.name = name
        self.kwargs = kwargs


class FactorPipeline:
    """
    因子计算管道

    职责:
    1. 批量计算因子（唯一批量计算入口）
    2. 统一后处理（winsorize / neutralize / standardize / rank）
    3. 中性化数据准备（行业、市值）

    中性化策略:
    - 自动对所有因子做行业+市值中性化
    - size 和 non_linear_size 因子跳过中性化（它们是中性化的自变量）
    - 中性化在 winsorize 之后、standardize 之前执行
    """

    def __init__(self, data_source=None):
        self.data_source = data_source
        if data_source is None:
            try:
                from ..data.abstract_data_source import DataSourceContext
                self.data_source = DataSourceContext.get_data_source()
            except RuntimeError:
                self.data_source = None

    def run(
        self,
        factors: List[str],
        symbols: List[str],
        end_date: Optional[str] = None,
        postprocess: Optional[List[PostProcessStep]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        执行完整的因子计算管道

        Args:
            factors: 因子名称列表
            symbols: 股票代码列表
            end_date: 结束日期
            postprocess: 后处理步骤列表（中性化自动执行，无需显式指定）

        Returns:
            {factor_name: DataFrame(index=Date, columns=Symbols)}
        """
        # 1. 批量计算因子（时序）
        results = self._compute_factors(factors, symbols, end_date)

        # 2. 应用后处理（截面）
        if postprocess:
            results = self._apply_postprocess(results, factors, postprocess)

        return results

    # ── 计算层 ──────────────────────────────────────────────────────

    def _compute_factors(
        self,
        factors: List[str],
        symbols: List[str],
        end_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """批量计算因子 — 唯一计算入口"""
        results = {}
        for name in factors:
            factor = FactorRegistry.get(name)
            if factor is None:
                raise ValueError(f"Unknown factor: {name}")
            results[name] = factor.compute_batch(symbols, end_date=end_date)
        return results

    # ── 后处理层 ────────────────────────────────────────────────────

    def _apply_postprocess(
        self,
        results: Dict[str, pd.DataFrame],
        factor_names: List[str],
        steps: List[PostProcessStep],
    ) -> Dict[str, pd.DataFrame]:
        """统一后处理 — 唯一后处理入口

        标准流程: winsorize → neutralize → standardize → rank
        中性化自动执行，无需在 steps 中显式指定。
        """
        # 准备中性化数据（行业、市值）
        industry_series, size_df = self._prepare_neutralize_data(results)

        processed = {}
        for name, df in results.items():
            temp_df = df.copy()

            for step in steps:
                if step.name == "winsorize":
                    temp_df = winsorize_cross_section(
                        temp_df, n=step.kwargs.get("scale", 3.0)
                    )
                elif step.name == "standardize":
                    method = step.kwargs.get("method", "zscore")
                    winsorize_first = step.kwargs.get("winsorize_first", True)
                    temp_df = standardize_cross_section(
                        temp_df, method=method, winsorize=winsorize_first
                    )
                elif step.name == "rank":
                    temp_df = cross_sectional_rank(temp_df)

            # 中性化：自动执行，跳过 size 相关因子
            if name not in NEUTRALIZE_SKIP_FACTORS and industry_series is not None and size_df is not None:
                temp_df = neutralize_cross_section(
                    temp_df, industry_series, size_df
                )

            processed[name] = temp_df

        return processed

    def _prepare_neutralize_data(
        self,
        results: Dict[str, pd.DataFrame],
    ) -> tuple:
        """准备中性化所需数据（行业、市值）"""
        # 从第一个 DataFrame 提取 symbols（假设所有因子 symbols 一致）
        first_df = next(iter(results.values()), None)
        if first_df is None or first_df.empty:
            return None, None

        symbols = list(first_df.columns)

        # 获取行业分类
        industry_series = None
        if self.data_source is not None:
            try:
                industry = self.data_source.get_industry_classification(symbols)
                if isinstance(industry, pd.DataFrame):
                    if "symbol" in industry.columns and "industry" in industry.columns:
                        industry_series = industry.set_index("symbol")["industry"]
                    else:
                        industry_series = industry.iloc[:, 0]
                    industry_series.index = industry_series.index.astype(str)
                else:
                    industry_series = industry
            except Exception as e:
                logger.warning("Failed to load industry classification: %s", e)

        # 获取市值数据
        size_df = None
        if self.data_source is not None:
            try:
                size_data = self.data_source.get_valuation_batch(symbols)
                if isinstance(size_data, dict):
                    size_matrix = {}
                    for s, df in size_data.items():
                        if not df.empty and "market_cap" in df.columns:
                            size_matrix[s] = df["market_cap"]
                    size_df = pd.DataFrame(size_matrix)
                elif isinstance(size_data, pd.DataFrame):
                    size_df = size_data
            except Exception as e:
                logger.warning("Failed to load market cap data: %s", e)

        return industry_series, size_df
