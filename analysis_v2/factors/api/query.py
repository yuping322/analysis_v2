"""
因子查询构建器

提供链式调用风格的因子查询接口。
"""

from __future__ import annotations

from typing import Any

from ..base import FactorRegistry
from ..pipeline import FactorPipeline, PostProcessStep
from .result import FactorResult


class QueryBuilder:
    """
    因子查询构建器

    使用链式调用构建因子查询，支持预处理和过滤。
    内部使用 FactorPipeline 进行批量计算和后处理。

    使用示例:
        result = (
            api.query()
            .securities("000001.XSHE", "000002.XSHE")
            .factors("pe_ratio", "rsi_14")
            .date_range("2024-01-01", "2024-06-30")
            .winsorize()
            .standardize()
            .run()
        )
    """

    def __init__(self, api: Any):
        """
        Args:
            api: FactorAPI 实例
        """
        self._api = api
        self._securities: list[str] = []
        self._factors: list[str] = []
        self._start_date: str | None = None
        self._end_date: str | None = None
        self._count: int | None = None
        self._preprocess_steps: list[PostProcessStep] = []
        self._force_update: bool = False
        self._forward_fill: bool = False

    def securities(self, *codes: str) -> QueryBuilder:
        """
        设置证券列表

        Args:
            *codes: 证券代码，如 "000001.XSHE", "000002.XSHE"

        Returns:
            self
        """
        self._securities.extend(codes)
        return self

    def factors(self, *names: str) -> QueryBuilder:
        """
        设置因子列表

        Args:
            *names: 因子名称，如 "pe_ratio", "rsi_14"

        Returns:
            self
        """
        self._factors.extend(names)
        return self

    def factors_by_category(self, category: str) -> QueryBuilder:
        """
        按类别添加因子

        Args:
            category: 因子类别，如 "technical", "valuation"

        Returns:
            self
        """
        category_factors = FactorRegistry.list_factors(category=category)
        self._factors.extend(category_factors)
        return self

    def date_range(self, start: str, end: str) -> QueryBuilder:
        """
        设置日期范围

        Args:
            start: 起始日期，格式 "YYYY-MM-DD"
            end: 结束日期，格式 "YYYY-MM-DD"

        Returns:
            self
        """
        self._start_date = start
        self._end_date = end
        return self

    def count(self, n: int) -> QueryBuilder:
        """
        设置回溯交易日数量

        Args:
            n: 交易日数量

        Returns:
            self
        """
        self._count = n
        return self

    def force_update(self, flag: bool = True) -> QueryBuilder:
        """
        设置是否强制更新（忽略缓存）

        Args:
            flag: 是否强制更新

        Returns:
            self
        """
        self._force_update = flag
        return self

    # --- 预处理链 ---

    def winsorize(self, scale: float = 3.0, axis: int = 0) -> QueryBuilder:
        """
        MAD 去极值

        Args:
            scale: MAD 倍数，默认 3.0
            axis: 处理方向，0=按列（每个因子独立），1=按行

        Returns:
            self
        """
        self._preprocess_steps.append(
            PostProcessStep("winsorize", scale=scale, axis=axis)
        )
        return self

    def standardize(self, method: str = "zscore") -> QueryBuilder:
        """
        标准化

        Args:
            method: 标准化方法，"zscore" 或 "minmax"

        Returns:
            self
        """
        self._preprocess_steps.append(PostProcessStep("standardize", method=method))
        return self

    def filter_nan(self, threshold: float = 0.5) -> QueryBuilder:
        """
        过滤缺失值过多的证券

        Args:
            threshold: 缺失值比例阈值，超过此值的证券将被移除

        Returns:
            self
        """
        self._preprocess_steps.append(
            PostProcessStep("filter_nan", threshold=threshold)
        )
        return self

    def forward_fill(self) -> QueryBuilder:
        """
        启用 forward-fill，非交易日使用上一交易日值填充。

        Returns:
            self
        """
        self._forward_fill = True
        return self

    # --- 执行 ---

    def run(self) -> FactorResult:
        """
        执行查询

        Returns:
            FactorResult 结果对象

        Raises:
            ValueError: 证券列表或因子列表为空
        """
        if not self._securities:
            msg = "No securities specified. Call .securities() first."
            raise ValueError(msg)
        if not self._factors:
            msg = "No factors specified. Call .factors() first."
            raise ValueError(msg)

        # 去重
        securities = list(dict.fromkeys(self._securities))
        factors = list(dict.fromkeys(self._factors))

        # 使用 FactorPipeline 统一计算和后处理
        pipeline = FactorPipeline()
        data = pipeline.run(
            factors=factors,
            symbols=securities,
            end_date=self._end_date,
            postprocess=self._preprocess_steps or None,
            start_date=self._start_date,
            forward_fill=self._forward_fill,
        )

        # 构建结果
        dates = list(data[factors[0]].index) if factors else []

        return FactorResult(
            data=data,
            securities=securities,
            factors=factors,
            dates=dates,
            metadata={
                "preprocess_steps": [s.name for s in self._preprocess_steps],
            },
        )
