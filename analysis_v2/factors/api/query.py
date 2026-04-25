"""
因子查询构建器

提供链式调用风格的因子查询接口。
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any, Callable
import pandas as pd
import warnings

from ..base import FactorRegistry
from ..engine import FactorBatchEngine
from ..preprocess import Preprocessor
from .result import FactorResult


class PreprocessStep:
    """预处理步骤"""

    def __init__(self, name: str, **kwargs):
        self.name = name
        self.kwargs = kwargs


class QueryBuilder:
    """
    因子查询构建器

    使用链式调用构建因子查询，支持预处理和过滤。
    内部使用 FactorBatchEngine 进行批量计算以提升性能。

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
        self._securities: List[str] = []
        self._factors: List[str] = []
        self._start_date: Optional[str] = None
        self._end_date: Optional[str] = None
        self._count: Optional[int] = None
        self._preprocess_steps: List[PreprocessStep] = []
        self._force_update: bool = False
        self._use_batch_engine: bool = True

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
        self._preprocess_steps.append(PreprocessStep("winsorize", scale=scale, axis=axis))
        return self

    def standardize(self, method: str = "zscore") -> QueryBuilder:
        """
        标准化

        Args:
            method: 标准化方法，"zscore" 或 "minmax"

        Returns:
            self
        """
        self._preprocess_steps.append(PreprocessStep("standardize", method=method))
        return self

    def neutralize(self, by: List[str]) -> QueryBuilder:
        """
        中性化

        Args:
            by: 用于中性化的因子列表，如 ["market_cap"]

        Returns:
            self
        """
        self._preprocess_steps.append(PreprocessStep("neutralize", by=by))
        return self

    def filter_nan(self, threshold: float = 0.5) -> QueryBuilder:
        """
        过滤缺失值过多的证券

        Args:
            threshold: 缺失值比例阈值，超过此值的证券将被移除

        Returns:
            self
        """
        self._preprocess_steps.append(PreprocessStep("filter_nan", threshold=threshold))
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
            raise ValueError("No securities specified. Call .securities() first.")
        if not self._factors:
            raise ValueError("No factors specified. Call .factors() first.")

        # 去重
        securities = list(dict.fromkeys(self._securities))
        factors = list(dict.fromkeys(self._factors))

        # 计算因子
        data = self._compute_factors(securities, factors)

        # 应用预处理
        data = self._apply_preprocess(data)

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

    def _compute_factors(
        self,
        securities: List[str],
        factors: List[str],
    ) -> Dict[str, pd.DataFrame]:
        """
        计算因子值

        优先使用 FactorBatchEngine 进行批量计算，提升性能。

        Args:
            securities: 证券列表
            factors: 因子列表

        Returns:
            {因子名: DataFrame(index=日期, columns=证券)}
        """
        if self._use_batch_engine and len(securities) > 1:
            return self._compute_factors_batch(securities, factors)
        return self._compute_factors_sequential(securities, factors)

    def _compute_factors_batch(
        self,
        securities: List[str],
        factors: List[str],
    ) -> Dict[str, pd.DataFrame]:
        """使用 FactorBatchEngine 批量计算"""
        from ..engine import FactorBatchEngine
        from ...core.interface import DataSourceContext

        data_source = DataSourceContext.get_data_source()
        engine = FactorBatchEngine(data_source=data_source)

        is_neutralize = any(s.name == "neutralize" for s in self._preprocess_steps)
        is_rank = any(s.name == "rank" for s in self._preprocess_steps)
        is_standardize = any(s.name == "standardize" for s in self._preprocess_steps)

        return engine.compute(
            names=factors,
            symbols=securities,
            end_date=self._end_date,
            is_neutralize=is_neutralize,
            is_rank=is_rank,
            is_standardize=is_standardize,
        )

    def _compute_factors_sequential(
        self,
        securities: List[str],
        factors: List[str],
    ) -> Dict[str, pd.DataFrame]:
        """逐证券计算（兼容单股票场景）"""
        from ...core.interface import DataSourceContext

        data_source = DataSourceContext.get_data_source()
        trading_calendar = data_source.get_trading_calendar(
            start_date=self._start_date,
            end_date=self._end_date,
        )

        if self._count is not None and len(trading_calendar) > self._count:
            trading_calendar = trading_calendar[-self._count:]

        dates = [d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
                 for d in trading_calendar]

        result: Dict[str, pd.DataFrame] = {}

        for factor_name in factors:
            factor = FactorRegistry.get(factor_name)
            if factor is None:
                warnings.warn(f"Factor '{factor_name}' not registered, skipping")
                result[factor_name] = pd.DataFrame(index=dates, columns=securities, dtype=float)
                continue

            factor_df = pd.DataFrame(index=dates, columns=securities, dtype=float)

            for symbol in securities:
                try:
                    calc_result = factor.compute(
                        symbol=symbol,
                        end_date=self._end_date,
                        count=self._count,
                    )

                    if isinstance(calc_result, (int, float)):
                        factor_df.loc[:, symbol] = calc_result
                    elif isinstance(calc_result, pd.Series):
                        for d in dates:
                            d_ts = pd.Timestamp(d)
                            if d_ts in calc_result.index:
                                factor_df.loc[d, symbol] = calc_result.loc[d_ts]
                            elif d in calc_result.index:
                                factor_df.loc[d, symbol] = calc_result.loc[d]
                    elif isinstance(calc_result, pd.DataFrame):
                        col = calc_result.columns[0] if len(calc_result.columns) >= 1 else None
                        for d in dates:
                            d_ts = pd.Timestamp(d)
                            if d_ts in calc_result.index:
                                factor_df.loc[d, symbol] = calc_result.loc[d_ts, col] if col else None
                            elif d in calc_result.index:
                                factor_df.loc[d, symbol] = calc_result.loc[d, col] if col else None
                except Exception as e:
                    warnings.warn(f"Failed to compute factor '{factor_name}' for {symbol}: {e}")

            result[factor_name] = factor_df

        return result

    def _apply_preprocess(
        self,
        data: Dict[str, pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        """
        应用预处理步骤

        Args:
            data: 因子数据

        Returns:
            预处理后的因子数据
        """
        result = data.copy()

        for step in self._preprocess_steps:
            if step.name == "winsorize":
                result = {
                    k: Preprocessor.winsorize_cs(v, n=step.kwargs.get("scale", 3.0))
                    for k, v in result.items()
                }
            elif step.name == "standardize":
                method = step.kwargs.get("method", "zscore")
                result = {
                    k: Preprocessor.standardize_cs(v, method=method)
                    for k, v in result.items()
                }
            elif step.name == "neutralize":
                by = step.kwargs.get("by", [])
                if by:
                    neutralize_factors = {k: v for k, v in result.items() if k in by}
                    if neutralize_factors:
                        result = neutralize(result, neutralize_factors=list(neutralize_factors.values()))
            elif step.name == "filter_nan":
                threshold = step.kwargs.get("threshold", 0.5)
                result = self._filter_nan(result, threshold)

        return result

    def _filter_nan(
        self,
        data: Dict[str, pd.DataFrame],
        threshold: float,
    ) -> Dict[str, pd.DataFrame]:
        """
        过滤缺失值过多的证券

        Args:
            data: 因子数据
            threshold: 缺失值比例阈值

        Returns:
            过滤后的因子数据
        """
        if not data:
            return data

        first_df = next(iter(data.values()))
        valid_securities = []

        for security in first_df.columns:
            max_nan_ratio = 0.0
            for df in data.values():
                if security in df.columns:
                    nan_ratio = df[security].isna().mean()
                    max_nan_ratio = max(max_nan_ratio, nan_ratio)

            if max_nan_ratio <= threshold:
                valid_securities.append(security)

        return {
            k: df[valid_securities] if not df.empty else df
            for k, df in data.items()
        }
