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
    2. neutralize（行业+市值中性化，白名单控制，跳过 size 因子）
    3. standardize（标准化）
    4. rank（截面排名，可选）
    5. filter_nan（过滤缺失值过多的证券，可选）
"""

from __future__ import annotations

import logging

import pandas as pd

from .base import FactorRegistry
from .preprocess import (
    cross_sectional_rank,
    neutralize_cross_section,
    standardize_cross_section,
    winsorize_cross_section,
)

logger = logging.getLogger(__name__)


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
    - 使用白名单 NEUTRALIZE_ENABLED_FACTORS 控制需要中性化的因子
    - 白名单为空时，对所有因子做行业+市值中性化（跳过 size 相关因子）
    - 白名单非空时，仅对白名单中的因子做中性化（仍跳过 size 相关因子）
    - 中性化在 winsorize 之后、standardize 之前执行
    """

    def __init__(self, data_source=None):
        self.data_source = data_source
        if data_source is None:
            from ..data.abstract_data_source import DataSourceContext

            self.data_source = DataSourceContext.get_data_source()

    def run(
        self,
        factors: list[str],
        symbols: list[str],
        end_date: str | None = None,
        postprocess: list[PostProcessStep] | None = None,
        start_date: str | None = None,
        forward_fill: bool = False,
        exclude_categories: tuple[str, ...] = ("intraday",),
    ) -> dict[str, pd.DataFrame]:
        """
        执行完整的因子计算管道

        Args:
            factors: 因子名称列表
            symbols: 股票代码列表
            end_date: 结束日期
            postprocess: 后处理步骤列表（中性化自动执行，无需显式指定）
            start_date: 起始日期（用于中性化数据准备）
            forward_fill: 是否将结果 forward-fill 到交易日历，
                          确保非交易日的查询也有值
            exclude_categories: 排除的因子类别，默认跳过日内因子

        Returns:
            {factor_name: DataFrame(index=Date, columns=Symbols)}
        """
        # 0. 按类别过滤
        if exclude_categories:
            exc_set = set(exclude_categories)
            filtered = []
            for f in factors:
                try:
                    inst = FactorRegistry.get(f)
                    if inst.category not in exc_set:
                        filtered.append(f)
                except (ValueError, AttributeError):
                    filtered.append(f)
            factors = filtered

        # 1. 批量计算因子（时序）
        results = self._compute_factors(factors, symbols, end_date, start_date)

        # 2. 应用后处理（截面）
        if postprocess:
            results = self._apply_postprocess(results, factors, postprocess, start_date)

        # 3. forward-fill 到交易日历
        if forward_fill:
            results = self._apply_forward_fill(results, start_date, end_date)

        return results

    def _apply_forward_fill(
        self,
        results: dict[str, pd.DataFrame],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """对因子结果应用 forward-fill，确保非交易日也有值"""
        from ..core.utils import forward_fill_to_calendar

        if self.data_source is None:
            return results

        try:
            cal = self.data_source.get_trading_calendar(
                start_date=start_date, end_date=end_date
            )
        except Exception as e:
            logger.debug("_apply_forward_fill: calendar fetch failed: %s", e)
            cal = None

        if cal is None or len(cal) == 0:
            return results

        filled = {}
        for name, df in results.items():
            if df is not None and not df.empty:
                filled[name] = forward_fill_to_calendar(df, cal)
            else:
                filled[name] = df
        return filled

    # ── 计算层 ──────────────────────────────────────────────────────

    def _compute_factors(
        self,
        factors: list[str],
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """批量计算因子 — 唯一计算入口"""
        results = {}
        for name in factors:
            factor = FactorRegistry.get(name)
            if factor is None:
                raise ValueError(f"Unknown factor: {name}")
            if isinstance(factor, type):
                factor = factor()
            results[name] = factor.compute_batch(
                symbols, end_date=end_date, start_date=start_date
            )
        return results

    # ── 后处理层 ────────────────────────────────────────────────────

    def _apply_postprocess(
        self,
        results: dict[str, pd.DataFrame],
        factor_names: list[str],
        steps: list[PostProcessStep],
        start_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """统一后处理 — 唯一后处理入口

        标准流程: winsorize → neutralize → standardize → rank
        中性化自动执行，使用白名单 NEUTRALIZE_ENABLED_FACTORS 控制。
        白名单为空时对所有因子中性化（跳过 size 相关因子）。
        """
        # 准备中性化数据（行业、市值）
        industry_series, size_df = self._prepare_neutralize_data(results, start_date)

        processed = {}
        for name, df in results.items():
            temp_df = df.copy()

            for step in steps:
                if step.name == "winsorize":
                    temp_df = winsorize_cross_section(
                        temp_df, n=step.kwargs.get("scale", 3.0)
                    )
                elif step.name == "neutralize":
                    # 中性化：移动到 winsorize 之后、standardize 之前
                    if self._should_neutralize(name):
                        if industry_series is not None and size_df is not None:
                            temp_df = neutralize_cross_section(
                                temp_df, industry_series, size_df
                            )
                elif step.name == "standardize":
                    method = step.kwargs.get("method", "zscore")
                    winsorize_first = step.kwargs.get("winsorize_first", True)
                    temp_df = standardize_cross_section(
                        temp_df, method=method, winsorize=winsorize_first
                    )
                elif step.name == "rank":
                    temp_df = cross_sectional_rank(temp_df)

            processed[name] = temp_df

        # filter_nan: 全局操作，移除缺失值过多的证券
        for step in steps:
            if step.name == "filter_nan":
                threshold = step.kwargs.get("threshold", 0.5)
                processed = self._filter_nan(processed, threshold)
                break

        return processed

    def _should_neutralize(self, factor_name: str) -> bool:
        """判断因子是否需要中性化（白名单控制）"""
        from .industry import NEUTRALIZE_ENABLED_FACTORS, NEUTRALIZE_SKIP_FACTORS

        if factor_name in NEUTRALIZE_SKIP_FACTORS:
            return False
        if not NEUTRALIZE_ENABLED_FACTORS:
            return True
        return factor_name in NEUTRALIZE_ENABLED_FACTORS

    def _filter_nan(
        self,
        results: dict[str, pd.DataFrame],
        threshold: float = 0.5,
    ) -> dict[str, pd.DataFrame]:
        """过滤缺失值过多的证券"""
        if not results:
            return results

        first_df = next(iter(results.values()), None)
        if first_df is None or first_df.empty:
            return results

        valid_cols = []
        for col in first_df.columns:
            nan_ratios = []
            for df in results.values():
                if col in df.columns:
                    n_rows = len(df)
                    n_nans = df[col].isna().sum()
                    nan_ratios.append(n_nans / n_rows if n_rows > 0 else 1.0)
            if nan_ratios and max(nan_ratios) <= threshold:
                valid_cols.append(col)

        if not valid_cols:
            return results

        return {name: df[valid_cols] for name, df in results.items()}

    def _prepare_neutralize_data(
        self,
        results: dict[str, pd.DataFrame],
        start_date: str | None = None,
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
                size_data = self.data_source.get_valuation(symbols)
                if isinstance(size_data, dict):
                    size_matrix = {}
                    for s, df in size_data.items():
                        if not df.empty and "market_cap" in df.columns:
                            size_matrix[s] = df["market_cap"]
                    size_df = pd.DataFrame(size_matrix)
                elif isinstance(size_data, pd.DataFrame):
                    size_df = size_data

                # 使用 start_date 过滤市值数据
                if size_df is not None and start_date is not None:
                    size_df = size_df[size_df.index >= start_date]
            except Exception as e:
                logger.warning("Failed to load market cap data: %s", e)

        return industry_series, size_df
