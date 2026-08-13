"""
因子统一对外输出层 - 主入口

提供 FactorAPI 类作为因子查询的唯一入口。
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

from ...core.config import DEFAULT_COUNT
from ..base import FactorRegistry
from .query import QueryBuilder
from .result import FactorResult


class FactorAPI:
    def __init__(self, data_source=None):
        pass
    """
    因子统一对外输出层

    提供干净、整洁的 API 用于因子查询、预处理和输出。

    使用示例:
        from analysis_v2.factors import FactorAPI

        api = FactorAPI()

        # 直接查询
        result = api.get_factors(
            securities=["000001.XSHE", "000002.XSHE"],
            factors=["pe_ratio", "rsi_14"],
            start_date="2024-01-01",
            end_date="2024-06-30",
        )

        # 链式查询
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

    def get_factors(
        self,
        securities: list[str],
        factors: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        winsorize: bool = False,
        winsorize_scale: float = 3.0,
        standardize: bool = False,
        forward_fill: bool = False,
    ) -> FactorResult:
        """
        获取因子数据

        Args:
            securities: 证券列表
            factors: 因子列表
            start_date: 起始日期，格式 "YYYY-MM-DD"
            end_date: 结束日期，格式 "YYYY-MM-DD"
            count: 回溯交易日数量（与 start_date 二选一）
            winsorize: 是否去极值
            winsorize_scale: MAD 倍数
            standardize: 是否标准化
            forward_fill: 是否 forward-fill 非交易日

        Returns:
            FactorResult 结果对象
        """
        builder = self.query()
        if securities:
            builder.securities(*securities)
        builder.factors(*factors)

        if start_date and end_date:
            builder.date_range(start_date, end_date)
        elif count:
            builder.count(count)

        if winsorize:
            builder.winsorize(scale=winsorize_scale)
        if standardize:
            builder.standardize()
        if forward_fill:
            builder.forward_fill()

        return builder.run()

    def query(self) -> QueryBuilder:
        """
        创建查询构建器

        Returns:
            QueryBuilder 实例
        """
        return QueryBuilder(self)

    def list_factors(self, category: str | None = None) -> list[str]:
        """
        列出可用因子

        Args:
            category: 按类别筛选，如 "technical", "valuation"

        Returns:
            因子名称列表
        """
        return FactorRegistry.list_factors(category=category)

    def list_categories(self) -> list[str]:
        """
        列出所有因子类别

        Returns:
            类别名称列表
        """
        return FactorRegistry.list_categories()

    def get_factor_info(self, factor: str) -> dict[str, Any]:
        """
        获取因子元信息

        Args:
            factor: 因子名称或别名

        Returns:
            因子元信息，包括 name, category, description, detail, aliases

        Raises:
            KeyError: 因子不存在
        """
        factor_instance = FactorRegistry.get(factor)
        if factor_instance is None:
            raise KeyError(f"Factor '{factor}' not found")

        return {
            "name": factor_instance.name,
            "category": factor_instance.category,
            "description": factor_instance.description,
            "detail": getattr(factor_instance, "detail", "") or "",
            "aliases": factor_instance.aliases,
        }

    def get_all_factors(self) -> pd.DataFrame:
        """
        返回所有因子信息列表

        Returns:
            DataFrame，列：factor, factor_intro, factor_detail, category, category_intro
        """
        category_intro_map = {
            "technical": "技术因子",
            "valuation": "估值因子",
            "fundamental": "基本面因子",
            "financial": "财务因子",
            "growth": "成长因子",
            "quality": "质量因子",
            "barra": "Barra风险因子",
            "risk": "风险因子",
            "momentum": "动量因子",
            "volume": "量价因子",
            "advanced": "高级因子",
            "events": "事件与公司行为因子",
        }

        records = []
        for factor_name in FactorRegistry.list_factors():
            factor_instance = FactorRegistry.get(factor_name)
            if factor_instance is None:
                continue
            records.append(
                {
                    "factor": factor_name,
                    "factor_intro": factor_instance.description,
                    "factor_detail": getattr(factor_instance, "detail", "") or "",
                    "category": factor_instance.category,
                    "category_intro": category_intro_map.get(
                        factor_instance.category, factor_instance.category
                    ),
                }
            )

        return pd.DataFrame(records)

    def get_factor_kanban_values(
        self,
        date: str,
        factors: list[str] | None = None,
        count: int = DEFAULT_COUNT,
    ) -> pd.DataFrame:
        """
        因子看板列表数据

        返回指定日期所有（或指定）因子的因子值，用于在看板中展示。

        Args:
            date: 交易日期，格式 "YYYY-MM-DD"
            factors: 因子列表，默认所有因子
            count: 股票数量，默认100

        Returns:
            DataFrame，index=股票代码，columns=因子名
        """
        from analysis_v2.core.data_context import DataSourceContext

        data_source = DataSourceContext.get_data_source()

        stocks = data_source.get_index_components("000300.SH", date=date)
        if stocks is None or len(stocks) == 0:
            return pd.DataFrame()
        if len(stocks) > count:
            stocks = stocks[:count]

        if factors is None:
            factors = FactorRegistry.list_factors()

        result = pd.DataFrame(index=stocks, columns=factors, dtype=float)

        for factor_name in factors:
            factor_instance = FactorRegistry.get(factor_name)
            if factor_instance is None:
                continue
            for symbol in stocks:
                try:
                    calc_result = factor_instance.compute(
                        symbol=symbol,
                        end_date=date,
                        count=60,
                    )
                    if isinstance(calc_result, pd.Series) and not calc_result.empty:
                        result.loc[symbol, factor_name] = calc_result.iloc[-1]
                    elif isinstance(calc_result, (int, float)):
                        result.loc[symbol, factor_name] = calc_result
                except Exception as e:
                    logger.warning(
                        "get_factor_kanban_values: factor '%s' compute failed for %s: %s",
                        factor_name,
                        symbol,
                        e,
                    )
                    continue

        return result

    def get_factor_stats(
        self,
        factor: str,
        date: str | None = None,
        count: int = 20,
        periods: list[int] | None = None,
    ) -> pd.DataFrame:
        """
        因子分位数历史收益率

        计算因子分位数组合的历史收益率序列。

        Args:
            factor: 因子名称
            date: 截止日期，格式 "YYYY-MM-DD"
            count: 回溯交易日数量
            periods: 持有期列表，如 [1, 5, 10] 表示计算1日、5日、10日收益率

        Returns:
            DataFrame，index=日期，columns=分位数组合 (Q1, Q2, Q3, Q4, Q5)
        """
        from analysis_v2.core.data_context import DataSourceContext

        if periods is None:
            periods = [1, 5, 10]

        data_source = DataSourceContext.get_data_source()
        trading_calendar = data_source.get_trading_calendar(
            start_date=None,
            end_date=date,
        )
        if len(trading_calendar) > count:
            trading_calendar = trading_calendar[-count:]

        dates = [
            d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]
            for d in trading_calendar
        ]

        factor_instance = FactorRegistry.get(factor)
        if factor_instance is None:
            raise KeyError(f"Factor '{factor}' not found")

        stocks = data_source.get_index_components("000300.SH", date=date)
        if stocks is None or len(stocks) == 0:
            return pd.DataFrame()

        factor_values = {}
        returns = {}

        for period in periods:
            returns[period] = {}

        for symbol in stocks:
            try:
                calc_result = factor_instance.compute(
                    symbol=symbol,
                    end_date=date,
                    count=count + max(periods) + 50,
                )
                if isinstance(calc_result, pd.Series) and not calc_result.empty:
                    factor_values[symbol] = calc_result
                    prices = data_source.get_stock_daily(
                        symbol,
                        end_date=date,
                        count=count + max(periods) + 50,
                    )
                    if not prices.empty and "close" in prices.columns:
                        for period in periods:
                            if len(prices) > period:
                                ret = (
                                    prices["close"].iloc[-1]
                                    / prices["close"].iloc[-period - 1]
                                    - 1
                                )
                                returns[period][symbol] = ret
            except Exception as e:
                logger.warning("get_factor_stats: compute failed for %s: %s", symbol, e)
                continue

        result_frames = []
        for period in periods:
            valid_stocks = [
                s for s in stocks if s in factor_values and s in returns[period]
            ]
            if not valid_stocks:
                continue

            fv = pd.Series({s: factor_values[s].iloc[-1] for s in valid_stocks})
            ret = pd.Series(returns[period])

            fv_sorted = fv.sort_values()
            n = len(fv_sorted)
            q_size = n // 5

            q_data = {}
            for i in range(5):
                start_idx = i * q_size
                end_idx = start_idx + q_size if i < 4 else n
                q_stocks = fv_sorted.index[start_idx:end_idx]
                q_returns = ret[q_stocks].mean()
                q_data[f"Q{i + 1}"] = q_returns

            result_frames.append(pd.DataFrame(q_data, index=[period]))

        if not result_frames:
            return pd.DataFrame()

        return pd.concat(result_frames)
