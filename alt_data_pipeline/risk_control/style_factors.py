"""
风格因子库补全模块

提供风格因子的标准化计算方法，包括：
- Size (log market cap)
- Growth
- Leverage
- Liquidity
- Beta

每个因子都包含Winsorize和标准化步骤。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any, Union
import pandas as pd
import numpy as np
import logging

from ...analysis_v2.core.utils import safe_divide
from ...analysis_v2.factors.base import FactorBase, FactorRegistry
from ...analysis_v2.factors.preprocess import winsorize_cross_section, standardize_cross_section

logger = logging.getLogger(__name__)


class StyleFactorLibrary:
    """风格因子库管理器"""

    def __init__(self):
        self.factors = {
            "size": SizeFactor(),
            "growth": GrowthFactor(),
            "leverage": LeverageFactor(),
            "liquidity": LiquidityFactor(),
            "beta": BetaFactor(),
        }

    def compute_factor(
        self,
        factor_name: str,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """计算指定风格因子"""
        if factor_name not in self.factors:
            raise ValueError(f"Unknown factor: {factor_name}")

        factor = self.factors[factor_name]
        return factor.compute_panel(symbols, end_date, **kwargs)

    def compute_all_factors(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> Dict[str, pd.DataFrame]:
        """计算所有风格因子"""
        results = {}
        for name, factor in self.factors.items():
            try:
                results[name] = factor.compute_panel(symbols, end_date, **kwargs)
            except Exception as e:
                logger.warning(f"Failed to compute {name}: {e}")
                results[name] = pd.DataFrame()
        return results


class StyleFactorBase(FactorBase):
    """风格因子基类，提供标准化计算方法"""

    def compute_panel(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        winsorize_scale: float = 3.0,
        standardize_method: str = "zscore",
        **kwargs
    ) -> pd.DataFrame:
        """计算因子面板并应用标准化"""
        # 计算原始因子值
        raw_panel = self._compute_raw_panel(symbols, end_date, **kwargs)

        if raw_panel.empty:
            return raw_panel

        # Winsorize
        winsorized = winsorize_cross_section(raw_panel, n=winsorize_scale)

        # Standardize
        standardized = standardize_cross_section(
            winsorized,
            method=standardize_method,
            winsorize=False  # 已经winsorize过了
        )

        return standardized

    def _compute_raw_panel(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """子类实现原始因子计算"""
        raise NotImplementedError


class SizeFactor(StyleFactorBase):
    """规模因子：log(market_cap)"""

    name = "size"
    category = "style"
    description = "规模因子（市值对数）"

    def _compute_raw_panel(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """计算规模因子面板"""
        panel_data = {}
        for symbol in symbols:
            series = self.compute(symbol, end_date=end_date, **kwargs)
            if not series.empty:
                panel_data[symbol] = series

        if not panel_data:
            return pd.DataFrame()

        # 转换为面板格式
        df = pd.DataFrame(panel_data)
        return df

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.Series:
        """计算单个股票的规模因子"""
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty or "market_cap" not in df.columns:
            return pd.Series(dtype=float)

        market_cap = df["market_cap"].astype(float)
        valid = market_cap > 0
        result = pd.Series(dtype=float, index=market_cap.index)
        result[valid] = np.log(market_cap[valid])
        result[~valid] = np.nan

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


class GrowthFactor(StyleFactorBase):
    """成长因子"""

    name = "growth"
    category = "style"
    description = "成长因子（净利润增长率）"

    def _compute_raw_panel(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """计算成长因子面板"""
        panel_data = {}
        for symbol in symbols:
            series = self.compute(symbol, end_date=end_date, **kwargs)
            if not series.empty:
                panel_data[symbol] = series

        if not panel_data:
            return pd.DataFrame()

        df = pd.DataFrame(panel_data)
        return df

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.Series:
        """计算单个股票的成长因子"""
        # 使用现有的np_parent_growth因子
        growth_factor = FactorRegistry.get("np_parent_growth")
        if growth_factor is None:
            return pd.Series(dtype=float)

        return growth_factor.compute(symbol, end_date=end_date, **kwargs)


class LeverageFactor(StyleFactorBase):
    """杠杆因子"""

    name = "leverage"
    category = "style"
    description = "杠杆因子（总负债/总资产）"

    def _compute_raw_panel(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """计算杠杆因子面板"""
        panel_data = {}
        for symbol in symbols:
            series = self.compute(symbol, end_date=end_date, **kwargs)
            if not series.empty:
                panel_data[symbol] = series

        if not panel_data:
            return pd.DataFrame()

        df = pd.DataFrame(panel_data)
        return df

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.Series:
        """计算单个股票的杠杆因子"""
        # 使用现有的leverage因子
        leverage_factor = FactorRegistry.get("leverage")
        if leverage_factor is None:
            return pd.Series(dtype=float)

        return leverage_factor.compute(symbol, end_date=end_date, **kwargs)


class LiquidityFactor(StyleFactorBase):
    """流动性因子"""

    name = "liquidity"
    category = "style"
    description = "流动性因子"

    def _compute_raw_panel(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """计算流动性因子面板"""
        panel_data = {}
        for symbol in symbols:
            series = self.compute(symbol, end_date=end_date, **kwargs)
            if not series.empty:
                panel_data[symbol] = series

        if not panel_data:
            return pd.DataFrame()

        df = pd.DataFrame(panel_data)
        return df

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.Series:
        """计算单个股票的流动性因子"""
        # 使用现有的liquidity_barra因子
        liquidity_factor = FactorRegistry.get("liquidity_barra")
        if liquidity_factor is None:
            return pd.Series(dtype=float)

        return liquidity_factor.compute(symbol, end_date=end_date, **kwargs)


class BetaFactor(StyleFactorBase):
    """贝塔因子"""

    name = "beta"
    category = "style"
    description = "贝塔因子"

    def _compute_raw_panel(
        self,
        symbols: List[str],
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """计算贝塔因子面板"""
        panel_data = {}
        for symbol in symbols:
            series = self.compute(symbol, end_date=end_date, **kwargs)
            if not series.empty:
                panel_data[symbol] = series

        if not panel_data:
            return pd.DataFrame()

        df = pd.DataFrame(panel_data)
        return df

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.Series:
        """计算单个股票的贝塔因子"""
        # 使用现有的beta因子
        beta_factor = FactorRegistry.get("beta")
        if beta_factor is None:
            return pd.Series(dtype=float)

        return beta_factor.compute(symbol, end_date=end_date, **kwargs)</content>
<parameter name="filePath">analysis_v2/risk_control/style_factors.py