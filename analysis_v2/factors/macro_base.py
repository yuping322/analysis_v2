"""
宏观因子基类

三层宏观因子框架的基础设施：
- Layer 1: 根本性宏观因子（纯宏观时间序列）
- Layer 2: 宏观状态/周期因子（基于 Layer 1 合成的 Regime）
- Layer 3: 资产宏观暴露因子（对指数的敏感度 beta）
"""

from __future__ import annotations

import logging
from abc import abstractmethod

import pandas as pd

from .base import FactorBase

logger = logging.getLogger(__name__)

# 中国宏观数据发布延迟（日历日）
MACRO_PUBLISH_LAG: dict[str, int] = {
    "cpi": 9,
    "ppi": 9,
    "pmi": 1,
    "gdp": 15,
    "m2": 12,
    "social_financing": 12,
    "foreign_trade": 7,
    "industrial_production": 15,
    "fixed_asset_investment": 15,
    "unemployment": 10,
    "house_price": 15,
    "lpr": 0,
}


class MacroFactorBase(FactorBase):
    """宏观因子基类

    纯宏观因子（Layer 1, Layer 2）忽略 symbol 参数，返回宏观时间序列。
    compute_batch 自动广播到所有 symbol（仅计算一次，避免重复）。

    包含前向填充逻辑以避免 look-ahead bias：
    1. 按发布延迟（calendar days）shift
    2. 然后 forward-fill 到交易日历
    """

    category = "macro"

    # 数据频率
    _frequency: str = "monthly"
    # 发布延迟（日历日）
    _publish_lag_days: int = 0
    # True: compute_batch 只计算一次，广播到所有 symbol
    _broadcast_to_all: bool = True

    # class-level cache for trading days (shared across instances)
    _trading_days_cache: pd.DatetimeIndex | None = None

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        """计算宏观因子值

        Layer 1/2 因子忽略 symbol，Layer 3 敏感度因子使用 symbol。
        """
        series = self._compute_macro(end_date=end_date, **kwargs)
        if series.empty:
            return pd.Series(dtype=float)

        trading_days = self._get_trading_days(end_date=end_date)
        if len(trading_days) == 0:
            return series

        series = self._forward_fill(series, trading_days)

        if not isinstance(series.index, pd.DatetimeIndex):
            series.index = pd.to_datetime(series.index)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count:
            series = series.tail(count)

        start_date = kwargs.get("start_date")
        if start_date:
            series = series[series.index >= pd.Timestamp(start_date)]

        return series

    @abstractmethod
    def _compute_macro(self, end_date: str | None = None, **kwargs) -> pd.Series:
        """子类实现此方法，返回宏观时间序列。"""

    def _forward_fill(
        self, series: pd.Series, target_index: pd.DatetimeIndex
    ) -> pd.Series:
        """前向填充：shift → reindex + ffill"""
        series = series.sort_index().dropna()
        if series.empty:
            return series

        if self._publish_lag_days > 0 and self._frequency != "daily":
            series.index = series.index + pd.Timedelta(days=self._publish_lag_days)

        min_date = series.index.min()
        valid_target = target_index[target_index >= min_date]
        if len(valid_target) == 0:
            return pd.Series(dtype=float)

        # Defensive dedup: ensure no duplicate indices before reindex
        if series.index.duplicated().any():
            series = series[~series.index.duplicated(keep="last")]

        # `method="ffill"` in reindex is deprecated in pandas >= 3.0.
        # Use explicit ffill() chain for forward compatibility.
        result = series.reindex(valid_target).ffill()
        return result.dropna()

    def _get_trading_days(self, end_date: str | None = None) -> pd.DatetimeIndex:
        """获取 A 股交易日历"""
        if MacroFactorBase._trading_days_cache is not None:
            cal = MacroFactorBase._trading_days_cache
            if end_date:
                cal = cal[cal <= pd.Timestamp(end_date)]
            return cal
        try:
            cal = self.data_source.get_trading_calendar()
        except Exception:
            logger.warning("Failed to get trading calendar, using empty index")
            return pd.DatetimeIndex([])
        if len(cal) > 0:
            MacroFactorBase._trading_days_cache = cal
        return cal

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """纯宏观因子：只计算一次，广播到所有 symbol"""
        if not self._broadcast_to_all:
            return super().compute_batch(
                symbols, end_date=end_date, serial=serial, **kwargs
            )

        series = self.compute("", end_date=end_date, **kwargs)
        if series.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([]), columns=symbols)

        if isinstance(series, pd.Series):
            # _broadcast_to_all=True 的因子需要把单一宏观序列广播到所有 symbols。
            # 上游宏观序列（shibor / bond_yield / FX 等）跨日索引可能含重复日，先 dedup
            # 防止后续 reindex / join 时抛 "cannot reindex on an axis with duplicate labels"。
            if series.index.has_duplicates:
                series = series[~series.index.duplicated(keep="first")]
            return pd.DataFrame(dict.fromkeys(symbols, series))
        return super().compute_batch(
            symbols, end_date=end_date, serial=serial, **kwargs
        )


class MacroSensitivityBase(MacroFactorBase):
    """宏观敏感度因子基类（Layer 3）

    衡量资产收益率对宏观变量变化的敏感度（滚动 beta）。
    需要子类实现 _get_macro_series 和 _get_price_series。

    计算方式：60 日（默认）滚动回归
      Beta = Cov(r_asset, Delta_macro) / Var(Delta_macro)
    """

    _broadcast_to_all = False  # 每个 symbol 独立计算
    _frequency = "daily"

    @abstractmethod
    def _get_macro_series(self, end_date=None, **kwargs) -> pd.Series:
        """获取宏观变量序列（子类实现）"""
        ...

    @abstractmethod
    def _get_price_series(self, symbol: str, end_date=None, **kwargs) -> pd.Series:
        """获取资产价格序列（子类实现）"""
        ...

    def _get_daily_price(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        """获取日频价格（从父类继承）"""
        return super()._get_daily_price(symbol, end_date=end_date, **kwargs)
