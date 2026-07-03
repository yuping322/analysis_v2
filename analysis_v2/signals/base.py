"""
信号检测基类
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import pandas as pd

from analysis_v2.core.registry import Registry

if TYPE_CHECKING:
    from analysis_v2.data.abstract_data_source import AbstractDataSource

logger = logging.getLogger(__name__)


# =====================================================================
# SignalRegistry - 全局信号注册表
# =====================================================================


class SignalRegistry(Registry):
    """全局信号注册表。

    所有继承 SignalBase 的类自动注册到此注册表。
    支持按名称、时间框架、标签等条件查询。
    """

    _items: ClassVar[dict[str, type[SignalBase]]] = {}

    @classmethod
    def register(cls, signal_cls: type[SignalBase]) -> type[SignalBase]:
        name = getattr(signal_cls, "name", None)
        if name:
            with cls._lock:
                cls._items[name] = signal_cls
        return signal_cls

    @classmethod
    def get(cls, name: str) -> type[SignalBase]:
        with cls._lock:
            if name not in cls._items:
                raise KeyError(
                    f"Signal '{name}' not registered. "
                    f"Available: {', '.join(sorted(cls._items.keys()))}"
                )
            return cls._items[name]

    @classmethod
    def list_all(cls) -> list[str]:
        with cls._lock:
            return sorted(cls._items.keys())

    @classmethod
    def list_by_type(cls, signal_type: str) -> list[str]:
        with cls._lock:
            return sorted(
                n
                for n, c in cls._items.items()
                if getattr(c, "signal_type", "") == signal_type
            )

    @classmethod
    def list_by_timeframe(cls, timeframe: str) -> list[str]:
        return sorted(
            n
            for n, c in cls._items.items()
            if getattr(c, "timeframe", "daily") == timeframe
        )

    @classmethod
    def list_by_tags(cls, *tags: str) -> list[str]:
        return sorted(
            n
            for n, c in cls._items.items()
            if set(tags).issubset(set(getattr(c, "tags", [])))
        )

    @classmethod
    def by_timeframe(cls, timeframe: str) -> list[type[SignalBase]]:
        return [
            c
            for c in cls._items.values()
            if getattr(c, "timeframe", "daily") == timeframe
        ]


# =====================================================================
# SignalBase - 信号基类
# =====================================================================


class SignalBase(ABC):
    """
    信号基类

    所有信号都应继承此类并实现 detect 方法。
    自动注册到 SignalRegistry。
    """

    name: str = ""
    signal_type: str = ""
    description: str = ""
    timeframe: str = "daily"
    tags: list[str] = []
    param_grid: dict[str, list] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        SignalRegistry.register(cls)

    def __init__(self, data_source: AbstractDataSource | None = None):
        self._data_source = data_source

    @abstractmethod
    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        pass

    @property
    def data_source(self) -> AbstractDataSource:
        if self._data_source is None:
            # Lazy import to avoid circular dependency
            from ..data.abstract_data_source import DataSourceContext

            self._data_source = DataSourceContext.get_data_source()
        return self._data_source

    @data_source.setter
    def data_source(self, ds: AbstractDataSource | None) -> None:
        self._data_source = ds


class SignalDetector:
    """
    信号检测器

    管理多个信号的检测。

    使用示例:
        detector = SignalDetector()
        detector.register(MACrossSignal(fast=5, slow=20))
        detector.register(RSISignal(overbought=70, oversold=30))

        signals = detector.detect("ma_cross", "000001.SZ")
        all_signals = detector.detect_all("000001.SZ")
    """

    def __init__(self):
        self._signals: dict[str, SignalBase] = {}

    def register(self, signal: SignalBase) -> None:
        """
        注册信号

        Args:
            signal: 信号实例
        """
        self._signals[signal.name] = signal

    def unregister(self, name: str) -> None:
        """取消注册信号"""
        self._signals.pop(name, None)

    def detect(
        self, signal_name: str, symbol: str, end_date: str | None = None
    ) -> pd.DataFrame:
        """
        检测指定信号

        Args:
            signal_name: 信号名称
            symbol: 股票代码
            end_date: 结束日期

        Returns:
            信号DataFrame
        """
        signal = self._signals.get(signal_name)
        if signal is None:
            raise ValueError(f"Unknown signal: {signal_name}")
        return signal.detect(symbol, end_date)

    def detect_all(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """
        检测所有已注册的信号

        Args:
            symbol: 股票代码
            end_date: 结束日期

        Returns:
            所有信号合并后的DataFrame
        """
        if len(self._signals) == 1:
            name, signal = next(iter(self._signals.items()))
            try:
                df = signal.detect(symbol, end_date)
                if not df.empty:
                    df = df.copy()
                    df["signal_name"] = name
                return df if not df.empty else pd.DataFrame()
            except Exception as e:
                logger.warning(
                    "Signal detection failed for %s on %s: %s", name, symbol, e
                )
                return pd.DataFrame()

        results = []
        for name, signal in self._signals.items():
            try:
                df = signal.detect(symbol, end_date)
                if not df.empty:
                    df = df.copy()
                    df["signal_name"] = name
                    results.append(df)
            except Exception as e:
                logger.warning(
                    "Signal detection failed for %s on %s: %s", name, symbol, e
                )

        if results:
            return pd.concat(results, ignore_index=True)
        return pd.DataFrame()

    def list_signals(self) -> list[str]:
        """列出所有已注册的信号"""
        return list(self._signals.keys())

    @classmethod
    def from_registry(cls, names: list[str], data_source=None) -> SignalDetector:
        """从 SignalRegistry 创建 SignalDetector 并注册指定名称的信号。

        Args:
            names: 信号名称列表
            data_source: 可选的数据源

        Returns:
            包含指定信号实例的 SignalDetector
        """
        detector = cls()
        for name in names:
            signal_cls = SignalRegistry.get(name)
            detector.register(signal_cls(data_source=data_source))
        return detector
