"""Class registry for complete ETF strategies."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .base import BaseETFStrategy


class ETFStrategyRegistry:
    """Register strategy classes and construct them with Python arguments."""

    def __init__(self) -> None:
        self._classes: dict[str, type[BaseETFStrategy]] = {}

    def register(self, strategy_class: type[BaseETFStrategy]) -> type[BaseETFStrategy]:
        if not isinstance(strategy_class, type) or not issubclass(
            strategy_class, BaseETFStrategy
        ):
            msg = "ETF registry accepts BaseETFStrategy subclasses"
            raise TypeError(msg)
        if not strategy_class.name:
            msg = "ETF strategy class must define a non-empty name"
            raise ValueError(msg)
        existing = self._classes.get(strategy_class.name)
        if existing is not None and existing is not strategy_class:
            raise ValueError(f"duplicate ETF strategy name: {strategy_class.name}")
        self._classes[strategy_class.name] = strategy_class
        return strategy_class

    def register_many(
        self,
        strategy_classes: Iterable[type[BaseETFStrategy]],
    ) -> None:
        for strategy_class in strategy_classes:
            self.register(strategy_class)

    def get(self, name: str) -> type[BaseETFStrategy]:
        try:
            return self._classes[name]
        except KeyError as exc:
            raise KeyError(f"unknown ETF strategy: {name}") from exc

    def create(self, name: str, **kwargs: Any) -> BaseETFStrategy:
        return self.get(name)(**kwargs)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._classes))

    def classes(self) -> dict[str, type[BaseETFStrategy]]:
        return dict(self._classes)


strategy_registry = ETFStrategyRegistry()


__all__ = ["ETFStrategyRegistry", "strategy_registry"]
