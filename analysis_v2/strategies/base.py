"""Strategy base class."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import pandas as pd


class BaseStrategy(ABC):
    """Abstract base class for trading strategies."""

    # Metadata
    name: str = ""
    version: str = "1.0.0"
    author: str = ""
    description: str = ""
    tags: list[str] = []

    # Required config keys for validation
    required_config_keys: list[str] = []

    # Registry for from_config reconstruction
    _registry: dict[str, type[BaseStrategy]] = {}

    def __init_subclass__(cls, **kwargs):
        """Automatically register subclasses for from_config()."""
        super().__init_subclass__(**kwargs)
        BaseStrategy._registry[cls.__name__] = cls

    # ------------------------------------------------------------------
    # Lifecycle methods (default no-op)
    # ------------------------------------------------------------------

    def on_init(self, config: dict) -> None:
        """Called once when strategy is initialized. Store config."""
        self._config = config

    def on_start(self, data: pd.DataFrame) -> None:
        """Called at start of backtest / trading."""

    def on_data(self, data: pd.DataFrame, date: str) -> None:
        """Called each period with new data."""

    def on_stop(self) -> None:
        """Called at end of backtest; cleanup."""

    # ------------------------------------------------------------------
    # Parameter validation
    # ------------------------------------------------------------------

    def validate_params(self) -> list[str]:
        """Return list of validation error messages (empty = valid)."""
        errors: list[str] = []
        for key in self.required_config_keys:
            if not hasattr(self, key) or getattr(self, key) is None:
                errors.append(f"Missing required config key: '{key}'")
        return errors

    # ------------------------------------------------------------------
    # Serialization / cloning
    # ------------------------------------------------------------------

    def clone(self) -> BaseStrategy:
        """Return a deep copy of the strategy."""
        return copy.deepcopy(self)

    def to_config(self) -> dict:
        """Serialize strategy to a config dict."""
        return {
            "class": self.__class__.__name__,
            "name": self.name,
            "version": self.version,
            "author": self.author,
            "description": self.description,
            "tags": list(self.tags),
        }

    @classmethod
    def from_config(cls, config: dict) -> BaseStrategy:
        """Reconstruct a strategy from a config dict.

        The config should contain a ``"class"`` key with the registered
        subclass name.
        """
        class_name = config.get("class", cls.__name__)
        strategy_cls = cls._registry.get(class_name)
        if strategy_cls is None:
            msg = f"Unknown strategy class: '{class_name}'"
            raise ValueError(msg)
        strategy = strategy_cls()
        strategy.on_init(config)
        return strategy

    # ------------------------------------------------------------------
    # Abstract methods
    # ------------------------------------------------------------------

    @abstractmethod
    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate entry/exit signals from factor values.

        Args:
            factor: Factor values indexed by stock/symbol

        Returns:
            Series with 1 for selected, 0 for not selected
        """
        ...

    @abstractmethod
    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Allocate weights based on signals.

        Args:
            signals: Signal series (1 = selected, 0 = not)

        Returns:
            Weight series summing to 1.0
        """
        ...

    def run(self) -> dict:
        """Execute the strategy lifecycle and return a summary."""
        self.on_start(pd.DataFrame())
        self.on_stop()
        return {
            "strategy": self.name,
            "version": self.version,
            "status": "completed",
        }
