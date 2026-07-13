"""Strategy registry for discovery, versioning, and lifecycle management."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from .base import BaseStrategy


@dataclass
class StrategyMetadata:
    name: str
    version: str
    strategy_class: str
    author: str = ""
    description: str = ""
    tags: list[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    status: str = "active"
    stop_loss_config: dict | None = None  # serialized StopLossConfig


_STRATEGY_CLASS_CACHE: dict[str, type[BaseStrategy]] = {}


def _resolve_strategy_class(fq_name: str) -> type[BaseStrategy]:
    if fq_name in _STRATEGY_CLASS_CACHE:
        return _STRATEGY_CLASS_CACHE[fq_name]

    mod_name, cls_name = fq_name.rsplit(".", 1)
    import importlib

    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    _STRATEGY_CLASS_CACHE[fq_name] = cls
    return cls


class StrategyRegistry:
    """Thread-safe registry for strategy discovery, versioning, and lifecycle."""

    _entries: dict[str, dict[str, StrategyMetadata]] = {}
    _defaults: dict[str, str] = {}
    _lock = threading.RLock()

    def __init__(self):
        self._entries: dict[str, dict[str, StrategyMetadata]] = {}
        self._defaults: dict[str, str] = {}
        self._lock = threading.RLock()

    def register(
        self,
        cls_or_instance: type | BaseStrategy | Any,
        name: str | None = None,
        metadata: StrategyMetadata | None = None,
    ) -> str:
        resolved_name: str = ""
        with self._lock:
            if metadata is not None:
                resolved_name = metadata.name
                version = metadata.version
                if resolved_name not in self._entries:
                    self._entries[resolved_name] = {}
                self._entries[resolved_name][version] = metadata
                if (
                    version not in self._defaults
                    or self._defaults[resolved_name] < version
                ):
                    self._defaults[resolved_name] = version
                return resolved_name

            if isinstance(cls_or_instance, type) and issubclass(
                cls_or_instance, BaseStrategy
            ):
                resolved_name = name or cls_or_instance.__name__
                strategy_class = (
                    f"{cls_or_instance.__module__}.{cls_or_instance.__qualname__}"
                )
                version = "1.0.0"
            elif isinstance(cls_or_instance, BaseStrategy):
                resolved_name = name or type(cls_or_instance).__name__
                strategy_class = f"{type(cls_or_instance).__module__}.{type(cls_or_instance).__qualname__}"
                version = "1.0.0"
            else:
                raise TypeError(
                    f"Expected a BaseStrategy class or instance, got {type(cls_or_instance)}"
                )

            meta = StrategyMetadata(
                name=resolved_name,
                version=version,
                strategy_class=strategy_class,
            )
            if resolved_name not in self._entries:
                self._entries[resolved_name] = {}
            self._entries[resolved_name][version] = meta
            if resolved_name not in self._defaults:
                self._defaults[resolved_name] = version
            else:
                existing = self._entries[resolved_name][self._defaults[resolved_name]]
                if version > existing.version:
                    self._defaults[resolved_name] = version
        return resolved_name

    def get(self, name: str, version: str | None = None) -> BaseStrategy:
        with self._lock:
            versions = self._entries.get(name)
            if versions is None:
                raise KeyError(f"Strategy '{name}' not found")
            ver = version or self._defaults.get(name)
            if ver is None:
                raise KeyError(f"No version found for strategy '{name}'")
            meta = versions.get(ver)
            if meta is None:
                raise KeyError(f"Strategy '{name}' version '{ver}' not found")
            if meta.status == "archived":
                raise KeyError(f"Strategy '{name}' version '{ver}' is archived")
            cls = _resolve_strategy_class(meta.strategy_class)
            instance = cls()
            if meta.config:
                for k, v in meta.config.items():
                    if hasattr(instance, k):
                        setattr(instance, k, v)
        return instance

    def list(self, filters: dict | None = None) -> list[StrategyMetadata]:
        filters = filters or {}
        status_filter = filters.get("status")
        tag_filter = filters.get("tag")
        result: list[StrategyMetadata] = []
        with self._lock:
            for versions in self._entries.values():
                for meta in versions.values():
                    if status_filter and meta.status != status_filter:
                        continue
                    if tag_filter and tag_filter not in meta.tags:
                        continue
                    result.append(meta)
        return result

    def deregister(self, name: str) -> bool:
        with self._lock:
            if name in self._entries:
                del self._entries[name]
                self._defaults.pop(name, None)
                return True
            return False

    def get_versions(self, name: str) -> list[StrategyMetadata]:
        with self._lock:
            versions = self._entries.get(name)
            if versions is None:
                return []
            return sorted(versions.values(), key=lambda m: m.version, reverse=True)

    def get_default(self, name: str) -> StrategyMetadata:
        with self._lock:
            versions = self._entries.get(name)
            if versions is None:
                raise KeyError(f"Strategy '{name}' not found")
            ver = self._defaults.get(name)
            if ver is None:
                raise KeyError(f"No default version for strategy '{name}'")
            meta = versions.get(ver)
            if meta is None:
                raise KeyError(f"Default version '{ver}' missing for strategy '{name}'")
            return meta

    def list_strategies(self, filters: dict | None = None) -> list[StrategyMetadata]:
        return self.list(filters)
