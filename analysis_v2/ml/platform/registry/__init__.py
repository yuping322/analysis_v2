"""platform.registry — platform-specific registry extensions.

``ComponentRegistry`` lives at ``analysis_v2.ml.platform.registry`` (module).
This package holds domain-specific registries like ``APlusChampionRegistry``.
"""

# --- ComponentRegistry (copied from registry.py, module deleted) ---

from __future__ import annotations

from typing import Self

from analysis_v2.ml.platform.protocols.component import (
    Component,
    ComponentMeta,
    Lifecycle,
)


class RegistryError(Exception):
    """Raised on registry conflicts or lookup failures."""


class ComponentRegistry:
    """Thread-safe(ish) singleton registry for Components."""

    _instance: ComponentRegistry | None = None

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._components: dict[str, Component] = {}
        return cls._instance

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, comp: Component) -> None:
        """Register a Component.

        Raises ``RegistryError`` if *comp* is already registered with a
        *different* lifecycle.  Re-registration with the **same** lifecycle
        is idempotent.
        """
        meta = comp.meta
        existing = self._components.get(meta.name)

        if existing is not None:
            existing_meta: ComponentMeta = existing.meta  # type: ignore[union-attr]
            if existing_meta.lifecycle != meta.lifecycle:
                msg = (
                    f"Component {meta.name!r} already registered with lifecycle "
                    f"{existing_meta.lifecycle}; cannot re-register as {meta.lifecycle}"
                )
                raise RegistryError(msg)
            return  # idempotent

        self._components[meta.name] = comp

    def unregister(self, name: str) -> None:
        self._components.pop(name, None)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, name: str) -> Component:
        comp = self._components.get(name)
        if comp is None:
            msg = f"Component {name!r} not registered"
            raise RegistryError(msg)
        return comp

    def has(self, name: str) -> bool:
        return name in self._components

    def list(self, category: str | None = None, lifecycle: Lifecycle | None = None) -> list[Component]:
        """List registered components, optionally filtered."""
        result: list[Component] = []
        for comp in self._components.values():
            meta: ComponentMeta = comp.meta  # type: ignore[union-attr]
            if category is not None and meta.category != category:
                continue
            if lifecycle is not None:
                lc_meta: str | Lifecycle = meta.lifecycle
                lc_target = Lifecycle(lifecycle) if isinstance(lifecycle, str) else lifecycle
                if (Lifecycle(lc_meta) if isinstance(lc_meta, str) else lc_meta) != lc_target:
                    continue
            result.append(comp)
        # Sort: CORE first, EXPERIMENTAL second, PERIPHERY last
        lc_order = {Lifecycle.CORE: 0, Lifecycle.EXPERIMENTAL: 1, Lifecycle.PERIPHERY: 2}
        result.sort(key=lambda c: (lc_order.get(_lifecycle_of(c), 99), c.meta.name))  # type: ignore[union-attr]
        return result

    @property
    def names(self) -> list[str]:
        return sorted(self._components)

    @property
    def count(self) -> int:
        return len(self._components)

    def clear(self) -> None:
        self._components.clear()


def _lifecycle_of(comp: Component) -> Lifecycle:
    meta: ComponentMeta = comp.meta  # type: ignore[union-attr]
    if isinstance(meta.lifecycle, Lifecycle):
        return meta.lifecycle
    return Lifecycle(meta.lifecycle)


# Module-level convenience
registry = ComponentRegistry()


# --- Domain-specific registries ---


# ── Domain-specific registries ───────────────────────────────────────
# Import champion_registry first (a_plus_registry depends on it)

from analysis_v2.ml.platform.registry.champion_registry import (
    ChampionFactor,
    ChampionRegistry,
    ChampionRegistrySnapshot,
)
from analysis_v2.ml.platform.registry.a_plus_registry import (
    ALChampionRegistry,
    APlusChampionFactor,
)


__all__ = [
    "ALChampionRegistry",
    "APlusChampionFactor",
    "ChampionFactor",
    "ChampionRegistry",
    "ChampionRegistrySnapshot",
    "ComponentRegistry",
    "RegistryError",
    "registry",
]
