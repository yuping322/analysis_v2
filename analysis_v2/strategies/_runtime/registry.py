"""Operator registries for the strategy shell runtime.

Two registries:

  - **ComposeOp** registry: factor blending operators (equal / ic_weighted / ...).
    Each op takes ``(factor_panels, returns_panel, close_panel, meta)`` and
    returns a composite-score panel.

  - **Overlay** registry: post-blend transformations (calendar cash, regime
    cash, breadth, universe, industry cap, near-limit-up filter).

These registries are intentionally **separate** from
``analysis_v2.ml.platform`` registries — per tech spec §3.6, the strategy
layer cannot depend on the ML/Platform layer. Fusion combiners are
referenced for drift detection via ``weight/_fusion_adapter.py`` but never
imported into runtime production paths.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import pandas as pd

# ═══════════════════════════════════════════════════════════════════════════
# ComposeOp protocol
# ═══════════════════════════════════════════════════════════════════════════


@runtime_checkable
class ComposeOp(Protocol):
    """Composite-score blending operator.

    Implementations must:

      - accept ``(factor_panels, returns_panel, close_panel, meta, **kwargs)``
      - return a ``DataFrame(date x symbol)`` of composite scores (NOT weights)
      - be **stateless / re-entrant**: two consecutive calls with identical
        inputs produce identical outputs
      - not mutate their inputs
      - not depend on hidden state, caching, or filesystem

    The protocol is structural (``@runtime_checkable``); instances need not
    inherit from a base class.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame: ...


# ═══════════════════════════════════════════════════════════════════════════
# Overlay protocol (skeleton)
# ═══════════════════════════════════════════════════════════════════════════


@runtime_checkable
class Overlay(Protocol):
    """Post-blend overlay (calendar cash, regime cash, breadth, etc.).

    Overlays mutate the weight matrix in place under fixed ordering rules
    (see tech spec §4.2). Implementations must be deterministic given
    identical inputs.
    """

    def apply(
        self,
        weights: pd.DataFrame,
        meta: Any,
        context: Any,
    ) -> pd.DataFrame: ...


# ═══════════════════════════════════════════════════════════════════════════
# Registries
# ═══════════════════════════════════════════════════════════════════════════


class _Registry:
    """Thread-safe name -> callable registry."""

    def __init__(self) -> None:
        self._items: dict[str, Any] = {}
        self._lock = threading.Lock()

    def register(self, name: str, obj: Any) -> None:
        with self._lock:
            self._items[name] = obj

    def get(self, name: str) -> Any:
        with self._lock:
            if name not in self._items:
                raise KeyError(
                    f"operator {name!r} not registered; known: {sorted(self._items)}"
                )
            return self._items[name]

    def list(self) -> list[str]:
        with self._lock:
            return sorted(self._items)

    def contains(self, name: str) -> bool:
        with self._lock:
            return name in self._items


ComposeOpRegistry = _Registry()
OverlayRegistry = _Registry()


# Decorator helpers
def register_compose(name: str) -> Callable[[type], type]:
    """Class decorator: registers an instance under ``name``."""

    def deco(cls: type) -> type:
        instance = cls()
        if not isinstance(instance, ComposeOp):
            raise TypeError(f"{cls.__name__} does not satisfy ComposeOp protocol")
        ComposeOpRegistry.register(name, instance)
        return cls

    return deco


def register_overlay(name: str) -> Callable[[type], type]:
    """Class decorator: registers an Overlay instance under ``name``."""

    def deco(cls: type) -> type:
        instance = cls()
        if not isinstance(instance, Overlay):
            raise TypeError(f"{cls.__name__} does not satisfy Overlay protocol")
        OverlayRegistry.register(name, instance)
        return cls

    return deco


def get_compose_op(name: str) -> ComposeOp:
    """Look up a ComposeOp by registered name.

    Supports the ``rolling_ic:Nd`` colon-separated parameter form
    (improvement I2 §接口契约): the operator is the registered base name
    ``rolling_ic``, and ``Nd`` is parsed by the op itself (via the kwargs
    path in the calling convention).

    """
    # Ops self-register at module import; ensure the module is loaded so
    # lookups work for callers that never imported it (e.g. the compiler).
    from analysis_v2.strategies._runtime.weight import compose  # noqa: F401

    return ComposeOpRegistry.get(name)


def get_overlay(name: str) -> Overlay:
    # Same self-registration guarantee as get_compose_op.
    from analysis_v2.strategies._runtime import overlays  # noqa: F401

    return OverlayRegistry.get(name)


def list_compose_ops() -> list[str]:
    return ComposeOpRegistry.list()


def list_overlays() -> list[str]:
    return OverlayRegistry.list()
