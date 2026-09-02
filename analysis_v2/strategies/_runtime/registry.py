"""Operator registries for the strategy shell runtime.

One registry lives here, one is re-exported:

  - **Overlay** registry (本模块自有): post-blend transformations (calendar
    cash, regime cash, breadth, universe, industry cap, near-limit-up
    filter). 覆盖层作用在**权重矩阵**上，属于建仓语义，留在策略层。

  - **ComposeOp** registry: 已随 ADR-0014 下沉到
    ``analysis_v2.factors.combine.registry``（Layer 1）。这里保留同名转发，
    好让策略层的存量调用点不用改。``ComposeOp`` 现在是
    ``factors.combine.registry.CombineOp`` 的别名。

Overlay 注册表仍然刻意与 ``analysis_v2.ml.platform`` 的注册表分开——按
tech spec §3.6，策略层不得依赖 ML/Platform 层。
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from analysis_v2.factors.combine.registry import (
    CombineOp,
    CombineOpRegistry,
    register_combine,
)

# ═══════════════════════════════════════════════════════════════════════════
# ComposeOp protocol
# ═══════════════════════════════════════════════════════════════════════════


# ComposeOp 协议下沉到 Layer 1 后，这里只留别名转发（ADR-0014）。
ComposeOp = CombineOp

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


#: 转发到 Layer 1 的唯一注册表——策略层不再自持一份合成算子。
ComposeOpRegistry = CombineOpRegistry
OverlayRegistry = _Registry()


# Decorator helpers
#: 转发到 Layer 1：新算子一律注册进 ``factors.combine``（ADR-0014 硬规则 2）。
register_compose = register_combine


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
