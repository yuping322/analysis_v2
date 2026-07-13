"""Component protocol — core abstraction for composable strategy building."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import pandas as pd

# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


class Lifecycle(str, enum.Enum):
    """Three-tier lifecycle for components.

    CORE         – production-grade: fully tested, cached, raises on error.
    EXPERIMENTAL – under validation: fully tested, cached, skips on error.
    PERIPHERY    – exploration/one-shot: opt-in only, no cache, API allows breakage.
    """

    CORE = "CORE"
    EXPERIMENTAL = "EXPERIMENTAL"
    PERIPHERY = "PERIPHERY"


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentMeta:
    """Declarative metadata for a Component."""

    name: str
    category: str
    lifecycle: Lifecycle | str
    description: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)
    version: str = "0.1.0"
    depends_on: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FieldSpec:
    """Specifies an input or output field of a Component."""

    name: str
    dtype: str | None = None
    description: str = ""


# ---------------------------------------------------------------------------
# Component protocol
# ---------------------------------------------------------------------------


class Component(Protocol):
    """Minimal protocol: a Component is callable[ [Context], pd.DataFrame ]."""

    meta: ComponentMeta

    def __call__(self, ctx: Any) -> pd.DataFrame:
        ...


# ---------------------------------------------------------------------------
# ComponentBase
# ---------------------------------------------------------------------------


class ComponentBase:
    """Inherit from this to get automatic meta validation on class creation."""

    meta: ComponentMeta

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("meta") is None:
            return
        _validate_meta(cls, cls.meta)

    def __call__(self, ctx: Any) -> pd.DataFrame:
        raise NotImplementedError


def _validate_meta(cls: type, meta: ComponentMeta) -> None:
    if not meta.name:
        msg = f"{cls.__name__}.meta.name is required"
        raise TypeError(msg)
    if not meta.category:
        msg = f"{cls.__name__}.meta.category is required"
        raise TypeError(msg)

    lifecycle = meta.lifecycle
    if isinstance(lifecycle, str):
        try:
            lifecycle = Lifecycle(lifecycle)
        except ValueError:
            valid = {e.value for e in Lifecycle}
            msg = f"{cls.__name__}.meta.lifecycle must be one of {valid}, got {lifecycle!r}"
            raise TypeError(msg) from None

    if not isinstance(lifecycle, Lifecycle):
        valid = {e.value for e in Lifecycle}
        msg = f"{cls.__name__}.meta.lifecycle must be one of {valid}, got {lifecycle!r}"
        raise TypeError(msg)


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------


def component(  # noqa: PLR0913 — config builders naturally have many params
    name: str,
    category: str = "primitive",
    lifecycle: str | Lifecycle = Lifecycle.CORE,
    *,
    description: str = "",
    tags: tuple[str, ...] = (),
    version: str = "0.1.0",
    depends_on: tuple[str, ...] = (),
) -> Any:
    """Decorator that attaches ComponentMeta to a plain function."""
    resolved = Lifecycle(lifecycle) if isinstance(lifecycle, str) else lifecycle

    def wrapper(fn):
        fn.meta = ComponentMeta(
            name=name,
            category=category,
            lifecycle=resolved,
            description=description or fn.__doc__ or "",
            tags=tags,
            version=version,
            depends_on=depends_on,
        )
        return fn

    return wrapper
