"""Callable serialisation for background-task submission.

We store the fully-qualified module path and attribute name so that a
worker subprocess can ``import`` the module and look up the callable at
runtime.  Argument values must be JSON-serialisable.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable


def serialize_callable(fn: Callable[..., Any]) -> dict[str, str]:
    """Return ``{"module": …, "qualname": …}`` for *fn*.

    Raises ``TypeError`` if *fn* does not have the expected attributes
    (module-level functions and most classes work; lambdas, closures and
    ``functools.partial`` do not).
    """
    mod = getattr(fn, "__module__", None)
    qual = getattr(fn, "__qualname__", None)
    if not mod or not qual:
        msg = (
            f"Cannot serialise {fn!r}: missing __module__ or __qualname__. "
            f"Only module-level functions and classes are supported."
        )
        raise TypeError(msg)
    return {"module": mod, "qualname": qual}


def resolve_callable(spec: dict) -> Callable[..., Any]:
    """Import the callable described by *spec*.

    *spec* should contain ``"module"`` and ``"qualname"`` keys as produced
    by :func:`serialize_callable`.
    """
    mod = importlib.import_module(spec["module"])
    parts = spec["qualname"].split(".")
    obj: Any = mod
    for part in parts:
        obj = getattr(obj, part)
    if not callable(obj):
        msg = f"Resolved object {spec!r} is not callable ({type(obj)})"
        raise TypeError(msg)
    return obj


def assert_json_serializable(value: Any) -> None:
    """Raise ``TypeError`` if *value* cannot be safely encoded as JSON."""
    import json

    try:
        json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        msg = f"Value {value!r} is not JSON-serializable: {exc}"
        raise TypeError(msg) from exc
