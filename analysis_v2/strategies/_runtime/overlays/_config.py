"""Overlay config resolution — shared by all overlay implementations."""

from __future__ import annotations

from typing import Any


def overlay_config(meta: object, key: str) -> Any:
    """Resolve an overlay config: meta attribute first, then ``meta.config``.

    ``StrategyMeta`` carries overlay configs in its ``config`` dict (I7:
    no new top-level fields); ad-hoc meta objects may set attributes.
    """
    value = getattr(meta, key, None)
    if value is not None:
        return value
    cfg = getattr(meta, "config", None)
    if isinstance(cfg, dict):
        return cfg.get(key)
    return None


__all__ = ["overlay_config"]
