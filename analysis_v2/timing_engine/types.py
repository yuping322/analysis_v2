"""Re-exports from core.types for backward compatibility.

Previously defined a local TickEvent dataclass that duplicated core.types.TickEvent.
Now delegates to the canonical definition to eliminate duplication.
"""

from __future__ import annotations

from ..core.types import BarEvent, TickEvent

__all__ = ["BarEvent", "TickEvent"]
