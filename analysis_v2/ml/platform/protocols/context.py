"""Context protocol — immutable strategy execution context."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class PanelMeta:
    """Describes a single Panel (pd.DataFrame) in the Context."""

    name: str
    instrument_col: str = "instrument"
    time_col: str = "datetime"
    frequency: str = "1d"
    description: str = ""


@dataclass
class RegimeState:
    """Mutable market-regime state shared across components."""

    regime_name: str = "unknown"
    values: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class CalendarProtocol(Protocol):
    """Protocol for trading calendar lookups."""

    def is_trading_day(self, dt: datetime) -> bool:
        ...

    def next_trading_day(self, dt: datetime) -> datetime:
        ...

    def prev_trading_day(self, dt: datetime) -> datetime:
        ...

    def trading_days(self, start: datetime, end: datetime) -> list[datetime]:
        ...


@dataclass(frozen=True)
class Context:
    """Immutable execution context for a pipeline run."""

    run_id: str = ""
    start_time: datetime = field(default_factory=datetime.now)
    panels: dict[str, tuple[pd.DataFrame, PanelMeta]] = field(default_factory=dict)
    regime: RegimeState = field(default_factory=RegimeState)
    calendar: CalendarProtocol | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def panel(self, name: str) -> pd.DataFrame:
        return self.panels[name][0]

    def panel_meta(self, name: str) -> PanelMeta:
        return self.panels[name][1]

    def has_panel(self, name: str) -> bool:
        return name in self.panels

    def derive(self, **changes: Any) -> Context:
        """Return a new Context with *changes* applied."""
        current = {
            "run_id": self.run_id,
            "start_time": self.start_time,
            "panels": self.panels,
            "regime": self.regime,
            "calendar": self.calendar,
            "metadata": self.metadata,
        }
        current.update(changes)
        return Context(**current)

    def with_panel(self, name: str, df: pd.DataFrame, **meta_kw: Any) -> Context:
        """Return a new Context with an additional/replaced panel."""
        existing_meta = self.panels.get(name, (None, None))[1]
        if existing_meta is None:
            pm = PanelMeta(name=name, **meta_kw)
        else:
            pm = existing_meta
        new_panels = {**self.panels, name: (df, pm)}
        return self.derive(panels=new_panels)
