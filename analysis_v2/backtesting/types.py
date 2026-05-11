from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable

import pandas as pd

Weights = dict[str, float]


@dataclass
class TradeRecord:
    date: datetime | str
    code: str
    action: str
    size: int
    price: float
    value: float = 0.0

    @classmethod
    def from_dict(cls, d: dict) -> TradeRecord:
        return cls(
            date=d.get("date", ""),
            code=str(d.get("code", "")),
            action=str(d.get("action", "")).upper(),
            size=abs(int(d.get("size", 0))),
            price=float(d.get("price", 0.0)),
            value=float(abs(int(d.get("size", 0))) * float(d.get("price", 0.0))),
        )

    def to_dict(self) -> dict:
        return {
            "date": str(self.date)[:10]
            if hasattr(self.date, "strftime")
            else str(self.date),
            "code": self.code,
            "action": self.action,
            "size": self.size,
            "price": self.price,
            "value": self.value,
        }


@dataclass
class HoldingEntry:
    code: str
    weight: float
    shares: float = 0.0


@dataclass
class HoldingSnapshot:
    date: str
    holdings: list[HoldingEntry] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> HoldingSnapshot:
        raw_holdings = d.get("holdings", [])
        return cls(
            date=str(d.get("date", "")),
            holdings=[
                HoldingEntry(**h) if isinstance(h, dict) else h for h in raw_holdings
            ],
        )

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "holdings": [
                {"code": h.code, "weight": h.weight, "shares": h.shares}
                for h in self.holdings
            ],
        }


@runtime_checkable
class SignalGenerator(Protocol):
    def generate(
        self,
        factor_wide: pd.DataFrame,
        n_quantiles: int,
        direction: str,
    ) -> tuple[
        pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None
    ]: ...


class QuantileSignalGenerator:
    def generate(
        self,
        factor_wide: pd.DataFrame,
        n_quantiles: int,
        direction: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        returned = factor_wide.rank(axis=1, pct=True)
        if direction == "both":
            long_entries = returned >= (n_quantiles - 1) / n_quantiles
            long_exits = long_entries.shift(1, fill_value=False) & ~long_entries
            short_entries = returned <= 1.0 / n_quantiles
            short_exits = short_entries.shift(1, fill_value=False) & ~short_entries
            return long_entries, long_exits, short_entries, short_exits
        top = direction == "long"
        if top:
            entries = returned >= (n_quantiles - 1) / n_quantiles
        else:
            entries = returned <= 1.0 / n_quantiles
        exits = entries.shift(1, fill_value=False) & ~entries
        # Fallback: if no exits generated (rank stays in top quantile throughout),
        # fall back to time-based exits: exit after 5 days in position.
        if exits is not None and not exits.values.any():
            position_days = entries.cumsum() - entries.cumsum().shift(1, fill_value=0)
            exits = position_days >= 5
            exits = exits & entries.shift(1, fill_value=False)
        return entries, exits, None, None
