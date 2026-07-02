"""Order types — core trading primitives for the platform."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime

from decimal import Decimal


class Side(str, enum.Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class OrderType(str, enum.Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


@dataclass(frozen=True)
class Order:
    """A single trading order."""

    instrument: str
    side: Side
    quantity: Decimal = Decimal(0)
    price: Decimal | None = None
    order_type: OrderType = OrderType.MARKET
    timestamp: datetime | None = None
    tag: str = ""


@dataclass(frozen=True)
class TargetPosition:
    """Desired absolute position for an instrument."""

    instrument: str
    target_shares: Decimal = Decimal(0)
    target_weight: float = 0.0
    tag: str = ""
