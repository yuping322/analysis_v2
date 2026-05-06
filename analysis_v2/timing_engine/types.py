from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class TickEvent:
    symbol: str
    price: float
    volume: float
    amount: float
    timestamp: datetime
    direction: Optional[str] = None
