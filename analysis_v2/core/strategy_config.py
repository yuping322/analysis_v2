"""
Strategy configuration — separates strategy-specific settings from framework code.

Each strategy is a StrategyConfig dataclass describing:
- Which signals to run (pre-market, intraday, minute)
- How to weight them
- Which pairs form resonance
- Position management rules
- Watchlist
- Vote thresholds
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .types import PositionRule, VoteThresholds


@dataclass
class StrategyConfig:
    name: str = "default"

    # Signal selection
    pre_market_signals: List[str] = field(default_factory=list)
    intraday_signals: List[str] = field(default_factory=list)
    minute_signals: List[str] = field(default_factory=list)

    # Weights
    signal_weights: Dict[str, float] = field(default_factory=dict)
    minute_weights: Dict[str, float] = field(default_factory=dict)

    # Resonance pairs
    resonance_pairs: List[Tuple[str, str, str]] = field(default_factory=list)
    minute_resonance_pairs: List[Tuple[str, str, str]] = field(default_factory=list)

    # Position rules
    position_rules: List[PositionRule] = field(default_factory=list)

    # Vote thresholds
    vote_thresholds: VoteThresholds = field(default_factory=VoteThresholds)

    # Watchlist
    watchlist: List[str] = field(default_factory=list)
