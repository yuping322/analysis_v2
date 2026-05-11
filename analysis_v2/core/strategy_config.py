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

from .types import PositionRule, VoteThresholds


@dataclass
class StrategyConfig:
    name: str = "default"

    # Signal selection
    pre_market_signals: list[str] = field(default_factory=list)
    intraday_signals: list[str] = field(default_factory=list)
    minute_signals: list[str] = field(default_factory=list)

    # Weights
    signal_weights: dict[str, float] = field(default_factory=dict)
    minute_weights: dict[str, float] = field(default_factory=dict)

    # Resonance pairs
    resonance_pairs: list[tuple[str, str, str]] = field(default_factory=list)
    minute_resonance_pairs: list[tuple[str, str, str]] = field(default_factory=list)

    # Position rules
    position_rules: list[PositionRule] = field(default_factory=list)

    # Vote thresholds
    vote_thresholds: VoteThresholds = field(default_factory=VoteThresholds)

    # Watchlist
    watchlist: list[str] = field(default_factory=list)
