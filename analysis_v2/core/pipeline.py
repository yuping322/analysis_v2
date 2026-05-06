"""
Standardized pipelines for signal scanning and calibration.

ScanPipeline wraps a TimingEngine configured from a StrategyConfig.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from ..timing_engine.engine import TimingEngine
from ..timing_engine.voting import VotingAggregator
from .strategy_config import StrategyConfig
from .types import ScanResult


class ScanPipeline:
    """Single strategy scan pipeline.

    Usage:
        pipeline = ScanPipeline(strategy)
        result = pipeline.scan('000001.SZ')
    """

    def __init__(self, strategy: StrategyConfig, data_source=None):
        self._strategy = strategy
        self._engine = TimingEngine(strategy=strategy)
        # TODO: pass data_source through once DI is complete

    @property
    def engine(self) -> TimingEngine:
        return self._engine

    def scan(self, symbol: str, *, date: Optional[str] = None,
             time: Optional[str] = None,
             run_minute: bool = False,
             run_daily: bool = False,
             ) -> ScanResult:
        return self._engine.scan(
            symbol, date=date, time=time,
            run_minute=run_minute, run_daily=run_daily,
        )

    def scan_pre_market(self, date: Optional[str] = None) -> Dict[str, ScanResult]:
        return self._engine.scan_pre_market(date)

    def add_position(self, position) -> None:
        self._engine.add_position(position)

    def remove_position(self, symbol: str) -> None:
        self._engine.remove_position(symbol)
