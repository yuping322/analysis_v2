"""MinuteSignalOrchestrator - parallel minute-signal pipeline.

Runs alongside SignalOrchestrator (daily signals) without modifying it.
Discovers and manages all minute-level signals.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import logging

import pandas as pd

from ..signals import SignalDetector
from ..signals.intraday_signals import (
    IntradayVWAPSignal, IntradayMomentumSignal,
    VolumeProfileSignal, IntradayBreakoutSignal, IntradayMTFSignal,
    IntradayOpeningGapSignal, IntradayVolumeSpikeSignal,
    IntradayTimePatternSignal, IntradayPullbackSignal,
    IntradayAmihudLiquiditySignal,
)
from ..signals.minute_signals import (
    MinuteMACrossSignal, MinuteRSISignal, MinuteMACDSignal,
    MinuteBollingerBreakoutSignal, MinuteVolumeBreakoutSignal,
)
from .orchestrator import SignalResult

logger = logging.getLogger(__name__)


class MinuteSignalOrchestrator:
    """Orchestrator for minute-level signal detection.

    Manages a separate SignalDetector instance containing only minute signals.
    """

    def __init__(self):
        self._detector: Optional[SignalDetector] = None

    def _ensure_detector(self):
        if self._detector is not None:
            return
        detector = SignalDetector()
        instances = [
            IntradayVWAPSignal(),
            IntradayMomentumSignal(),
            VolumeProfileSignal(),
            IntradayBreakoutSignal(),
            IntradayMTFSignal(),
            IntradayOpeningGapSignal(),
            IntradayVolumeSpikeSignal(),
            IntradayTimePatternSignal(),
            IntradayPullbackSignal(),
            IntradayAmihudLiquiditySignal(),
            MinuteMACrossSignal(),
            MinuteRSISignal(),
            MinuteMACDSignal(),
            MinuteBollingerBreakoutSignal(),
            MinuteVolumeBreakoutSignal(),
        ]
        for inst in instances:
            detector.register(inst)
        self._detector = detector

    @property
    def detector(self) -> SignalDetector:
        self._ensure_detector()
        assert self._detector is not None
        return self._detector

    def detect_all(self, symbols: List[str],
                   signal_names: Optional[List[str]] = None,
                   end_date: Optional[str] = None) -> Dict[str, List[SignalResult]]:
        """Detect minute-level signals for all symbols.

        Args:
            symbols: List of stock codes
            signal_names: Optional filter - only run named signals
            end_date: Trading date string "YYYY-MM-DD"

        Returns:
            Dict[symbol, List[SignalResult]]
        """
        result_map: Dict[str, List[SignalResult]] = {}
        for symbol in symbols:
            results = self._detect_symbol(symbol, signal_names, end_date)
            result_map[symbol] = results
        return result_map

    def _detect_symbol(self, symbol: str,
                       signal_names: Optional[List[str]] = None,
                       end_date: Optional[str] = None) -> List[SignalResult]:
        results: List[SignalResult] = []
        if signal_names:
            for name in signal_names:
                try:
                    df = self.detector.detect(name, symbol, end_date)
                    if df is not None and not df.empty:
                        for _, row in df.iterrows():
                            results.append(self._row_to_result(row, name, symbol))
                except Exception as e:
                    logger.debug("Minute signal %s failed for %s: %s", name, symbol, e)
        else:
            try:
                df = self.detector.detect_all(symbol, end_date)
                if df is not None and not df.empty:
                    for _, row in df.iterrows():
                        name = str(row.get("signal_name", "unknown"))
                        results.append(self._row_to_result(row, name, symbol))
            except Exception as e:
                logger.warning("Minute detect_all failed for %s: %s", symbol, e)
        return results

    def _row_to_result(self, row, signal_name: str, symbol: str) -> SignalResult:
        return SignalResult(
            symbol=symbol,
            signal_name=signal_name,
            signal_type=str(row.get("type", "")),
            direction=str(row.get("direction", "hold")),
            strength=float(row.get("strength", 0.0)),
            date=row.get("date"),
            metadata=row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {},
        )
