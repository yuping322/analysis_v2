"""
Unified SignalOrchestrator — single class for all timeframes.

Replaces both SignalOrchestrator and MinuteSignalOrchestrator.
Signal selection is done by passing signal_names, eliminating the
duplication between daily and minute pipelines.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..core.types import SignalResult
from ..signals import SignalDetector

logger = logging.getLogger(__name__)


class SignalOrchestrator:
    def __init__(self, signal_names: list[str], data_source=None):
        self._detector = SignalDetector.from_registry(
            signal_names, data_source=data_source
        )
        self._signal_names = list(signal_names)

    @property
    def detector(self) -> SignalDetector:
        return self._detector

    @property
    def signal_names(self) -> list[str]:
        return list(self._signal_names)

    def detect_all(
        self,
        symbols: list[str],
        signal_names: list[str] | None = None,
        end_date: str | None = None,
    ) -> dict[str, list[SignalResult]]:
        names = signal_names or self._signal_names
        result_map: dict[str, list[SignalResult]] = {}
        max_workers = min(32, len(symbols) or 1)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {
                pool.submit(self._detect_symbol, sym, names, end_date): sym
                for sym in symbols
            }
            for fut in as_completed(fut_map):
                sym = fut_map[fut]
                try:
                    result_map[sym] = fut.result()
                except Exception as e:
                    logger.error("Detection failed for %s: %s", sym, e)
                    result_map[sym] = []
        return result_map

    def _detect_symbol(
        self, symbol: str, signal_names: list[str], end_date: str | None = None
    ) -> list[SignalResult]:
        results: list[SignalResult] = []
        max_workers = min(16, len(signal_names) or 1)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {
                pool.submit(self._detect_single, name, symbol, end_date): name
                for name in signal_names
            }
            for fut in as_completed(fut_map):
                try:
                    results.extend(fut.result())
                except Exception as e:
                    logger.debug("Signal batch failed for %s: %s", symbol, e)
        return results

    def _detect_single(
        self, name: str, symbol: str, end_date: str | None = None
    ) -> list[SignalResult]:
        try:
            df = self._detector.detect(name, symbol, end_date)
            if df is not None and not df.empty:
                return [
                    self._row_to_result(row, name, symbol) for _, row in df.iterrows()
                ]
        except Exception as e:
            logger.debug("Signal %s failed for %s: %s", name, symbol, e)
        return []

    def _row_to_result(self, row, signal_name: str, symbol: str) -> SignalResult:
        return SignalResult(
            symbol=symbol,
            signal_name=signal_name,
            signal_type=str(row.get("type", "")),
            direction=str(row.get("direction", "hold")),
            strength=float(row.get("strength", 0.0)),
            date=row.get("date"),
            metadata=row.get("metadata", {})
            if isinstance(row.get("metadata"), dict)
            else {},
        )
