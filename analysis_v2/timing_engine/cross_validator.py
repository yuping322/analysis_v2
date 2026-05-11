"""CrossValidator - 共振信号检测 for real-time market timing engine."""

from __future__ import annotations

import logging

from ..core.types import ResonanceResult
from .orchestrator import SignalOrchestrator

logger = logging.getLogger(__name__)


class CrossValidator:
    def __init__(self, resonance_pairs: list[tuple[str, str, str]] | None = None):
        from .config import RESONANCE_PAIRS as DEFAULT_PAIRS

        self._pairs = resonance_pairs or DEFAULT_PAIRS

    def validate(
        self,
        orchestrator: SignalOrchestrator,
        symbol: str,
        signal_names: list[str] | None = None,
        end_date: str | None = None,
        strength_threshold: float = 0.3,
    ) -> list[ResonanceResult]:
        results: list[ResonanceResult] = []

        needed = set()
        for a, b, _ in self._pairs:
            if signal_names is None or (a in signal_names and b in signal_names):
                needed.add(a)
                needed.add(b)

        if not needed:
            return results

        signal_map = orchestrator.detect_all(
            [symbol], signal_names=list(needed), end_date=end_date
        )
        symbol_results = signal_map.get(symbol, [])

        dir_map: dict[str, str] = {}
        str_map: dict[str, float] = {}
        detail_map: dict[str, dict] = {}
        for r in symbol_results:
            if r.strength >= strength_threshold:
                dir_map[r.signal_name] = r.direction
                str_map[r.signal_name] = r.strength
                detail_map[r.signal_name] = {
                    "direction": r.direction,
                    "strength": r.strength,
                    "signal_type": r.signal_type,
                    "date": str(r.date) if r.date else "",
                    "metadata": r.metadata,
                }

        for sig_a, sig_b, desc in self._pairs:
            if signal_names is not None and (
                sig_a not in signal_names or sig_b not in signal_names
            ):
                continue

            dir_a = dir_map.get(sig_a)
            dir_b = dir_map.get(sig_b)

            if dir_a is None or dir_b is None:
                continue

            str_a = str_map.get(sig_a, 0.0)
            str_b = str_map.get(sig_b, 0.0)

            if dir_a == dir_b and dir_a in ("buy", "sell"):
                combined = (str_a + str_b) / 2.0
                results.append(
                    ResonanceResult(
                        pair_name=f"{sig_a}+{sig_b}",
                        signal_a=sig_a,
                        signal_b=sig_b,
                        direction=dir_a,
                        confidence=combined,
                        description=desc,
                        detail_a=detail_map.get(sig_a, {}),
                        detail_b=detail_map.get(sig_b, {}),
                    )
                )

        return results

    def validate_multi(
        self,
        orchestrator: SignalOrchestrator,
        symbols: list[str],
        signal_names: list[str] | None = None,
        end_date: str | None = None,
        strength_threshold: float = 0.3,
    ) -> dict[str, list[ResonanceResult]]:
        result_map: dict[str, list[ResonanceResult]] = {}
        for symbol in symbols:
            try:
                res = self.validate(
                    orchestrator, symbol, signal_names, end_date, strength_threshold
                )
                if res:
                    result_map[symbol] = res
            except Exception as e:
                logger.warning("Cross validation failed for %s: %s", symbol, e)
        return result_map
