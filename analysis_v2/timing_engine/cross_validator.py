"""CrossValidator - 共振信号检测 for real-time market timing engine."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class ResonanceResult:
    pair_name: str
    signal_a: str
    signal_b: str
    direction: str
    confidence: float
    description: str = ""
    detail_a: Dict[str, Any] = field(default_factory=dict)
    detail_b: Dict[str, Any] = field(default_factory=dict)


class CrossValidator:

    def __init__(self, resonance_pairs: Optional[List[Tuple[str, str, str]]] = None):
        from .config import RESONANCE_PAIRS as DEFAULT_PAIRS
        self._pairs = resonance_pairs or DEFAULT_PAIRS

    def validate(self, orchestrator: Any, symbol: str,
                 signal_names: Optional[List[str]] = None,
                 end_date: Optional[str] = None,
                 strength_threshold: float = 0.3) -> List[ResonanceResult]:
        results: List[ResonanceResult] = []

        needed = set()
        for a, b, _ in self._pairs:
            if signal_names is None or (a in signal_names and b in signal_names):
                needed.add(a)
                needed.add(b)

        if not needed:
            return results

        signal_map = orchestrator.detect_all([symbol], signal_names=list(needed), end_date=end_date)
        symbol_results = signal_map.get(symbol, [])

        dir_map: Dict[str, str] = {}
        str_map: Dict[str, float] = {}
        detail_map: Dict[str, Dict] = {}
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
            if signal_names is not None and (sig_a not in signal_names or sig_b not in signal_names):
                continue

            dir_a = dir_map.get(sig_a)
            dir_b = dir_map.get(sig_b)

            if dir_a is None or dir_b is None:
                continue

            str_a = str_map.get(sig_a, 0.0)
            str_b = str_map.get(sig_b, 0.0)

            if dir_a == dir_b and dir_a in ("buy", "sell"):
                combined = (str_a + str_b) / 2.0
                results.append(ResonanceResult(
                    pair_name=f"{sig_a}+{sig_b}",
                    signal_a=sig_a,
                    signal_b=sig_b,
                    direction=dir_a,
                    confidence=combined,
                    description=desc,
                    detail_a=detail_map.get(sig_a, {}),
                    detail_b=detail_map.get(sig_b, {}),
                ))

        return results

    def validate_multi(self, orchestrator: Any, symbols: List[str],
                       signal_names: Optional[List[str]] = None,
                       end_date: Optional[str] = None,
                       strength_threshold: float = 0.3) -> Dict[str, List[ResonanceResult]]:
        result_map: Dict[str, List[ResonanceResult]] = {}
        for symbol in symbols:
            try:
                res = self.validate(orchestrator, symbol, signal_names, end_date, strength_threshold)
                if res:
                    result_map[symbol] = res
            except Exception as e:
                logger.warning("Cross validation failed for %s: %s", symbol, e)
        return result_map
