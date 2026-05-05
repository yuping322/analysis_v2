"""
批量信号执行编排器
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import logging
import pandas as pd

from ..signals import SignalDetector
from ..signals import (
    MACrossSignal, MACDSignal, RSISignal, EMACrossSignal, VMACDCrossSignal,
    BreakoutSignal, BollingerBreakoutSignal, VolumeBreakoutSignal, HighLowSignal,
    RSIDivergenceSignal, MACDDivergenceSignal,
    BIASExtremeSignal, KDJSignal, WRSignal, CCISignal,
    ADXTrendSignal, DMICrossSignal, SARReversalSignal, TRIXSignal,
    AroonSignal, SuperTrendSignal, IchimokuSignal, DonchianChannelSignal,
    OBVDivergenceSignal, MFIExtremeSignal, CMFSignal,
    VolumePriceTrendSignal, AccumDistSignal, VolumeClimaxSignal,
    VolumeRatioSignal, TurnoverAnomalySignal,
    GoldenCrossSignal, DeathCrossSignal,
    DojiSignal, HammerSignal, EngulfingSignal,
    MorningStarSignal, EveningStarSignal,
    SupportBounceSignal, ResistanceBreakSignal, PivotPointSignal,
    VolatilityRegimeSignal, VIXStyleSignal, VolatilityTermSignal,
    RVOLSignal, VolatilityBreakoutSignal, TailRiskSignal,
    AdvanceDeclineSignal, McClellanOscSignal, StocksAboveMASignal,
    NewHighLowRatioSignal,
    CrowdingRatioSignal, GISISignal,
    RegimeVolatilitySignal, RegimeTrendSignal,
    MTFRSISignal, MTFMACDSignal,
    EnsembleSignal, MultiSignalConfirmSignal,
)

logger = logging.getLogger(__name__)


@dataclass
class SignalResult:
    symbol: str
    signal_name: str
    signal_type: str
    direction: str
    strength: float
    date: Any
    metadata: Dict[str, Any] = field(default_factory=dict)


class SignalOrchestrator:

    def __init__(self, detector=None, signal_weights: Optional[Dict[str, float]] = None):
        self._detector = detector
        self._signal_weights = signal_weights or {}

    def _ensure_detector(self):
        if self._detector is not None:
            return
        detector = SignalDetector()
        instances = [
            MACrossSignal(5, 20), EMACrossSignal(12, 26), MACDSignal(), VMACDCrossSignal(),
            RSISignal(), BreakoutSignal(), BollingerBreakoutSignal(), VolumeBreakoutSignal(),
            HighLowSignal(), RSIDivergenceSignal(), MACDDivergenceSignal(),
            BIASExtremeSignal(), KDJSignal(), WRSignal(), CCISignal(),
            ADXTrendSignal(), DMICrossSignal(), SARReversalSignal(), TRIXSignal(),
            AroonSignal(), SuperTrendSignal(), IchimokuSignal(), DonchianChannelSignal(),
            OBVDivergenceSignal(), MFIExtremeSignal(), CMFSignal(),
            VolumePriceTrendSignal(), AccumDistSignal(), VolumeClimaxSignal(),
            VolumeRatioSignal(), TurnoverAnomalySignal(),
            GoldenCrossSignal(), DeathCrossSignal(),
            DojiSignal(), HammerSignal(), EngulfingSignal(),
            MorningStarSignal(), EveningStarSignal(),
            SupportBounceSignal(), ResistanceBreakSignal(), PivotPointSignal(),
            VolatilityRegimeSignal(), VIXStyleSignal(), VolatilityTermSignal(),
            RVOLSignal(), VolatilityBreakoutSignal(), TailRiskSignal(),
            AdvanceDeclineSignal(), McClellanOscSignal(), StocksAboveMASignal(),
            NewHighLowRatioSignal(),
            CrowdingRatioSignal(), GISISignal(),
            RegimeVolatilitySignal(), RegimeTrendSignal(),
            MTFRSISignal(), MTFMACDSignal(),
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
                    logger.debug("Signal %s failed for %s: %s", name, symbol, e)
        else:
            try:
                df = self.detector.detect_all(symbol, end_date)
                if df is not None and not df.empty:
                    for _, row in df.iterrows():
                        name = str(row.get("signal_name", "unknown"))
                        results.append(self._row_to_result(row, name, symbol))
            except Exception as e:
                logger.warning("detect_all failed for %s: %s", symbol, e)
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

    def get_weight(self, signal_name: str) -> float:
        return self._signal_weights.get(signal_name, 1.0)
