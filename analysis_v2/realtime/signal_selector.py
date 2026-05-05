from __future__ import annotations
import json, logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

@dataclass
class SignalSlot:
    name: str
    hit_rate: float
    n_events: int
    optimal_percentile: float
    sharpe: float
    tier: str  # predictive | anti | noise | rare
    weight: float = 1.0

    @property
    def is_active(self) -> bool:
        return self.tier == "predictive"


@dataclass
class GoldenSignals:
    minute: List[SignalSlot] = field(default_factory=list)
    daily: List[SignalSlot] = field(default_factory=list)

    @property
    def active_minute(self) -> List[str]:
        return [s.name for s in self.minute if s.is_active]

    @property
    def active_daily(self) -> List[str]:
        return [s.name for s in self.daily if s.is_active]

    @property
    def weight_map(self) -> Dict[str, float]:
        m = {}
        for s in self.minute + self.daily:
            m[s.name] = s.weight
        return m


def classify_tier(hr: float, n: int) -> str:
    if n >= 5 and hr >= 0.55:
        return "predictive"
    if n >= 5 and hr < 0.45:
        return "anti"
    if n < 3:
        return "rare"
    return "noise"


class SignalSelector:
    def __init__(self, calibration_path: Optional[str] = None):
        self._calibration: Dict = {}
        if calibration_path:
            with open(calibration_path) as f:
                self._calibration = json.load(f)

    def load_calibration(self, data: Dict) -> None:
        self._calibration = data

    def select(self, min_events: int = 5) -> GoldenSignals:
        minute_names = [
            "vwap", "intraday_momentum", "volume_profile", "intraday_breakout",
            "intraday_mtf", "minute_ma_cross", "minute_rsi", "minute_macd",
            "minute_bollinger_breakout", "minute_volume_breakout",
        ]
        daily_names = [
            "ma_cross", "ema_cross", "macd_cross", "vmacd_cross",
            "adx_trend", "dmi_cross", "sar_reversal", "super_trend",
            "aroon_signal", "donchian", "breakout", "bollinger_breakout",
            "volume_breakout", "high_low_signal", "rsi_divergence",
            "macd_divergence", "rsi_signal", "bias_extreme", "kdj_signal",
            "cci_signal", "obv_divergence", "mfi_extreme", "volume_climax",
            "golden_cross", "death_cross",
            "doji", "hammer", "engulfing", "morning_star", "evening_star",
            "support_bounce", "resistance_break", "pivot_point",
            "vol_regime", "rvol_signal", "vol_breakout", "tail_risk",
            "advance_decline", "mcclellan_osc", "stocks_above_ma",
            "new_high_low_ratio", "crowding_ratio", "gisi_signal",
            "mtf_rsi", "mtf_macd",
        ]

        def _build_slot(name: str) -> SignalSlot:
            c = self._calibration.get(name, {})
            hr = c.get("hit_rate_1", 0.5)
            n = c.get("n_events", 0)
            pct = c.get("optimal_percentile", 0.5)
            s = c.get("sharpe_1", 0.0)
            tier = classify_tier(hr, n)
            w = 1.5 if tier == "predictive" else (0.5 if tier == "anti" else 1.0)
            return SignalSlot(name=name, hit_rate=hr, n_events=n,
                              optimal_percentile=pct, sharpe=s, tier=tier, weight=w)

        return GoldenSignals(
            minute=[_build_slot(n) for n in minute_names],
            daily=[_build_slot(n) for n in daily_names],
        )

    @staticmethod
    def print_golden(gs: GoldenSignals) -> None:
        lines = [
            f"\n{'='*70}",
            f"  Golden Signal List",
            f"{'='*70}",
            f"  {'信号名':<28s} {'级别':>10s} {'命中率':>8s} {'事件数':>8s} {'权重':>6s}",
            f"  {'-'*26:<28s} {'-'*8:>10s} {'-'*6:>8s} {'-'*6:>8s} {'-'*4:>6s}",
        ]
        for sig in gs.minute + gs.daily:
            lines.append(
                f"  {sig.name:<28s} {sig.tier:>10s} {sig.hit_rate:>7.1%} {sig.n_events:>7d} {sig.weight:>5.1f}"
            )
        active = [s.name for s in gs.minute if s.is_active]
        lines.append("")
        lines.append(f"  Active minute signals ({len(active)}): {', '.join(active)}")
        lines.append(f"{'='*70}")
        print("\n".join(lines))
