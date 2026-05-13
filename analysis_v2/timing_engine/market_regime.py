from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class Regime(Enum):
    TRENDING = "trending"
    RANGING = "ranging"
    VOLATILE = "volatile"
    QUIET = "quiet"


@dataclass
class RegimeResult:
    regime: Regime
    adx: float
    bb_width: float
    atr_pct: float
    window: int


TRENDING_SIGNALS = [
    "ma_cross",
    "ema_cross",
    "golden_cross",
    "death_cross",
    "super_trend",
    "adx_trend",
    "dmi_cross",
    "donchian",
    "intraday_breakout",
    "breakout",
]

RANGING_SIGNALS = [
    "rsi_signal",
    "boll_breakout",
    "doji",
    "hammer",
    "support_bounce",
    "resistance_break",
    "pivot_points",
    "vwap",
    "intraday_mtf",
]

VOLATILE_SIGNALS = [
    "volume_breakout",
    "volume_climax",
    "vol_regime",
    "tail_risk",
    "intraday_momentum",
    "intraday_volume_spike",
    "minute_volume_breakout",
    "minute_macd",
]

REGIME_MAP: dict[Regime, list[str]] = {
    Regime.TRENDING: TRENDING_SIGNALS,
    Regime.RANGING: RANGING_SIGNALS,
    Regime.VOLATILE: VOLATILE_SIGNALS,
    Regime.QUIET: [],
}


class RegimeDetector:
    def __init__(self, adx_window: int = 14, bb_window: int = 20, atr_window: int = 14):
        self.adx_window = adx_window
        self.bb_window = bb_window
        self.atr_window = atr_window

    def detect(self, bars: list[dict], window: int = 14) -> RegimeResult:
        if len(bars) < max(self.adx_window, self.bb_window, self.atr_window) + 5:
            return RegimeResult(Regime.RANGING, 0, 0, 0, window)

        closes = np.array([b["close"] for b in bars])
        highs = np.array([b.get("high", b["close"]) for b in bars])
        lows = np.array([b.get("low", b["close"]) for b in bars])

        if len(closes) < self.adx_window + 1:
            return RegimeResult(Regime.RANGING, 0, 0, 0, window)

        # ATR
        tr = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(
                np.abs(highs[1:] - closes[:-1]),
                np.abs(lows[1:] - closes[:-1]),
            ),
        )
        atr = float(np.mean(tr[-self.atr_window :]))
        atr_pct = atr / closes[-1] * 100

        # Bollinger width
        if len(closes) >= self.bb_window:
            mid = np.mean(closes[-self.bb_window :])
            std = np.std(closes[-self.bb_window :])
            bb_width = 4 * std / mid if mid > 0 else 999
        else:
            bb_width = 0

        # Simple ADX proxy: average of directional movement
        if len(closes) >= self.adx_window + 1:
            up = np.diff(closes)
            up_gain = np.maximum(up, 0)
            dn_loss = np.maximum(-up, 0)
            avg_up = np.mean(up_gain[-self.adx_window :])
            avg_dn = np.mean(dn_loss[-self.adx_window :])
            total = avg_up + avg_dn
            adx = (abs(avg_up - avg_dn) / total * 100) if total > 0 else 0
        else:
            adx = 0

        # Classify
        # Volatile: high ATR% (>4%) indicates high daily range
        # Also check BB for extreme cases (BB > 0.3 = >7.5% std, very rare)
        if atr_pct > 4.0:
            regime = Regime.VOLATILE
        elif bb_width > 0.3:
            regime = Regime.VOLATILE
        elif adx > 25 and bb_width < 0.1:
            regime = Regime.TRENDING
        elif adx < 15 and bb_width < 0.05:
            regime = Regime.QUIET
        elif adx > 20:
            regime = Regime.TRENDING
        else:
            regime = Regime.RANGING

        return RegimeResult(
            regime=regime, adx=adx, bb_width=bb_width, atr_pct=atr_pct, window=window
        )

    @staticmethod
    def get_active_signals(regime: Regime) -> list[str]:
        return REGIME_MAP.get(regime, [])

    @staticmethod
    def print_regime(rr: RegimeResult, active: list[str]) -> None:
        print(
            f"  市场状态: {rr.regime.value.upper():>10s}  "
            f"ADX={rr.adx:.1f}  BB={rr.bb_width:.3f}  "
            f"ATR%={rr.atr_pct:.2f}%  "
            f"激活信号: {len(active)}"
        )
