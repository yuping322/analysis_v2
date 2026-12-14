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
    trend_direction: int = 0  # +1 上升趋势, -1 下跌趋势, 0 中性


@dataclass
class VolatilityGateState:
    """通用无量纲风险门控输出（无硬编码绝对阈值）。"""

    position_scale: float       # 连续仓位缩放系数 [min_scale, 1.0]
    vol_percentile: float       # 当前20日实现波动率在过去252日中的分位 [0, 1]
    trend_direction: int        # 长期趋势方向 (+1 上行 / -1 下行 / 0 中性)
    allow_long_mean_reversion: bool  # 下行趋势且高波动时禁止普通左侧抄底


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
        if atr_pct > 4.0 or bb_width > 0.3:
            regime = Regime.VOLATILE
        elif adx > 25 and bb_width < 0.1:
            regime = Regime.TRENDING
        elif adx < 15 and bb_width < 0.05:
            regime = Regime.QUIET
        elif adx > 20:
            regime = Regime.TRENDING
        else:
            regime = Regime.RANGING

        trend_dir = 0
        if len(closes) >= self.adx_window + 1:
            if avg_up > avg_dn * 1.15:
                trend_dir = 1
            elif avg_dn > avg_up * 1.15:
                trend_dir = -1

        return RegimeResult(
            regime=regime,
            adx=adx,
            bb_width=bb_width,
            atr_pct=atr_pct,
            window=window,
            trend_direction=trend_dir,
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


class VolatilityTargetGate:
    """通用无参数过拟合门控：基于滚动波动率分位 + 长期趋势方向的连续仓位缩放。

    第一性原理：
    - 不用绝对阈值（如 ATR>4%），改用 20 日波动率在过去 252 日中的相对分位；
    - 高波动期按目标波动率平滑降仓（Volatility Targeting）；
    - 长期均线斜率/位置向下时，平滑压低多头仓位并拦截普通左侧反转信号。
    """

    def __init__(
        self,
        vol_window: int = 20,
        rank_window: int = 252,
        trend_window: int = 60,
        target_ann_vol: float = 0.18,
        min_scale: float = 0.2,
    ):
        self.vol_window = vol_window
        self.rank_window = rank_window
        self.trend_window = trend_window
        self.target_ann_vol = target_ann_vol
        self.min_scale = min_scale

    def evaluate(self, closes: np.ndarray | list[float]) -> VolatilityGateState:
        arr = np.asarray(closes, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) < self.vol_window + 2:
            return VolatilityGateState(1.0, 0.5, 0, True)

        rets = np.diff(arr) / np.where(arr[:-1] > 0, arr[:-1], 1.0)
        n_r = len(rets)
        # 滚动 20 日年化波动率
        if n_r < self.vol_window:
            return VolatilityGateState(1.0, 0.5, 0, True)

        cur_vol = float(np.std(rets[-self.vol_window :], ddof=1) * np.sqrt(252.0))
        # 过去 rank_window 个交易日的滚动波动率分布
        hist_start = max(self.vol_window, n_r - self.rank_window)
        hist_vols = [
            float(np.std(rets[i - self.vol_window : i], ddof=1) * np.sqrt(252.0))
            for i in range(hist_start, n_r + 1)
        ]
        vol_pct = float(np.mean([v <= cur_vol for v in hist_vols])) if hist_vols else 0.5

        # 长期趋势方向
        t_win = min(self.trend_window, len(arr))
        ma_long = float(np.mean(arr[-t_win:]))
        if arr[-1] > ma_long * 1.005:
            trend_dir = 1
        elif arr[-1] < ma_long * 0.995:
            trend_dir = -1
        else:
            trend_dir = 0

        # 连续波动率目标缩放
        vol_scale = self.target_ann_vol / max(cur_vol, 1e-4)
        if trend_dir == -1:
            vol_scale *= 0.5
        elif trend_dir == 0:
            vol_scale *= 0.8
        pos_scale = float(np.clip(vol_scale, self.min_scale, 1.0))

        # 下行趋势且波动率处于高位（前 30%）时，禁止普通左侧均值回归接飞刀
        allow_mr = not (trend_dir == -1 and vol_pct >= 0.70)
        return VolatilityGateState(
            position_scale=pos_scale,
            vol_percentile=vol_pct,
            trend_direction=trend_dir,
            allow_long_mean_reversion=allow_mr,
        )
