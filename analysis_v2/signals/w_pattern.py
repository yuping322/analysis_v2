"""
W底形态检测信号

基于横盘+波动率扩张+多浪反转的底部形态检测。
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from ..indicators.pattern_detection import WPatternParams, detect_w_pattern
from .base import SignalBase


class WPatternSignal(SignalBase):
    """W底/N浪底部反转形态信号。

    使用示例:
        signal = WPatternSignal(range_pct=0.20, entry_mode="pullback")
        result = signal.detect("000001.SZ")
    """

    name = "w_pattern"
    signal_type = "pattern"
    description = "W底形态检测信号（横盘→一浪反弹→二浪回踩→突破）"
    tags: ClassVar[list[str]] = ["pattern", "reversal", "bottom"]
    param_grid: ClassVar[dict[str, list]] = {
        "range_pct": [0.15, 0.20, 0.25],
        "entry_mode": ["breakout", "wave2_confirm", "pullback"],
        "max_waves": [2, 3],
    }

    def __init__(
        self,
        consolidation_window: int = 60,
        range_pct: float = 0.20,
        vol_ratio: float = 1.5,
        wave1_rebound_min: float = 0.05,
        wave2_low_tolerance: float = 0.010,
        entry_mode: str = "pullback",
        max_waves: int = 2,
        no_vol_expand: bool = False,
        min_efficiency_ratio: float = 0.0,
        min_entry_volume_ratio: float = 0.0,
        max_distance_to_high_60: float = 1.0,
        skip_limit_up: bool = False,
        data_source=None,
    ):
        super().__init__(data_source)
        self.params = WPatternParams(
            consolidation_window=consolidation_window,
            range_pct=range_pct,
            vol_ratio=vol_ratio,
            wave1_rebound_min=wave1_rebound_min,
            wave2_low_tolerance=wave2_low_tolerance,
            entry_mode=entry_mode,
            max_waves=max_waves,
            no_vol_expand=no_vol_expand,
            min_efficiency_ratio=min_efficiency_ratio,
            min_entry_volume_ratio=min_entry_volume_ratio,
            max_distance_to_high_60=max_distance_to_high_60,
            skip_limit_up=skip_limit_up,
        )

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date)
        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = detect_w_pattern(df, self.params)
        if signals.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        return pd.DataFrame(
            {
                "date": signals["date"],
                "type": "w_pattern",
                "direction": "long",
                "strength": _compute_strength(signals),
                "metadata": [
                    {
                        "entry_price": row["close"],
                        "wave1_low": row["wave1_low"],
                        "wave_n_low": row["wave_n_low"],
                        "wave_n_high": row["wave_n_high"],
                        "n_waves": row["n_waves"],
                        "range_pct": row["range_pct"],
                        "vol_ratio": row["vol_ratio"],
                    }
                    for _, row in signals.iterrows()
                ],
            }
        )


def _compute_strength(signals: pd.DataFrame) -> pd.Series:
    """基于因子值计算信号强度评分 (0~1)。"""
    strength = pd.Series(0.5, index=signals.index)

    # 横盘强度: range_pct 越小越强
    if "range_pct" in signals.columns:
        rp = signals["range_pct"].clip(lower=0.01, upper=0.50)
        strength = strength * 0.4 + (1.0 - rp / 0.50).clip(0, 1) * 0.3

    # vol 扩张比
    if "vol_ratio" in signals.columns:
        vr = signals["vol_ratio"].clip(lower=0, upper=3)
        strength = strength + (vr / 3.0).clip(0, 1) * 0.2

    # 反弹幅度
    if "wave_n_rebound" in signals.columns:
        rb = signals["wave_n_rebound"].clip(lower=0, upper=0.50)
        strength = strength + (rb / 0.50).clip(0, 1) * 0.2

    # N浪: 更多浪 = 更扎实的底部
    if "n_waves" in signals.columns:
        waves_norm = (signals["n_waves"] - 2).clip(0, 3) / 3.0
        strength = strength + waves_norm * 0.1

    return strength.clip(0, 1)
