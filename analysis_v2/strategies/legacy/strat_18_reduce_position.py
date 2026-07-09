"""Strategy #18 — reduce-position: zt 30-50 → 50% position.

Migrated from testlixingren/strategies/smallcap_defense/smallcap_reduce_position.py.
"""

from __future__ import annotations

import logging

import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy
from analysis_v2.factors.smallcap_value import (
    small_cap_value_universe,
    value_score_per_day,
)

logger = logging.getLogger(__name__)

DEFAULT_HOLD_NUM = 15
DEFAULT_ZT_LOW = 30
DEFAULT_ZT_HIGH = 50
DEFAULT_REDUCED_RATIO = 0.5

__all__ = ["Strat18_ReducePosition"]


class Strat18_ReducePosition(BaseStrategy):
    name = "Strat18_ReducePosition"
    version = "1.0.0"
    description = (
        "Small-cap value + zt 30-50 → 50%% position; "
        "zt>=50 → full position. "
        "Migrated from smallcap_reduce_position.py."
    )
    tags = ["small-cap", "value", "zt-gate", "reduce-position"]
    author = "testlixingren → analysis_v2.ml"

    def __init__(
        self,
        hold_num: int = DEFAULT_HOLD_NUM,
        zt_low: int = DEFAULT_ZT_LOW,
        zt_high: int = DEFAULT_ZT_HIGH,
        reduced_ratio: float = DEFAULT_REDUCED_RATIO,
        min_cap: float = 15.0,
        max_cap: float = 60.0,
        max_pb: float = 1.5,
        max_pe: float = 20.0,
        cap_low_pct: float = 0.30,
    ):
        self.hold_num = hold_num
        self.zt_low = zt_low
        self.zt_high = zt_high
        self.reduced_ratio = reduced_ratio
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pb = max_pb
        self.max_pe = max_pe
        self.cap_low_pct = cap_low_pct

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat18 init: caps=[%.1f,%.1f] PB<%.2f PE<%.1f "
            "hold=%d zt=[%d,%d] reduced=%.0f%%",
            self.min_cap,
            self.max_cap,
            self.max_pb,
            self.max_pe,
            self.hold_num,
            self.zt_low,
            self.zt_high,
            self.reduced_ratio * 100,
        )

    def generate_signals(self, factor, **kwargs):
        mcap_panel = kwargs.get("mcap_panel")
        pb_panel = kwargs.get("pb_panel")
        pe_panel = kwargs.get("pe_panel")
        zt_count = kwargs.get("zt_count", 999)
        signals = pd.Series(0.0, index=factor.index)
        if mcap_panel is None or pb_panel is None or pe_panel is None:
            return signals
        try:
            zt = int(zt_count)
        except (TypeError, ValueError):
            zt = 999
        universe = small_cap_value_universe(
            mcap_panel,
            pb_panel,
            pe_panel,
            min_cap=self.min_cap,
            max_cap=self.max_cap,
            max_pb=self.max_pb,
            max_pe=self.max_pe,
            cap_low_pct=self.cap_low_pct,
        )
        if len(universe) < 5:
            return signals
        score = value_score_per_day(pb_panel[universe], pe_panel[universe]).dropna()
        if score.empty:
            return signals
        n_take = min(self.hold_num, len(score))
        selected = score.sort_values().iloc[:n_take].index
        signals.loc[signals.index.intersection(selected)] = (
            self.reduced_ratio if self.zt_low <= zt < self.zt_high else 1.0
        )
        return signals

    def get_weights(self, signals, **kwargs):
        selected = signals[signals > 0]
        weights = signals.copy() * 0.0
        if selected.empty:
            return weights
        total_w = signals[signals > 0].sum()
        if total_w <= 0:
            return weights
        for s in selected.index:
            weights.loc[s] = signals.loc[s] / total_w
        return weights

    def to_config(self):
        cfg = super().to_config()
        cfg.update(
            {
                "hold_num": self.hold_num,
                "zt_low": self.zt_low,
                "zt_high": self.zt_high,
                "reduced_ratio": self.reduced_ratio,
                "min_cap": self.min_cap,
                "max_cap": self.max_cap,
                "max_pb": self.max_pb,
                "max_pe": self.max_pe,
                "cap_low_pct": self.cap_low_pct,
            }
        )
        return cfg
