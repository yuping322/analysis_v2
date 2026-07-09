"""Strategy #15 — low-pb small-cap baseline (PB<1.5 / PE<20, hold=15).

参数化 hold_num，替代原始仓库中 low_pb_defense + v2_{5,8,10,12}hold 变体。

Migrated from testlixingren/strategies/smallcap_defense/smallcap_low_pb_defense.py.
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

__all__ = ["Strat15_LowPBBaseline"]


class Strat15_LowPBBaseline(BaseStrategy):
    name = "Strat15_LowPBBaseline"
    version = "1.0.0"
    description = (
        "Small-cap low-PB baseline: caps=[15,60] PB<1.5 PE<20. "
        "hold_num 参数化(5/8/10/12/15). "
        "Migrated from smallcap_low_pb_defense.py + v2_*hold.py."
    )
    tags = ["small-cap", "value", "low-pb", "baseline"]
    author = "testlixingren → analysis_v2.ml"

    def __init__(
        self,
        hold_num: int = DEFAULT_HOLD_NUM,
        min_cap: float = 15.0,
        max_cap: float = 60.0,
        max_pb: float = 1.5,
        max_pe: float = 20.0,
        cap_low_pct: float = 0.30,
    ):
        self.hold_num = hold_num
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pb = max_pb
        self.max_pe = max_pe
        self.cap_low_pct = cap_low_pct

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat15 init: caps=[%.1f,%.1f] PB<%.2f PE<%.1f hold=%d",
            self.min_cap,
            self.max_cap,
            self.max_pb,
            self.max_pe,
            self.hold_num,
        )

    def generate_signals(self, factor, **kwargs):
        mcap_panel = kwargs.get("mcap_panel")
        pb_panel = kwargs.get("pb_panel")
        pe_panel = kwargs.get("pe_panel")
        signals = pd.Series(0.0, index=factor.index)
        if mcap_panel is None or pb_panel is None or pe_panel is None:
            return signals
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
        signals.loc[signals.index.intersection(selected)] = 1.0
        return signals

    def get_weights(self, signals, **kwargs):
        selected = signals[signals > 0]
        weights = signals.copy() * 0.0
        if selected.empty:
            return weights
        w = 1.0 / len(selected)
        weights.loc[selected.index] = w
        return weights

    def to_config(self):
        cfg = super().to_config()
        cfg.update(
            {
                "hold_num": self.hold_num,
                "min_cap": self.min_cap,
                "max_cap": self.max_cap,
                "max_pb": self.max_pb,
                "max_pe": self.max_pe,
                "cap_low_pct": self.cap_low_pct,
            }
        )
        return cfg
