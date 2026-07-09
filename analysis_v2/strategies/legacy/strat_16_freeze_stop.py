"""Strategy #16 — freeze-stop: zt_count<30 → 停手。

Migrated from testlixingren/strategies/smallcap_defense/smallcap_freeze_stop.py.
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
DEFAULT_ZT_THRESHOLD = 30

__all__ = ["Strat16_FreezeStop"]


class Strat16_FreezeStop(BaseStrategy):
    name = "Strat16_FreezeStop"
    version = "1.0.0"
    description = (
        "Small-cap value + zt_count<%d halt trading. "
        "Migrated from smallcap_freeze_stop.py." % DEFAULT_ZT_THRESHOLD
    )
    tags = ["small-cap", "value", "zt-gate", "freeze-stop"]
    author = "testlixingren → analysis_v2.ml"

    def __init__(
        self,
        hold_num: int = DEFAULT_HOLD_NUM,
        zt_threshold: int = DEFAULT_ZT_THRESHOLD,
        min_cap: float = 15.0,
        max_cap: float = 60.0,
        max_pb: float = 1.5,
        max_pe: float = 20.0,
        cap_low_pct: float = 0.30,
    ):
        self.hold_num = hold_num
        self.zt_threshold = zt_threshold
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pb = max_pb
        self.max_pe = max_pe
        self.cap_low_pct = cap_low_pct

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat16 init: caps=[%.1f,%.1f] PB<%.2f PE<%.1f hold=%d zt_threshold=%d",
            self.min_cap,
            self.max_cap,
            self.max_pb,
            self.max_pe,
            self.hold_num,
            self.zt_threshold,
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
        if zt < self.zt_threshold:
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
                "zt_threshold": self.zt_threshold,
                "min_cap": self.min_cap,
                "max_cap": self.max_cap,
                "max_pb": self.max_pb,
                "max_pe": self.max_pe,
                "cap_low_pct": self.cap_low_pct,
            }
        )
        return cfg
