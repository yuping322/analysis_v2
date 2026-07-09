"""Strategy #14 — smallcap v2: ROE>6 / PB<2.5 / PE<30, hold=8.

Migrated from testlixingren/strategies/smallcap_defense/smallcap_defense_v2.py.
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

DEFAULT_HOLD_NUM = 8
DEFAULT_MIN_ROE = 6.0

__all__ = ["Strat14_SmallCapV2"]


class Strat14_SmallCapV2(BaseStrategy):
    name = "Strat14_SmallCapV2"
    version = "1.0.0"
    description = (
        "Small-cap v2: caps=[15,60] PB<2.5 PE<30 ROE>6%% "
        "hold=8. Migrated from smallcap_defense_v2.py."
    )
    tags = ["small-cap", "value", "roe", "v2"]
    author = "testlixingren → analysis_v2.ml"

    def __init__(
        self,
        hold_num: int = DEFAULT_HOLD_NUM,
        min_roe: float = DEFAULT_MIN_ROE,
        min_cap: float = 15.0,
        max_cap: float = 60.0,
        max_pb: float = 2.5,
        max_pe: float = 30.0,
        cap_low_pct: float = 0.30,
    ):
        self.hold_num = hold_num
        self.min_roe = min_roe
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pb = max_pb
        self.max_pe = max_pe
        self.cap_low_pct = cap_low_pct

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat14 init: caps=[%.1f,%.1f] PB<%.2f PE<%.1f ROE>%.1f%% hold=%d",
            self.min_cap,
            self.max_cap,
            self.max_pb,
            self.max_pe,
            self.min_roe,
            self.hold_num,
        )

    def generate_signals(self, factor, **kwargs):
        mcap_panel = kwargs.get("mcap_panel")
        pb_panel = kwargs.get("pb_panel")
        pe_panel = kwargs.get("pe_panel")
        roe_panel = kwargs.get("roe_panel")
        signals = pd.Series(0.0, index=factor.index)
        if (
            mcap_panel is None
            or pb_panel is None
            or pe_panel is None
            or roe_panel is None
        ):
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
        roe_pass = roe_panel.reindex(universe).dropna()
        roe_pass = roe_pass[roe_pass > self.min_roe]
        if len(roe_pass) < 5:
            return signals
        score = value_score_per_day(
            pb_panel[roe_pass.index], pe_panel[roe_pass.index]
        ).dropna()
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
                "min_roe": self.min_roe,
                "min_cap": self.min_cap,
                "max_cap": self.max_cap,
                "max_pb": self.max_pb,
                "max_pe": self.max_pe,
                "cap_low_pct": self.cap_low_pct,
            }
        )
        return cfg
