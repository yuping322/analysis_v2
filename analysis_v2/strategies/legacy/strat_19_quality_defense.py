"""Strategy #19 — quality defense: ROE>8 / debt_ratio<0.6 / cash_quality>0.8.

Migrated from testlixingren/strategies/smallcap_defense/smallcap_quality_defense.py.
"""

from __future__ import annotations

import logging

import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy
from analysis_v2.factors.smallcap_value import small_cap_value_universe

logger = logging.getLogger(__name__)

DEFAULT_HOLD_NUM = 15
DEFAULT_MIN_ROE = 8.0
DEFAULT_MAX_DEBT_RATIO = 0.6
DEFAULT_MIN_CASH_QUALITY = 0.8

__all__ = ["Strat19_QualityDefense"]


class Strat19_QualityDefense(BaseStrategy):
    name = "Strat19_QualityDefense"
    version = "1.0.0"
    description = (
        "Small-cap quality: caps=[15,60] ROE>8%% debt<0.6 "
        "cash_quality>0.8. "
        "Migrated from smallcap_quality_defense.py."
    )
    tags = ["small-cap", "quality", "roe", "debt", "cash-flow"]
    author = "testlixingren → analysis_v2.ml"

    def __init__(
        self,
        hold_num: int = DEFAULT_HOLD_NUM,
        min_roe: float = DEFAULT_MIN_ROE,
        max_debt_ratio: float = DEFAULT_MAX_DEBT_RATIO,
        min_cash_quality: float = DEFAULT_MIN_CASH_QUALITY,
        min_cap: float = 15.0,
        max_cap: float = 60.0,
        max_pe: float = 100.0,
        cap_low_pct: float = 0.30,
    ):
        self.hold_num = hold_num
        self.min_roe = min_roe
        self.max_debt_ratio = max_debt_ratio
        self.min_cash_quality = min_cash_quality
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pe = max_pe
        self.cap_low_pct = cap_low_pct

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat19 init: caps=[%.1f,%.1f] ROE>%.1f%% debt<%.2f cash>%.2f hold=%d",
            self.min_cap,
            self.max_cap,
            self.min_roe,
            self.max_debt_ratio,
            self.min_cash_quality,
            self.hold_num,
        )

    def generate_signals(self, factor, **kwargs):
        mcap_panel = kwargs.get("mcap_panel")
        roe_panel = kwargs.get("roe_panel")
        pe_panel = kwargs.get("pe_panel")
        debt_ratio_panel = kwargs.get("debt_ratio_panel")
        cash_quality_panel = kwargs.get("cash_quality_panel")
        signals = pd.Series(0.0, index=factor.index)
        if any(
            p is None
            for p in [
                mcap_panel,
                roe_panel,
                pe_panel,
                debt_ratio_panel,
                cash_quality_panel,
            ]
        ):
            return signals
        universe = small_cap_value_universe(
            mcap_panel,
            pb=None,
            pe=pe_panel,
            max_pe=self.max_pe,
            cap_low_pct=self.cap_low_pct,
            min_cap=self.min_cap,
            max_cap=self.max_cap,
        )
        if len(universe) < 5:
            return signals
        candidates = roe_panel.reindex(universe).dropna()
        candidates = candidates[candidates > self.min_roe]
        if len(candidates) < 5:
            return signals
        debt = debt_ratio_panel.reindex(candidates.index).dropna()
        debt = debt[debt < self.max_debt_ratio]
        cash = cash_quality_panel.reindex(debt.index).dropna()
        cash = cash[cash > self.min_cash_quality]
        if len(cash) < 5:
            return signals
        combined = pd.DataFrame(
            {
                "roe": roe_panel[cash.index],
                "cash_quality": cash_quality_panel[cash.index],
            }
        ).dropna()
        if combined.empty:
            return signals
        combined = combined.sort_values(
            ["roe", "cash_quality"], ascending=[False, False]
        )
        n_take = min(self.hold_num, len(combined))
        selected = combined.iloc[:n_take].index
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
                "max_debt_ratio": self.max_debt_ratio,
                "min_cash_quality": self.min_cash_quality,
                "min_cap": self.min_cap,
                "max_cap": self.max_cap,
                "max_pe": self.max_pe,
                "cap_low_pct": self.cap_low_pct,
            }
        )
        return cfg
