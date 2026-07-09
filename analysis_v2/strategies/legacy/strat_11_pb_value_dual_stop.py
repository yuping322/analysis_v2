"""Strategy #11 - PB-value small-cap with dual stop-loss.

Migrated from testlixingren/strategies/smallcap_defense/smallcap_defense_v3.py.
"""

from __future__ import annotations
import logging
from typing import Any
import pandas as pd
from analysis_v2.backtesting.strategies.base import BaseStrategy
from analysis_v2.strategies.legacy.strat_12_breadth_gated_position import (
    small_cap_value_universe,
    value_score,
    DEFAULT_MIN_CAP,
    DEFAULT_MAX_CAP,
    DEFAULT_MAX_PB,
    DEFAULT_MAX_PE,
)

logger = logging.getLogger(__name__)

DEFAULT_HOLD_NUM = 15
DEFAULT_INDIV_STOP = -0.15
DEFAULT_PORT_STOP = -0.20

__all__ = [
    "Strat11_PBValue_DualStop",
    "individual_stop_loss_mask",
    "portfolio_stop_loss_triggered",
]


def individual_stop_loss_mask(
    entry_prices, current_prices, threshold=DEFAULT_INDIV_STOP
):
    if not entry_prices:
        return pd.Series(False, index=current_prices.index)
    rows = []
    for sym in current_prices.index:
        ep = entry_prices.get(sym)
        cp = current_prices.get(sym)
        if ep is None or cp is None or pd.isna(cp) or pd.isna(ep) or ep == 0:
            rows.append(False)
            continue
        rows.append(((cp - ep) / ep) <= threshold)
    return pd.Series(rows, index=current_prices.index, dtype=bool)


def portfolio_stop_loss_triggered(
    current_value, peak_value, threshold=DEFAULT_PORT_STOP
):
    if peak_value is None or peak_value <= 0 or current_value is None:
        return False
    return ((current_value - peak_value) / peak_value) <= threshold


class Strat11_PBValue_DualStop(BaseStrategy):
    """PB-value small-cap with dual stop-loss (v3 v1 + dual stop)."""

    name = "Strat11_PBValue_DualStop"
    version = "1.0.0"
    description = (
        "Small-cap value (15-60yi / PB<1.5 / PE<20) with dual "
        "stop-loss: individual -15%%, portfolio -20%%."
    )
    tags = ["small-cap", "value", "stop-loss", "dual-stop", "defensive"]
    author = "testlixingren -> analysis_v2.ml"

    def __init__(
        self,
        hold_num=DEFAULT_HOLD_NUM,
        individual_stop_loss=DEFAULT_INDIV_STOP,
        portfolio_stop_loss=DEFAULT_PORT_STOP,
        min_cap=DEFAULT_MIN_CAP,
        max_cap=DEFAULT_MAX_CAP,
        max_pb=DEFAULT_MAX_PB,
        max_pe=DEFAULT_MAX_PE,
        cap_low_pct=0.30,
    ):
        self.hold_num = hold_num
        self.individual_stop_loss = individual_stop_loss
        self.portfolio_stop_loss = portfolio_stop_loss
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pb = max_pb
        self.max_pe = max_pe
        self.cap_low_pct = cap_low_pct
        self._entry_prices = {}
        self._peak_value = None
        self._stop_history = []
        self._portfolio_clear_count = 0
        self._individual_stop_count = 0
        self._current_value = None

    def update_state(self, entry_prices, peak_value, current_value=None):
        self._entry_prices = dict(entry_prices or {})
        self._peak_value = float(peak_value) if peak_value is not None else None
        if current_value is not None:
            self._current_value = float(current_value)

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat11 init: caps=[%.1f,%.1f] PB<%.2f PE<%.1f hold=%d "
            "ind_stop=%.2f port_stop=%.2f",
            self.min_cap,
            self.max_cap,
            self.max_pb,
            self.max_pe,
            self.hold_num,
            self.individual_stop_loss,
            self.portfolio_stop_loss,
        )

    def generate_signals(self, factor, **kwargs):
        mcap_panel = kwargs.get("mcap_panel")
        pb_panel = kwargs.get("pb_panel")
        pe_panel = kwargs.get("pe_panel")
        close_panel = kwargs.get("close_panel")
        entry_prices = kwargs.get("entry_prices", self._entry_prices)
        current_value = kwargs.get("current_value", self._current_value)
        peak_value = kwargs.get("peak_value", self._peak_value)
        date = kwargs.get("date", "")
        signals = pd.Series(0.0, index=factor.index)
        if mcap_panel is None or pb_panel is None or pe_panel is None:
            return signals
        if peak_value is not None and current_value is not None:
            if portfolio_stop_loss_triggered(
                float(current_value),
                float(peak_value),
                threshold=self.portfolio_stop_loss,
            ):
                self._portfolio_clear_count += 1
                self._stop_history.append(
                    {
                        "date": date,
                        "type": "portfolio",
                        "current_value": float(current_value),
                        "peak_value": float(peak_value),
                        "drawdown": (float(current_value) - float(peak_value))
                        / float(peak_value),
                    }
                )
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
        score = value_score(pb_panel[universe], pe_panel[universe]).dropna()
        if score.empty:
            return signals
        n_take = min(self.hold_num, len(score))
        selected = score.sort_values().iloc[:n_take].index
        signals.loc[signals.index.intersection(selected)] = 1.0
        if close_panel is not None and entry_prices:
            mask = individual_stop_loss_mask(
                entry_prices,
                close_panel,
                threshold=self.individual_stop_loss,
            )
            if mask.any():
                self._individual_stop_count += int(mask.sum())
                self._stop_history.append(
                    {
                        "date": date,
                        "type": "individual",
                        "n_stopped": int(mask.sum()),
                        "symbols": mask[mask].index.tolist(),
                    }
                )
                for sym in mask[mask].index:
                    if sym in signals.index:
                        signals.loc[sym] = 0.0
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
                "individual_stop_loss": self.individual_stop_loss,
                "portfolio_stop_loss": self.portfolio_stop_loss,
                "min_cap": self.min_cap,
                "max_cap": self.max_cap,
                "max_pb": self.max_pb,
                "max_pe": self.max_pe,
                "cap_low_pct": self.cap_low_pct,
            }
        )
        return cfg
