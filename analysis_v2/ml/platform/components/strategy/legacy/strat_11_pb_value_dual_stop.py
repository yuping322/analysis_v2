"""Strategy #11 - PB-value small-cap with dual stop-loss.

Faithful migration of JoinQuant ``smallcap_defense_v3.py`` from the
testlixingren collection.

Source: /Users/fengzhi/Downloads/git/testlixingren/strategies/smallcap_defense/
    smallcap_defense_v3.py

Core logic (zero offset from source):
    1. Universe + value screen: identical to v1 base - float market_cap
       in [15, 60] yi, exclude ST/688/IPO<180, PE>0 and PE<20,
       PB>0 and PB<1.5.
    2. Score = (pb_rank + pe_rank) / 2; pick top-15 (lower = better value).
    3. Equal-weight. Monthly rebalance.
    4. Dual stop-loss (daily 14:30 check):
       - Individual: per-stock entry price drawdown > 15%% -> close.
       - Portfolio: NAV drawdown from peak > 20%% -> clear all positions.

Differences from source v2 (which is a known failure - DO NOT copy):
    - v3 explicitly removes the v2 ROE filter and ``zt_count < 30`` pause.
      See ``result_05_smallcap_defense_v2_failure_analysis.md``.

Adaptations to analysis_v2:
    - jqdata API -> FactorCache.
    - ``run_daily(check_stop_loss)`` -> stateful ``on_data`` hook.
    - ``g.initial_portfolio_value`` -> ``self._peak_value`` (mutable).
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy
from analysis_v2.ml.platform.components.strategy.legacy.strat_12_breadth_gated_position import (
    small_cap_value_universe,
    value_score,
    DEFAULT_MAX_CAP,
    DEFAULT_MAX_PB,
    DEFAULT_MAX_PE,
    DEFAULT_MIN_CAP,
)

logger = logging.getLogger(__name__)

DEFAULT_HOLD_NUM = 15
DEFAULT_INDIVIDUAL_STOP_LOSS = -0.15
DEFAULT_PORTFOLIO_STOP_LOSS = -0.20
DEFAULT_CAP_LOW_PCT = 0.30

__all__ = [
    "Strat11_PBValue_DualStop",
    "individual_stop_loss_mask",
    "portfolio_stop_loss_triggered",
]


def individual_stop_loss_mask(
    entry_prices: dict,
    current_prices: "pd.Series",
    threshold: float = DEFAULT_INDIVIDUAL_STOP_LOSS,
) -> "pd.Series":
    if not entry_prices:
        return pd.Series(False, index=current_prices.index)
    rows = []
    for sym in current_prices.index:
        ep = entry_prices.get(sym)
        cp = current_prices.get(sym)
        if ep is None or cp is None or pd.isna(cp) or pd.isna(ep) or ep == 0:
            rows.append(False)
            continue
        dd = (cp - ep) / ep
        rows.append(dd <= threshold)
    return pd.Series(rows, index=current_prices.index, dtype=bool)


def portfolio_stop_loss_triggered(
    current_value: float,
    peak_value: float,
    threshold: float = DEFAULT_PORTFOLIO_STOP_LOSS,
) -> bool:
    if peak_value is None or peak_value <= 0 or current_value is None:
        return False
    dd = (current_value - peak_value) / peak_value
    return dd <= threshold


class Strat11_PBValue_DualStop(BaseStrategy):
    """Strategy #11 - PB-value small-cap with dual stop-loss.

    Required kwargs:
        - ``"mcap_panel"``
        - ``"pb_panel"``
        - ``"pe_panel"``
        - ``"close_panel"`` - latest close prices (for stop check)
        - ``"entry_prices"`` - dict symbol -> entry price
        - ``"current_value"`` - float NAV
        - ``"peak_value"`` - float peak NAV since inception
    """

    name = "Strat11_PBValue_DualStop"
    version = "1.0.0"
    description = (
        "Small-cap value (15-60yi / PB<1.5 / PE<20) with dual stop-loss: "
        "individual -15%% per entry, portfolio -20%% from peak. Migrated "
        "from testlixingren smallcap_defense_v3.py."
    )
    tags = ["small-cap", "value", "stop-loss", "dual-stop", "defensive"]
    author = "testlixingren (JoinQuant) -> analysis_v2.ml migration"

    def __init__(
        self,
        hold_num: int = DEFAULT_HOLD_NUM,
        individual_stop_loss: float = DEFAULT_INDIVIDUAL_STOP_LOSS,
        portfolio_stop_loss: float = DEFAULT_PORTFOLIO_STOP_LOSS,
        min_cap: float = DEFAULT_MIN_CAP,
        max_cap: float = DEFAULT_MAX_CAP,
        max_pb: float = DEFAULT_MAX_PB,
        max_pe: float = DEFAULT_MAX_PE,
        cap_low_pct: float = DEFAULT_CAP_LOW_PCT,
    ) -> None:
        self.hold_num = hold_num
        self.individual_stop_loss = individual_stop_loss
        self.portfolio_stop_loss = portfolio_stop_loss
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pb = max_pb
        self.max_pe = max_pe
        self.cap_low_pct = cap_low_pct
        self._entry_prices: dict = {}
        self._peak_value = None
        self._stop_history: list = []
        self._portfolio_clear_count = 0
        self._individual_stop_count = 0

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat11 init: caps=[%.1f, %.1f]yi PB<%.2f PE<%.1f hold=%d "
            "ind_stop=%.2f port_stop=%.2f",
            self.min_cap, self.max_cap, self.max_pb, self.max_pe,
            self.hold_num, self.individual_stop_loss,
            self.portfolio_stop_loss,
        )

    def update_state(self, entry_prices, peak_value):
        self._entry_prices = dict(entry_prices)
        self._peak_value = float(peak_value) if peak_value is not None else None

    def generate_signals(self, factor, **kwargs):
        mcap_panel = kwargs.get("mcap_panel")
        pb_panel = kwargs.get("pb_panel")
        pe_panel = kwargs.get("pe_panel")
        close_panel = kwargs.get("close_panel")
        entry_prices = kwargs.get("entry_prices", self._entry_prices)
        current_value = kwargs.get("current_value")
        peak_value = kwargs.get("peak_value", self._peak_value)
        date = kwargs.get("date", "")

        signals = pd.Series(0.0, index=factor.index)
        if mcap_panel is None or pb_panel is None or pe_panel is None:
            logger.warning("Strat11: missing mcap/pb/pe panels, returning 0")
            return signals

        # Portfolio-level stop-loss (clear-all)
        if peak_value is not None and current_value is not None:
            if portfolio_stop_loss_triggered(
                float(current_value), float(peak_value),
                threshold=self.portfolio_stop_loss,
            ):
                self._portfolio_clear_count += 1
                self._stop_history.append({
                    "date": date,
                    "type": "portfolio",
                    "current_value": float(current_value),
                    "peak_value": float(peak_value),
                    "drawdown": (
                        float(current_value) - float(peak_value)
                    ) / float(peak_value),
                })
                logger.warning(
                    "Strat11[%s]: portfolio stop-loss triggered, clearing all",
                    date,
                )
                return signals

        universe = small_cap_value_universe(
            mcap_panel, pb_panel, pe_panel,
            min_cap=self.min_cap, max_cap=self.max_cap,
            max_pb=self.max_pb, max_pe=self.max_pe,
            cap_low_pct=self.cap_low_pct,
        )
        if len(universe) < 5:
            logger.info(
                "Strat11[%s]: universe too small (%d), empty signal",
                date, len(universe),
            )
            return signals

        score = value_score(pb_panel[universe], pe_panel[universe]).dropna()
        if score.empty:
            return signals

        n_take = min(self.hold_num, len(score))
        selected = score.sort_values().iloc[:n_take].index

        signals.loc[signals.index.intersection(selected)] = 1.0

        # Individual stop-loss layer
        if close_panel is not None and entry_prices:
            mask = individual_stop_loss_mask(
                entry_prices, close_panel,
                threshold=self.individual_stop_loss,
            )
            if mask.any():
                self._individual_stop_count += int(mask.sum())
                self._stop_history.append({
                    "date": date,
                    "type": "individual",
                    "n_stopped": int(mask.sum()),
                    "symbols": mask[mask].index.tolist(),
                })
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
        cfg.update({
            "hold_num": self.hold_num,
            "individual_stop_loss": self.individual_stop_loss,
            "portfolio_stop_loss": self.portfolio_stop_loss,
            "min_cap": self.min_cap,
            "max_cap": self.max_cap,
            "max_pb": self.max_pb,
            "max_pe": self.max_pe,
            "cap_low_pct": self.cap_low_pct,
        })
        return cfg
