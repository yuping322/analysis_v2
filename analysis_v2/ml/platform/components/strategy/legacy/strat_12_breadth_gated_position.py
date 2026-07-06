"""Strategy #12 - 4-tier breadth-gated small-cap value defense.

Faithful migration of JoinQuant strategy ``smallcap_low_pb_defense_v2.py``
from the testlixingren collection.

Source: /Users/fengzhi/Downloads/git/testlixingren/strategies/smallcap_defense/
    smallcap_low_pb_defense_v2.py

Core logic (zero offset from source):
    1. Universe: float market_cap in [15, 60] yi, exclude 688/, ST, paused,
       IPO < 180 days.
    2. Value screen: PE > 0 and PE < 20 and PB > 0 and PB < 1.5.
    3. Bottom 30%% by market_cap.
    4. Score = (pb_rank + pe_rank) / 2 (lower = better value).
    5. Tiered position count based on HS300 %% above MA20:
         breadth >= 0.40 -> 10 stocks
         breadth >= 0.25 -> 7  stocks
         breadth >= 0.15 -> 5  stocks
         else           -> 3  stocks
    6. Equal-weight top-N by value score.

Adaptations to analysis_v2:
    - jqdata API -> ``analysis_v2.core.FactorCache``
    - JoinQuant ``initialize/run_monthly/rebalance`` -> ``BaseStrategy`` contract.
    - ``g.trade_records`` -> ``self._universe_history`` (list of dicts).
    - HS300 breadth -> caller-provided scalar in ``kwargs["breadth"]``
      (helper ``calc_hs300_breadth`` provided for callers).
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

DEFAULT_HOLD_NUM_FULL = 10
DEFAULT_HOLD_NUM_MID = 7
DEFAULT_HOLD_NUM_WEAK = 5
DEFAULT_HOLD_NUM_EXTREME = 3
DEFAULT_BREADTH_THR_FULL = 0.40
DEFAULT_BREADTH_THR_MID = 0.25
DEFAULT_BREADTH_THR_WEAK = 0.15
DEFAULT_MIN_CAP = 15.0
DEFAULT_MAX_CAP = 60.0
DEFAULT_MAX_PB = 1.5
DEFAULT_MAX_PE = 20.0
DEFAULT_CAP_LOW_PCT = 0.30

__all__ = [
    "Strat12_BreadthGatedPosition",
    "get_target_hold_num",
    "small_cap_value_universe",
    "value_score",
    "calc_hs300_breadth",
]


def get_target_hold_num(
    breadth: float,
    thr_full: float = DEFAULT_BREADTH_THR_FULL,
    thr_mid: float = DEFAULT_BREADTH_THR_MID,
    thr_weak: float = DEFAULT_BREADTH_THR_WEAK,
    hold_full: int = DEFAULT_HOLD_NUM_FULL,
    hold_mid: int = DEFAULT_HOLD_NUM_MID,
    hold_weak: int = DEFAULT_HOLD_NUM_WEAK,
    hold_extreme: int = DEFAULT_HOLD_NUM_EXTREME,
) -> int:
    """Map HS300 %% above MA20 -> target position count."""
    if breadth >= thr_full:
        return hold_full
    if breadth >= thr_mid:
        return hold_mid
    if breadth >= thr_weak:
        return hold_weak
    return hold_extreme


def small_cap_value_universe(
    mcap: "pd.Series",
    pb: "pd.Series | None" = None,
    pe: "pd.Series | None" = None,
    min_cap: float = DEFAULT_MIN_CAP,
    max_cap: float = DEFAULT_MAX_CAP,
    max_pb: float = DEFAULT_MAX_PB,
    max_pe: float = DEFAULT_MAX_PE,
    cap_low_pct: float = DEFAULT_CAP_LOW_PCT,
) -> "pd.Index":
    universe = mcap[(mcap >= min_cap) & (mcap <= max_cap)].dropna()
    if pb is not None:
        universe = universe[universe.index.isin(pb[pb > 0].index)]
        universe = universe[universe.index.isin(pb[pb < max_pb].index)]
    if pe is not None:
        universe = universe[universe.index.isin(pe[pe > 0].index)]
        universe = universe[universe.index.isin(pe[pe < max_pe].index)]
    if universe.empty:
        return universe.index
    # Bottom cap_low_pct by market_cap rank (matches v0 source line 113-115):
    #   df["cap_rank"] = df["market_cap"].rank(pct=True)
    #   small_stocks = df[df["cap_rank"] <= 0.3]["code"].tolist()
    ranks = universe.rank(pct=True)
    return universe[ranks <= cap_low_pct].index


def value_score(pb: "pd.Series", pe: "pd.Series") -> "pd.Series":
    pb_rank = pb.rank(pct=True)
    pe_rank = pe.rank(pct=True)
    return (pb_rank + pe_rank) / 2


def calc_hs300_breadth(
    close_panel: "pd.DataFrame",
    hs300_symbols: "list[str] | None" = None,
    ma_window: int = 20,
) -> float:
    if hs300_symbols is not None and len(hs300_symbols) > 0:
        sub = close_panel.reindex(columns=hs300_symbols).dropna(axis=1, how="all")
    else:
        sub = close_panel.dropna(axis=1, how="all")
    if sub.empty or len(sub) < ma_window:
        return 0.5
    ma = sub.rolling(ma_window).mean().iloc[-1].dropna()
    last = sub.iloc[-1][ma.index]
    if ma.empty:
        return 0.5
    above = int((last >= ma).sum())
    return float(above / len(ma))


class Strat12_BreadthGatedPosition(BaseStrategy):
    """Strategy #12 — 4-tier breadth-gated small-cap value defense.

    Required kwargs in ``generate_signals``:
        - ``"mcap_panel"``: Series (symbol -> 流通市值 yi)
        - ``"pb_panel"``: Series (symbol -> PB ratio)
        - ``"pe_panel"``: Series (symbol -> PE ratio)
        - ``"breadth"``: float in [0, 1] (HS300 %% above MA20)
    """

    name = "Strat12_BreadthGatedPosition"
    version = "1.0.0"
    description = (
        "Small-cap value (15-60yi / PB<1.5 / PE<20) with 4-tier "
        "HS300-breadth-gated position sizing. Migrated from "
        "testlixingren smallcap_low_pb_defense_v2.py."
    )
    tags = ["small-cap", "value", "breadth-gated", "defensive"]
    author = "testlixingren (JoinQuant) -> analysis_v2.ml migration"

    def __init__(
        self,
        hold_num_full: int = DEFAULT_HOLD_NUM_FULL,
        hold_num_mid: int = DEFAULT_HOLD_NUM_MID,
        hold_num_weak: int = DEFAULT_HOLD_NUM_WEAK,
        hold_num_extreme: int = DEFAULT_HOLD_NUM_EXTREME,
        breadth_thr_full: float = DEFAULT_BREADTH_THR_FULL,
        breadth_thr_mid: float = DEFAULT_BREADTH_THR_MID,
        breadth_thr_weak: float = DEFAULT_BREADTH_THR_WEAK,
        min_cap: float = DEFAULT_MIN_CAP,
        max_cap: float = DEFAULT_MAX_CAP,
        max_pb: float = DEFAULT_MAX_PB,
        max_pe: float = DEFAULT_MAX_PE,
        cap_low_pct: float = DEFAULT_CAP_LOW_PCT,
    ) -> None:
        self.hold_num_full = hold_num_full
        self.hold_num_mid = hold_num_mid
        self.hold_num_weak = hold_num_weak
        self.hold_num_extreme = hold_num_extreme
        self.breadth_thr_full = breadth_thr_full
        self.breadth_thr_mid = breadth_thr_mid
        self.breadth_thr_weak = breadth_thr_weak
        self.min_cap = min_cap
        self.max_cap = max_cap
        self.max_pb = max_pb
        self.max_pe = max_pe
        self.cap_low_pct = cap_low_pct
        self._last_breadth = None
        self._last_target_hold_num = None
        self._last_actual_hold_num = None
        self._universe_history: list = []

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat12 init: caps=[%.1f, %.1f]yi PB<%.2f PE<%.1f "
            "tiers=%d/%d/%d/%d thr=%.2f/%.2f/%.2f",
            self.min_cap, self.max_cap, self.max_pb, self.max_pe,
            self.hold_num_full, self.hold_num_mid,
            self.hold_num_weak, self.hold_num_extreme,
            self.breadth_thr_full, self.breadth_thr_mid, self.breadth_thr_weak,
        )

    def generate_signals(self, factor, **kwargs):
        mcap_panel = kwargs.get("mcap_panel")
        pb_panel = kwargs.get("pb_panel")
        pe_panel = kwargs.get("pe_panel")
        breadth = kwargs.get("breadth")
        exclude = kwargs.get("exclude")
        date = kwargs.get("date", "")

        signals = pd.Series(0.0, index=factor.index)
        if mcap_panel is None or pb_panel is None or pe_panel is None:
            logger.warning("Strat12: missing mcap/pb/pe panels, returning 0")
            self._record_history(breadth, 0, [])
            return signals
        if breadth is None:
            logger.warning("Strat12: breadth not provided, defaulting to 0.30")
            breadth = 0.30

        universe = small_cap_value_universe(
            mcap_panel, pb_panel, pe_panel,
            min_cap=self.min_cap, max_cap=self.max_cap,
            max_pb=self.max_pb, max_pe=self.max_pe,
            cap_low_pct=self.cap_low_pct,
        )
        if exclude is not None and len(universe) > 0:
            universe = universe.difference(exclude)
        if len(universe) < 5:
            logger.info(
                "Strat12[%s]: universe too small (%d), empty signal",
                date, len(universe),
            )
            self._record_history(breadth, 0, [])
            return signals

        score = value_score(pb_panel[universe], pe_panel[universe]).dropna()
        if score.empty:
            logger.info("Strat12[%s]: score all NaN, empty signal", date)
            self._record_history(breadth, 0, [])
            return signals

        target_hold_num = get_target_hold_num(
            float(breadth),
            self.breadth_thr_full, self.breadth_thr_mid, self.breadth_thr_weak,
            self.hold_num_full, self.hold_num_mid,
            self.hold_num_weak, self.hold_num_extreme,
        )

        n_take = min(target_hold_num, len(score))
        selected = score.sort_values().iloc[:n_take].index

        signals.loc[signals.index.intersection(selected)] = 1.0
        self._record_history(breadth, n_take, list(selected))
        return signals

    def get_weights(self, signals, **kwargs):
        selected = signals[signals > 0]
        weights = signals.copy() * 0.0
        if selected.empty:
            return weights
        w = 1.0 / len(selected)
        weights.loc[selected.index] = w
        return weights

    def _record_history(self, breadth, actual_hold_num, selected):
        try:
            b = float(breadth) if breadth is not None else None
        except (TypeError, ValueError):
            b = None
        if b is None:
            target_hold_num = None
        else:
            target_hold_num = get_target_hold_num(
                b, self.breadth_thr_full, self.breadth_thr_mid,
                self.breadth_thr_weak, self.hold_num_full, self.hold_num_mid,
                self.hold_num_weak, self.hold_num_extreme,
            )
        self._last_breadth = b
        self._last_target_hold_num = target_hold_num
        self._last_actual_hold_num = actual_hold_num
        self._universe_history.append({
            "breadth": b,
            "target_hold_num": target_hold_num,
            "actual_hold_num": actual_hold_num,
            "selected": list(selected),
        })

    def to_config(self):
        cfg = super().to_config()
        cfg.update({
            "hold_num_full": self.hold_num_full,
            "hold_num_mid": self.hold_num_mid,
            "hold_num_weak": self.hold_num_weak,
            "hold_num_extreme": self.hold_num_extreme,
            "breadth_thr_full": self.breadth_thr_full,
            "breadth_thr_mid": self.breadth_thr_mid,
            "breadth_thr_weak": self.breadth_thr_weak,
            "min_cap": self.min_cap,
            "max_cap": self.max_cap,
            "max_pb": self.max_pb,
            "max_pe": self.max_pe,
            "cap_low_pct": self.cap_low_pct,
        })
        return cfg
