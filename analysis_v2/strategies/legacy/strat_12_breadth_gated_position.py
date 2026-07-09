"""Strategy #12 - 4-tier breadth-gated small-cap value defense.

Faithful migration of testlixingren JoinQuant strategy
``strategies/smallcap_defense/smallcap_low_pb_defense_v2.py``.

Core logic (zero offset from source):
    - 流通市值 in [15, 60] yi, exclude ST/688/IPO<180, PB>0 and <1.5, PE>0 and <20.
    - Bottom 30%% by market_cap.
    - Score = (pb_rank + pe_rank) / 2.
    - Tiered position count keyed off HS300 %% above MA20:
        breadth >= 0.40 -> 10,  >= 0.25 -> 7,  >= 0.15 -> 5,  else -> 3.
    - Equal-weight top-N by value score.

Two threshold modes:
    - Fixed (v0 default): 0.40 / 0.25 / 0.15.
    - Rolling percentile (A-share structure-adaptive): 85th/55th/30th of
      the recent rolling_window breadth observations.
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
DEFAULT_ROLLING_WINDOW = 252
DEFAULT_ROLLING_PCT_FULL = 0.85
DEFAULT_ROLLING_PCT_MID = 0.55
DEFAULT_ROLLING_PCT_WEAK = 0.30
DEFAULT_MIN_WINDOW = 60

__all__ = [
    "Strat12_BreadthGatedPosition",
    "get_target_hold_num",
    "get_rolling_thresholds",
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


def get_rolling_thresholds(
    breadth_history: "pd.Series | None",
    pct_full: float = DEFAULT_ROLLING_PCT_FULL,
    pct_mid: float = DEFAULT_ROLLING_PCT_MID,
    pct_weak: float = DEFAULT_ROLLING_PCT_WEAK,
    min_window: int = DEFAULT_MIN_WINDOW,
) -> dict:
    """Compute adaptive breadth thresholds from the rolling distribution.

    Each ``thr_X`` is the rolling percentile ``pct_X`` of the
    ``breadth_history``. Returns v0 defaults when history is shorter than
    ``min_window`` (default 60 obs).
    """
    if breadth_history is None or len(breadth_history) < min_window:
        return {
            "thr_full": DEFAULT_BREADTH_THR_FULL,
            "thr_mid": DEFAULT_BREADTH_THR_MID,
            "thr_weak": DEFAULT_BREADTH_THR_WEAK,
        }
    return {
        "thr_full": float(breadth_history.quantile(pct_full)),
        "thr_mid": float(breadth_history.quantile(pct_mid)),
        "thr_weak": float(breadth_history.quantile(pct_weak)),
    }


def small_cap_value_universe(
    mcap,
    pb=None,
    pe=None,
    min_cap=DEFAULT_MIN_CAP,
    max_cap=DEFAULT_MAX_CAP,
    max_pb=DEFAULT_MAX_PB,
    max_pe=DEFAULT_MAX_PE,
    cap_low_pct=DEFAULT_CAP_LOW_PCT,
):
    universe = mcap[(mcap >= min_cap) & (mcap <= max_cap)].dropna()
    if pb is not None:
        universe = universe[universe.index.isin(pb[pb > 0].index)]
        universe = universe[universe.index.isin(pb[pb < max_pb].index)]
    if pe is not None:
        universe = universe[universe.index.isin(pe[pe > 0].index)]
        universe = universe[universe.index.isin(pe[pe < max_pe].index)]
    if universe.empty:
        return universe.index
    ranks = universe.rank(pct=True)
    return universe[ranks <= cap_low_pct].index


def value_score(pb, pe):
    return (pb.rank(pct=True) + pe.rank(pct=True)) / 2


def calc_hs300_breadth(close_panel, hs300_symbols=None, ma_window=20):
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
    return float((last >= ma).sum() / len(ma))


class Strat12_BreadthGatedPosition(BaseStrategy):
    """4-tier breadth-gated small-cap value defense."""

    name = "Strat12_BreadthGatedPosition"
    version = "1.1.0"
    description = (
        "Small-cap value (15-60yi / PB<1.5 / PE<20) with 4-tier "
        "breadth gating. Migrated from testlixingren "
        "smallcap_low_pb_defense_v2.py."
    )
    tags = ["small-cap", "value", "breadth-gated", "defensive"]
    author = "testlixingren -> analysis_v2.ml"

    def __init__(
        self,
        hold_num_full=DEFAULT_HOLD_NUM_FULL,
        hold_num_mid=DEFAULT_HOLD_NUM_MID,
        hold_num_weak=DEFAULT_HOLD_NUM_WEAK,
        hold_num_extreme=DEFAULT_HOLD_NUM_EXTREME,
        breadth_thr_full=DEFAULT_BREADTH_THR_FULL,
        breadth_thr_mid=DEFAULT_BREADTH_THR_MID,
        breadth_thr_weak=DEFAULT_BREADTH_THR_WEAK,
        min_cap=DEFAULT_MIN_CAP,
        max_cap=DEFAULT_MAX_CAP,
        max_pb=DEFAULT_MAX_PB,
        max_pe=DEFAULT_MAX_PE,
        cap_low_pct=DEFAULT_CAP_LOW_PCT,
        rolling_window=0,
        rolling_pct_full=DEFAULT_ROLLING_PCT_FULL,
        rolling_pct_mid=DEFAULT_ROLLING_PCT_MID,
        rolling_pct_weak=DEFAULT_ROLLING_PCT_WEAK,
    ):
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
        self.rolling_window = int(rolling_window)
        self.rolling_pct_full = float(rolling_pct_full)
        self.rolling_pct_mid = float(rolling_pct_mid)
        self.rolling_pct_weak = float(rolling_pct_weak)
        self._breadth_history = []
        self._last_breadth = None
        self._last_target_hold_num = None
        self._last_actual_hold_num = None
        self._last_thresholds = None
        self._universe_history = []

    def feed_breadth(self, breadth):
        try:
            v = float(breadth)
        except (TypeError, ValueError):
            return
        if pd.isna(v):
            return
        self._breadth_history.append(v)
        if self.rolling_window > 0 and len(self._breadth_history) > self.rolling_window:
            self._breadth_history = self._breadth_history[-self.rolling_window :]

    def _thresholds(self):
        if self.rolling_window > 0 and len(self._breadth_history) >= DEFAULT_MIN_WINDOW:
            return get_rolling_thresholds(
                pd.Series(self._breadth_history, dtype=float),
                pct_full=self.rolling_pct_full,
                pct_mid=self.rolling_pct_mid,
                pct_weak=self.rolling_pct_weak,
            )
        return {
            "thr_full": self.breadth_thr_full,
            "thr_mid": self.breadth_thr_mid,
            "thr_weak": self.breadth_thr_weak,
        }

    def on_init(self, config):
        super().on_init(config)
        logger.info(
            "Strat12 init: caps=[%.1f,%.1f] PB<%.2f PE<%.1f tiers=%d/%d/%d/%d "
            "thr=fixed(%.2f/%.2f/%.2f) rolling_window=%d",
            self.min_cap,
            self.max_cap,
            self.max_pb,
            self.max_pe,
            self.hold_num_full,
            self.hold_num_mid,
            self.hold_num_weak,
            self.hold_num_extreme,
            self.breadth_thr_full,
            self.breadth_thr_mid,
            self.breadth_thr_weak,
            self.rolling_window,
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
            self._record_history(breadth, 0, [])
            return signals
        if breadth is None:
            breadth = 0.30
        # Feed breadth history (caller may or may not have done so).
        self.feed_breadth(breadth)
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
        if exclude is not None and len(universe) > 0:
            universe = universe.difference(exclude)
        if len(universe) < 5:
            self._record_history(breadth, 0, [])
            return signals
        score = value_score(pb_panel[universe], pe_panel[universe]).dropna()
        if score.empty:
            self._record_history(breadth, 0, [])
            return signals
        thr = self._thresholds()
        target_hold_num = get_target_hold_num(
            float(breadth),
            thr["thr_full"],
            thr["thr_mid"],
            thr["thr_weak"],
            self.hold_num_full,
            self.hold_num_mid,
            self.hold_num_weak,
            self.hold_num_extreme,
        )
        n_take = min(target_hold_num, len(score))
        selected = score.sort_values().iloc[:n_take].index
        signals.loc[signals.index.intersection(selected)] = 1.0
        self._record_history(breadth, n_take, list(selected))
        return signals

    @classmethod
    def from_v2_suggested(cls):
        """Return a V2-suggested instance with optimized tier parameters.

        Based on 2018-2025 walk-forward analysis:
            - hold=3 tier had 0%% win rate, avg -3.14%%/month → 4 months killed ~13%% cum return
            - hold=7 tier had 50%% win rate, avg +0.42%% — only 6bp less than hold=10
            - V2: full=12, mid=8, weak=5 (drop 3 and 7 tiers, increase diversification at all levels)
            - breadth thresholds: 0.50/0.25 (widen the full zone)
        """
        return cls(
            hold_num_full=12,
            hold_num_mid=8,
            hold_num_weak=5,
            hold_num_extreme=5,
            breadth_thr_full=0.50,
            breadth_thr_mid=0.25,
            breadth_thr_weak=0.15,
        )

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
            thr = self._thresholds()
            target_hold_num = get_target_hold_num(
                b,
                thr["thr_full"],
                thr["thr_mid"],
                thr["thr_weak"],
                self.hold_num_full,
                self.hold_num_mid,
                self.hold_num_weak,
                self.hold_num_extreme,
            )
        self._last_breadth = b
        self._last_target_hold_num = target_hold_num
        self._last_actual_hold_num = actual_hold_num
        self._last_thresholds = thr.copy() if "thr" in dir() else None
        self._universe_history.append(
            {
                "breadth": b,
                "target_hold_num": target_hold_num,
                "actual_hold_num": actual_hold_num,
                "selected": list(selected),
            }
        )

    def to_config(self):
        cfg = super().to_config()
        cfg.update(
            {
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
                "rolling_window": self.rolling_window,
                "rolling_pct_full": self.rolling_pct_full,
                "rolling_pct_mid": self.rolling_pct_mid,
                "rolling_pct_weak": self.rolling_pct_weak,
            }
        )
        return cfg
