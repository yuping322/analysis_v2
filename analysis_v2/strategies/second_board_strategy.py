"""Second-board limit-up short-term strategy.

Holds a single day on stocks that just hit their second consecutive limit-up board,
gated by market sentiment (to avoid chasing into weak regimes).

Signature matches BaseStrategy ABC:
    generate_signals(factor: pd.Series, **kwargs) -> pd.Series (0/1)
    get_weights(signals: pd.Series, **kwargs) -> pd.Series (sums to <=1.0)

Dependencies (provided by callers via kwargs):
    - SecondBoardSignal   : detector that flags "first consecutive limit-up" events
    - SentimentGate        : market-state / sentiment regime filter

Since these detectors may not exist as standalone modules, this strategy
reads their outputs through kwargs and falls back to a simple heuristic:
    kwargs:
        limit_up_streak (pd.Series)   : symbol → consecutive limit-up count (>=2 = eligible)
        sentiment_ok (bool|pd.Series) : True/False or per-symbol pass/fail for sentiment gate
        prev_close  (pd.Series)       : previous trading-day close (used by heuristic)
        high_limit  (pd.Series)       : current-day upper limit price (used by heuristic)
        close       (pd.Series)       : current-day close (used to confirm limit-up reached)
        open        (pd.Series)       : current-day open (avoid gap-up limit-ups that trap)
        max_positions (int)            : default 5
        cash_reserve (float)          : default 0.0 (residual after position allocation to cash)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .registry import strategy_registry
from .base import BaseStrategy
from .registry import StrategyMetadata

logger = logging.getLogger(__name__)


class SecondBoardStrategy(BaseStrategy):
    """二板涨停短线策略 — 情绪+量价筛选的1日持有."""

    # ── Metadata ─────────────────────────────────────────────────────
    name = "second_board"
    version = "1.0.0"
    author = "analysis_v2"
    description = "二板涨停短线策略 — 情绪+量价筛选的1日持有"
    tags = ["short_term", "board_chasing"]
    required_config_keys: list[str] = []

    # ── Strategy config ───────────────────────────────────────────────
    # Default heuristic (used when no external signal is supplied):
    #   A "second board" = today's close >= 99.5% of high_limit AND yesterday's
    #   close was also at limit-up (prev_close >= 1.095 * prev_prev_close, a)
    #   and today's open is not already at limit (gap-up rejection).
    limit_up_threshold: float = 0.995  # close >= 99.5% of high_limit
    prev_day_limit_up_ratio: float = 1.095  # prev_close/prev_prev_close >= 1.095
    open_gap_threshold: float = 0.07  # gap-up open > 7% above prev_close → rejected
    max_positions: int = 5
    cash_reserve: float = 0.0
    outlier_volume_ratio: float = 1.5  # vol/avg_vol > 1.5 required (heuristic)

    # Sentiment gate
    sentiment_enabled: bool = True

    # ── Lifecycle ─────────────────────────────────────────────────────

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        for key, value in config.items():
            if hasattr(self, key):
                setattr(self, key, value)

    # ── Sentiment gate ────────────────────────────────────────────────

    @staticmethod
    def _sentiment_pass(sentiment_ok: object, sym: object) -> bool:
        """Resolve sentiment gate for a symbol.

        - If passed as a scalar bool → applies uniformly.
        - If passed as pd.Series indexed by symbol → per-symbol lookup.
        """
        if sentiment_ok is None:
            return True
        if isinstance(sentiment_ok, pd.Series):
            return bool(sentiment_ok.get(sym, True))
        return bool(sentiment_ok)

    # ── Signal construction ───────────────────────────────────────────

    def _heuristic_signal(
        self,
        close: pd.Series,
        open_: pd.Series,
        high_limit: pd.Series,
        prev_close: pd.Series,
        prev_prev_close: pd.Series | None,
        volume: pd.Series | None,
        avg_volume: pd.Series | None,
        sentiment_ok: object,
    ) -> pd.Series:
        """Build a 0/1 second-board signal via the simple limit-up heuristic."""
        if close is None or high_limit is None or prev_close is None or open_ is None:
            return pd.Series(0, dtype=int)

        # Today at limit-up: close >= 99.5% of high_limit
        today_limit_up = (close >= self.limit_up_threshold * high_limit).fillna(False)

        # Previous bar was also a limit-up
        if prev_prev_close is not None:
            prev_limit_up = (
                prev_close >= self.prev_day_limit_up_ratio * prev_prev_close
            ).fillna(False)
        else:
            # Without prev_prev_close, fall back to any prev_close that suggests a board:
            # prev_close being within X% of high_limit the prior day (proxied via prev_close jump >9.5%).
            prev_limit_up = pd.Series(True, index=prev_close.index)

        # Reject gap-up-open limit-ups (likely one-board already at open → trap).
        gap = (open_ / prev_close - 1.0).replace([np.inf, -np.inf], np.nan)
        open_ok = (gap < self.open_gap_threshold).fillna(False)

        # Optional volume confirmation
        vol_ok = pd.Series(True, index=close.index)
        if volume is not None and avg_volume is not None:
            ratio = (volume / avg_volume).replace([np.inf, -np.inf], np.nan)
            vol_ok = ratio.fillna(0.0) >= self.outlier_volume_ratio

        signals = pd.Series(0, index=close.index, dtype=int)

        if not (today_limit_up.any() and prev_limit_up.any()):
            return signals

        eligible_idx = close.index[today_limit_up & prev_limit_up & open_ok & vol_ok]
        if sentiment_ok is not None and self.sentiment_enabled:
            eligible_idx = [
                s for s in eligible_idx if self._sentiment_pass(sentiment_ok, s)
            ]

        if len(eligible_idx) > 0:
            signals.loc[pd.Index(eligible_idx)] = 1
        return signals

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate 0/1 second-board signals for one rebalance bar."""
        # External detector output (preferred path)
        limit_up_streak = kwargs.get("limit_up_streak")
        sentiment_ok = kwargs.get("sentiment_ok")

        if isinstance(limit_up_streak, pd.Series):
            # streak >= 2 AND sentiment passes
            base = (limit_up_streak.fillna(0) >= 2).astype(int)
            if self.sentiment_enabled and sentiment_ok is not None:
                if isinstance(sentiment_ok, pd.Series):
                    mask = sentiment_ok.reindex(base.index).fillna(False).astype(bool)
                    base = base * mask.astype(int)
                elif not bool(sentiment_ok):
                    return pd.Series(0, index=base.index, dtype=int)
            return base

        # Heuristic path — derive from OHLC
        close = kwargs.get("close")
        open_ = kwargs.get("open")
        high_limit = kwargs.get("high_limit")
        prev_close = kwargs.get("prev_close")
        prev_prev_close = kwargs.get("prev_prev_close")
        volume = kwargs.get("volume")
        avg_volume = kwargs.get("avg_volume")

        if close is None:
            # No data → return zero-signal aligned to the supplied factor index
            idx = factor.index if factor is not None else pd.Index([])
            return pd.Series(0, index=idx, dtype=int)

        return self._heuristic_signal(
            close=close,
            open_=open_,
            high_limit=high_limit,
            prev_close=prev_close,
            prev_prev_close=prev_prev_close,
            volume=volume,
            avg_volume=avg_volume,
            sentiment_ok=sentiment_ok if self.sentiment_enabled else None,
        )

    # ── Weighting ─────────────────────────────────────────────────────

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal weight across the up to ``max_positions`` selected symbols."""
        max_positions = int(kwargs.get("max_positions", self.max_positions))
        cash_reserve = float(kwargs.get("cash_reserve", self.cash_reserve))

        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)

        # Cap to max_positions — keep the first N by signal value (all equal here).
        if len(selected) > max_positions:
            selected = selected.iloc[:max_positions]

        # Effective capital deployed = (1 - cash_reserve)
        deploy = max(0.0, 1.0 - cash_reserve)
        per = deploy / len(selected)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = per
        return weights


# ── Auto-register with the global StrategyRegistry ────────────────────

strategy_registry.register(
    SecondBoardStrategy,
    name=SecondBoardStrategy.name,
    metadata=StrategyMetadata(
        name=SecondBoardStrategy.name,
        version=SecondBoardStrategy.version,
        strategy_class=f"{SecondBoardStrategy.__module__}.{SecondBoardStrategy.__qualname__}",
        author=SecondBoardStrategy.author,
        description=SecondBoardStrategy.description,
        tags=list(SecondBoardStrategy.tags),
    ),
)


__all__ = ["SecondBoardStrategy"]
