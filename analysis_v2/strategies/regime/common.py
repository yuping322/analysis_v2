"""Shared helpers for the regime-family strategies (S1/S2/S3/S4).

Migrated from the repo-root ``strategies/data_loader.py`` + the rebalance/
forward-fill logic that used to live inside ``strategies/backtest.py``'s
``vectorized_backtest``. These strategies implement
``analysis_v2.strategies.protocol.Strategy`` directly and are backtested
through ``analysis_v2.backtesting.run_strategy_backtest`` (ADR-0004) instead
of a bespoke engine, so only the *signal construction* logic is kept here.
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.evaluation.statistics.regime.classifier import (
    Regime,
    RegimeConfig,
    classify_regime,
)


def compute_market_regime(
    close_panel: pd.DataFrame,
    lookback_days: int = 60,
    bull_threshold: float = 0.20,
    bear_threshold: float = -0.15,
    high_vol_percentile: float = 0.80,
) -> pd.Series:
    """Classify each date into bull/bear/sideways/high_vol using an equal-weight
    market proxy (mean return across the full universe)."""
    market_ret = close_panel.pct_change().mean(axis=1)
    cfg = RegimeConfig(
        lookback_days=lookback_days,
        bull_annual_return=bull_threshold,
        bear_annual_return=bear_threshold,
        high_vol_percentile=high_vol_percentile,
    )
    labels = classify_regime(market_ret, cfg)
    return labels.map(
        {
            Regime.BULL: "bull",
            Regime.BEAR: "bear",
            Regime.SIDEWAYS: "sideways",
            Regime.HIGH_VOL: "high_vol",
        }
    ).fillna("sideways")


def hysteresis_smooth(labels: pd.Series, min_days: int = 3) -> pd.Series:
    """Debounce regime labels: each day takes the mode of the last ``min_days``
    labels, so single-day regime flips don't trigger a reallocation."""
    if min_days <= 1 or len(labels) == 0:
        return labels
    values = labels.tolist()
    out = [values[0]] * min(2, len(values))
    for i in range(2, len(values)):
        lookback = values[max(0, i - min_days + 1) : i + 1]
        out.append(max(set(lookback), key=lookback.count))
    return pd.Series(out, index=labels.index)


def rebalance_mask(dates: pd.Index, rebalance_days: int) -> pd.Series:
    """True every ``rebalance_days``-th trading day (first day included)."""
    mask = pd.Series(data=False, index=dates)
    mask.iloc[:: max(1, rebalance_days)] = True
    return mask


def build_topk_weights(
    scores_by_date: dict,
    columns: pd.Index,
    dates: pd.Index,
    top_k: int,
    cash_pct_by_date: dict | None = None,
) -> pd.DataFrame:
    """Equal-weight top-K holdings on rebalance dates, forward-filled between.

    Args:
        scores_by_date: {date: pd.Series(symbol -> composite score)} — only
            rebalance dates need an entry.
        cash_pct_by_date: optional {date: cash fraction in [0, 1]}; the
            remaining ``1 - cash_pct`` is split equally across the top-K names.
    """
    holdings = pd.DataFrame(0.0, index=dates, columns=columns)
    for d, scores in scores_by_date.items():
        if d not in holdings.index or scores.empty:
            continue
        cash_pct = (cash_pct_by_date or {}).get(d, 0.0)
        k = min(top_k, len(scores))
        top_syms = scores.sort_values(ascending=False).head(k).index
        # Filter to symbols present in the holdings columns (defense against
        # factor panels containing symbols not in the market data close panel).
        valid_syms = top_syms.intersection(columns)
        holdings.loc[d, valid_syms] = (1.0 - cash_pct) / k

    is_rebalance = pd.Series(data=False, index=dates)
    is_rebalance.loc[[d for d in scores_by_date if d in holdings.index]] = True
    positions = holdings.copy()
    positions[~is_rebalance] = float("nan")
    return positions.ffill().fillna(0.0)


__all__ = [
    "build_topk_weights",
    "compute_market_regime",
    "hysteresis_smooth",
    "rebalance_mask",
]
