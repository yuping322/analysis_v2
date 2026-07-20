"""Explicit validators for the five panel data contracts that flow through
analysis_v2 (docs/design/cli_capability_alignment_20260715.md §8.1).

These contracts have always existed as *conventions* — every loader, strategy,
and execution entry point already assumes date x symbol orientation with a
DatetimeIndex — but the convention lived only in docstrings, which means a
caller can violate it (e.g. pass forward returns where same-day returns are
expected) without anything failing loudly. These functions make the contract
checkable at a call site, without introducing a new type system: everything
stays a plain ``pd.DataFrame``, validators just assert shape/dtype/index
invariants and return the frame unchanged.

Contracts:
    MarketPanel   — date x symbol OHLCV/field wide table
    FactorPanel   — date x symbol factor values
    ScorePanel    — date x symbol model scores; the ml side-car's produced
                    artifact (``ml.train_and_score`` / ``ml.save_score_panel``),
                    handed to the main chain as a file, never via import
                    (ADR-0009)
    Weights       — date x symbol target portfolio weights
    ReturnsPanel  — date x symbol returns; validate_returns_panel(forward=False)
                    is the default (same-day realized return, e.g.
                    ``close.pct_change()``) matching
                    ``backtesting.strategy_runner.execute_weights``'s
                    documented expectation. Pass ``forward=True`` only when the
                    caller has deliberately built multi-day-ahead returns for
                    IC-decay style analysis — the magnitude sanity check is
                    widened accordingly since forward returns compound.

Not wired into execute_weights/UnifiedEvaluator/etc. yet — see the design
doc's P1 plan. These are opt-in for now; call them at a boundary you own
before handing a panel to a shared execution/evaluation entry point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class ContractError(ValueError):
    """A DataFrame did not conform to one of the panel contracts."""


def _require_datetime_index(df: pd.DataFrame, contract: str) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        msg = (
            f"{contract}: expected a DatetimeIndex, got {type(df.index).__name__}. "
            f"Panels are date x symbol wide tables — call "
            f"df.set_index(pd.to_datetime(...)) before passing it in."
        )
        raise ContractError(msg)
    if not df.index.is_monotonic_increasing:
        msg = f"{contract}: DatetimeIndex is not sorted ascending. Call df.sort_index() first."
        raise ContractError(msg)


def _require_non_empty(df: pd.DataFrame, contract: str) -> None:
    if df.empty:
        msg = f"{contract}: DataFrame is empty."
        raise ContractError(msg)


def validate_market_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a MarketPanel: date x symbol wide table of a single field
    (e.g. close, volume) — the shape ``data.load_market_panel`` produces."""
    _require_non_empty(df, "MarketPanel")
    _require_datetime_index(df, "MarketPanel")
    return df


def validate_factor_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a FactorPanel: date x symbol factor values for one factor."""
    _require_non_empty(df, "FactorPanel")
    _require_datetime_index(df, "FactorPanel")
    return df


def validate_score_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a ScorePanel: date x symbol model scores.

    The ml side-car's produced artifact (ADR-0009): ``ml.train_and_score``
    emits it, ``ml.save_score_panel`` persists it under
    ``data_cache/ml_data/score_panels/``. It reaches the main chain as a
    file, never via import — strategies/ has zero ML coupling.
    """
    _require_non_empty(df, "ScorePanel")
    _require_datetime_index(df, "ScorePanel")
    return df


def validate_weights(df: pd.DataFrame) -> pd.DataFrame:
    """Validate Weights: date x symbol target portfolio weights.

    Does not require weights to sum to 1 per row (long/short, cash-holding,
    and quantile-subset strategies all legitimately violate that), but does
    require the frame to be finite and index/columns well-formed.
    """
    _require_non_empty(df, "Weights")
    _require_datetime_index(df, "Weights")
    finite = df.fillna(0.0).to_numpy()
    if not np.isfinite(finite).all():
        msg = "Weights: contains inf/-inf. Clip or fillna before backtesting."
        raise ContractError(msg)
    return df


def validate_returns_panel(df: pd.DataFrame, *, forward: bool = False) -> pd.DataFrame:
    """Validate a ReturnsPanel: date x symbol returns.

    Args:
        forward: the default (False) is the ``execute_weights`` convention —
            ``returns.loc[t]`` is the return REALIZED at t (e.g.
            ``close.pct_change()``), not a forward-looking return. Pass
            ``forward=True`` for panels deliberately built as multi-day
            forward returns (e.g. IC-decay targets), which widens the
            magnitude sanity check below since those compound over more days.
    """
    _require_non_empty(df, "ReturnsPanel")
    _require_datetime_index(df, "ReturnsPanel")
    finite = df.fillna(0.0).to_numpy()
    if not np.isfinite(finite).all():
        msg = "ReturnsPanel: contains inf/-inf."
        raise ContractError(msg)
    threshold = 5.0 if forward else 1.0
    if (df.abs() > threshold).to_numpy().mean() > 0.5:
        msg = (
            f"ReturnsPanel: more than half of values have |return| > {threshold} "
            f"({threshold * 100:.0f}%) — this usually means prices were passed "
            f"instead of returns (did you forget .pct_change()?)."
        )
        raise ContractError(msg)
    return df


__all__ = [
    "ContractError",
    "validate_factor_panel",
    "validate_market_panel",
    "validate_returns_panel",
    "validate_score_panel",
    "validate_weights",
]
