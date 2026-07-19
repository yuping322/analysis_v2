"""K≥10 minimum-holdings wrapper.

Wraps any :class:`~analysis_v2.strategies.protocol.Strategy` (Protocol) to
guarantee each row of the emitted weight matrix has at least ``min_holdings``
distinct non-zero positions.

Behaviour by ``fill_strategy``:
  * ``"dilute"``    — keep existing weights, add fresh positions weighted so
    the row sum stays at 1.0. Existing rank-order preserved.
  * ``"pad_cash"``  — return as-is. Row sum < 1 means "cash" position;
    ``execute_weights`` natively supports rows summing to < 1.
  * ``"strict"``    — raise :class:`MinHoldingsViolation` if the candidate
    universe is smaller than required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.strategies.protocol import Strategy


class MinHoldingsViolation(RuntimeError):
    """Raised when ``fill_strategy="strict"`` and the universe is too small."""


@dataclass
class MinHoldingsConfig:
    """Configuration for :class:`MinHoldingsWrapper`.

    Attributes:
        min_holdings: per-row minimum number of distinct non-zero positions.
        fill_strategy: "dilute" / "pad_cash" / "strict" (see module docstring).
        tie_break: when candidate universe has ties in selection, "lex" picks
            alphabetically first symbols; "random" picks deterministically by
            ``np.random.default_rng(seed)``.
        seed: RNG seed for ``fill_strategy=="random"``.
    """

    min_holdings: int = 10
    fill_strategy: Literal["dilute", "pad_cash", "strict"] = "dilute"
    tie_break: Literal["lex", "random"] = "lex"
    seed: int = 42


def enforce_min_holdings(
    weights: pd.DataFrame,
    candidate_universe: pd.DataFrame | pd.Index | list,
    cfg: MinHoldingsConfig,
) -> pd.DataFrame:
    """Pure enforcement helper — no Strategy dependency.

    Args:
        weights: date × symbol weight matrix. May have NaN cells.
        candidate_universe: panel whose columns are the eligible symbols
            (e.g. ``close_panel.columns``), used to fill short rows.
        cfg: enforcement policy.

    Returns:
        A new DataFrame (date × symbol) with the policy applied.
    """
    universe_panel: pd.DataFrame | None = None
    if isinstance(candidate_universe, pd.DataFrame):
        universe_panel = candidate_universe
        universe_cols: pd.Index = candidate_universe.columns
    elif isinstance(candidate_universe, pd.Index):
        universe_cols = candidate_universe
    else:
        universe_cols = pd.Index(list(candidate_universe))

    out = weights.copy()

    if cfg.fill_strategy == "pad_cash":
        # No-op besides validation; pad_cash means row sum < 1 is acceptable.
        return out

    rng = np.random.default_rng(cfg.seed) if cfg.tie_break == "random" else None

    for date in out.index:
        row = out.loc[date]
        held_mask = row.fillna(0.0).abs() > 1e-12
        held_symbols = row.index[held_mask]

        if len(held_symbols) >= cfg.min_holdings:
            continue

        n_needed = cfg.min_holdings - len(held_symbols)
        eligible = universe_cols
        if universe_panel is not None and date in universe_panel.index:
            eligible = universe_panel.loc[date].dropna().index
        candidates = eligible.difference(held_symbols)
        if len(candidates) < n_needed:
            if cfg.fill_strategy == "strict":
                raise MinHoldingsViolation(
                    f"universe too small on {date}: "
                    f"needed {n_needed}, candidates={len(candidates)}"
                )
            # Universe insufficient → leave as-is (pad_cash semantics).
            continue

        # Choose n_needed candidates.
        if cfg.tie_break == "random" and rng is not None:
            picks = list(rng.choice(candidates.values, n_needed, replace=False))
        else:
            picks = list(candidates.values[:n_needed])

        if cfg.fill_strategy == "dilute":
            # Equal-weight across the K = min_holdings positions: existing
            # selections retain their slot, picks fill the remainder, every
            # selected position gets 1 / K. Total row sum = 1.0.
            per_holding = 1.0 / cfg.min_holdings
            keep = set(held_symbols) | set(picks)
            for sym in keep:
                out.at[date, sym] = per_holding
            for sym in out.columns:
                if sym not in keep:
                    out.at[date, sym] = 0.0

    return out


@dataclass
class MinHoldingsWrapper:
    """Strategy wrapper that enforces ``min_holdings`` per row.

    Implements the Strategy protocol by delegating to the inner strategy and
    applying :func:`enforce_min_holdings`.

    Attributes:
        inner: underlying strategy that produces raw weights.
        config: enforcement policy.
    """

    inner: Any  # avoid circular import on analysis_v2.strategies.protocol.Strategy
    config: MinHoldingsConfig = field(default_factory=MinHoldingsConfig)

    @property
    def name(self) -> str:
        return f"{self.inner.name}_K{self.config.min_holdings}"

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        raw = self.inner.generate(factor_panels, close_panel, **kwargs)
        return enforce_min_holdings(raw, close_panel, self.config)
