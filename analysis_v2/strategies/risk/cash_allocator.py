"""CashAllocator — bear-market cash control.

The :class:`CashAllocator` interface maps a per-date *regime signal* in [0,1]
to a target *exposure* in [min_cash_ratio, 1]. By default exposure is just
the regime signal itself (linear), so a bear signal near 0 yields near-zero
exposure and row sum of weights shrinks accordingly.

``execute_weights`` natively accepts rows that sum to less than 1 — the
difference is treated as a cash position (no turnover, no return).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Hashable

import numpy as np
import pandas as pd


class CashAllocator(ABC):
    """Abstract allocator: regime_score -> exposure."""

    @abstractmethod
    def exposure(self, regime_signal: float, **ctx: object) -> float:
        """Return target exposure for a single regime score.

        Args:
            regime_signal: float in [0,1]. 0=bear, 1=bull.

        Returns:
            float in [min_cash_ratio, 1]. The remainder (1 - exposure) is
            implicitly a cash position.
        """


@dataclass
class ContinuousCashAllocator(CashAllocator):
    """Linear mapping: exposure = clamp(regime_signal, min_cash_ratio, 1).

    This is the default. regime_score=0.8 → exposure=0.8, leaving 20% cash.
    """

    min_cash_ratio: float = 0.0

    def exposure(self, regime_signal: float, **ctx: object) -> float:
        r = float(regime_signal)
        # Below min_cash_ratio (bear case), clamp to min_cash_ratio only when
        # regime is below the floor; this is identical to max().
        return max(self.min_cash_ratio, r)


@dataclass
class ThresholdCashAllocator(CashAllocator):
    """3-tier step function: bear / neutral / bull.

    Below ``low_threshold`` → ``cash_ratio_low`` (default 100% cash → 0% exposure)
    Above ``high_threshold`` → ``cash_ratio_high`` (default 0% cash → 100% exposure)
    In-between → ``cash_ratio_mid`` (default 50% cash → 50% exposure)

    Note: ``cash_ratio_*`` are cash proportions (= 1 - exposure); the field
    name reflects how callers usually talk about it.
    """

    low_threshold: float = 0.3
    high_threshold: float = 0.7
    cash_ratio_low: float = 1.0
    cash_ratio_mid: float = 0.5
    cash_ratio_high: float = 0.0

    def exposure(self, regime_signal: float, **ctx: object) -> float:
        r = float(regime_signal)
        if r <= self.low_threshold:
            return 1.0 - self.cash_ratio_low
        if r >= self.high_threshold:
            return 1.0 - self.cash_ratio_high
        return 1.0 - self.cash_ratio_mid


def apply_cash_to_weights(
    weights: pd.DataFrame,
    allocator: CashAllocator,
    regime_signal: pd.Series,
) -> pd.DataFrame:
    """Pre-multiply ``weights`` row-by-row by the allocator exposure.

    The resulting matrix has rows that may sum to < 1 — the gap is implicit
    cash and is handled natively by :func:`execute_weights`.
    """
    if not isinstance(weights, pd.DataFrame):
        raise TypeError(f"weights must be a DataFrame, got {type(weights)}")
    if not isinstance(regime_signal, pd.Series):
        raise TypeError(
            f"regime_signal must be a Series, got {type(regime_signal)}"
        )

    common = weights.index.intersection(regime_signal.index)
    if len(common) == 0:
        raise ValueError("no overlapping dates between weights and regime_signal")

    # Vectorised exposure lookup: build exposure_series aligned to weights.index.
    aligned_regime = regime_signal.reindex(weights.index)
    # Fill gaps by neutral (0.5) to avoid zeroing exposures silently.
    aligned_regime = aligned_regime.fillna(0.5)

    exposure_values = np.array(
        [allocator.exposure(float(r)) for r in aligned_regime.values]
    )
    exposure_df = pd.DataFrame(
        np.tile(exposure_values.reshape(-1, 1), (1, weights.shape[1])),
        index=weights.index,
        columns=weights.columns,
    )
    out = weights.mul(exposure_df, fill_value=0.0)
    return out
