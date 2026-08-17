"""Conditional factor-set dispatch (improvement I3 v2 revision).

Two paths:

  - **Unidimensional** (regime, sentiment_cycle): one ``pd.Series(date -> label)``.
    group-by-branch algorithm: 4 branches = 4 op calls (not 250 per-day).
    NaN-initialized composite (so inactive days are excluded by top-K).

  - **Cross-section** (market_state): ``pd.DataFrame(date x symbol -> label)``.
    Chunk loop over ``chunk_days`` trading days; per-chunk per-branch mask.

Both paths:
  - Never materialize 4 parallel full panels simultaneously.
  - Apply per-branch compose ops only to the subset of dates/symbols
    actually active in that branch.
  - Use ``np.nan`` initialization (NOT 0.0) so the top-K selection naturally
    drops rows with no active branch.

Memory budget (I3 §内存量级):
  - unidim + 4 branches: ~5 KB
  - cross-section + 4 branches, chunk=60: ~9 MB
  - cross-section + 4 branches, chunk=full: ~44 MB
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.strategies._runtime.weight.compose import resolve_compose_op
from analysis_v2.strategies.config import WeightComposeSpec


@dataclass(frozen=True)
class BranchSpec:
    """One branch of a ConditionalFactorSets.

    Mirrors the directional_weights + negate + standardize + weight_compose
    fields of StrategyMeta but scoped to a single branch.
    """

    directional_weights: dict[str, float] = field(default_factory=dict)
    negate_factors: tuple[str, ...] = ()
    standardize: str = "raw"  # raw | zscore | rank_pct
    weight_compose: str = ""  # "" -> equal
    cash_pct: float = 0.0  # 0..1; >= 1.0 means full-cash day


@dataclass(frozen=True)
class ConditionalFactorSets:
    """Unidimensional conditional (regime / sentiment_cycle)."""

    condition_key: str  # "regime" | "sentiment_cycle" | "market_state"
    condition_provider: str  # FQ function name returning pd.Series(date -> label)
    branches: dict[str, BranchSpec]
    hysteresis_days: int = 0
    cross_section: bool = False
    chunk_days: int = 60

    def __post_init__(self) -> None:
        if not self.branches:
            raise ValueError("ConditionalFactorSets.branches cannot be empty")
        if self.condition_key not in ("regime", "sentiment_cycle", "market_state"):
            raise ValueError(
                f"unknown condition_key {self.condition_key!r}; "
                f"valid: regime, sentiment_cycle, market_state"
            )


CrossSectionConditionalSets = ConditionalFactorSets  # alias for v2 naming


# ═══════════════════════════════════════════════════════════════════════════
# Unidimensional dispatch (group-by-branch)
# ═══════════════════════════════════════════════════════════════════════════


def generate_conditional(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame | None,
    close_panel: pd.DataFrame,
    meta: Any,
    label_series: pd.Series,
    cond: ConditionalFactorSets,
    top_k: int,
    rebalance_days: int = 1,
) -> pd.DataFrame:
    """Generate weights under a unidimensional condition (regime).

    Algorithm:
      1. Apply hysteresis (if requested).
      2. Group dates by branch label; call the branch's compose op ONCE
         per branch on the active-date slice (NOT per-day).
      3. Write branch scores into the NaN-initialized composite.
      4. Run top-K selection.
      5. Apply rebalance mask.

    ``cash_pct >= 1.0`` is treated as a full-cash day: leave NaN so top-K
    drops it. ``0 < cash_pct < 1.0`` scales weights by ``(1 - cash_pct)``
    AFTER top-K.
    """
    if cond.cross_section:
        return generate_cross_section_conditional(
            factor_panels, returns_panel, close_panel, meta, label_series, cond, top_k
        )

    label_series = label_series.reindex(close_panel.index).ffill()
    if cond.hysteresis_days > 0:
        label_series = _hysteresis_smooth(label_series, cond.hysteresis_days)

    out_composite = pd.DataFrame(
        np.nan, index=close_panel.index, columns=close_panel.columns
    )
    seen: set[str] = set()
    for label in label_series.dropna().unique():
        if label in seen:
            continue
        seen.add(label)
        branch = cond.branches.get(label)
        if branch is None or branch.cash_pct >= 1.0:
            continue
        active_dates = label_series[label_series == label].index
        if len(active_dates) == 0:
            continue
        sub_close = close_panel.loc[active_dates]
        sub_returns = (
            returns_panel.reindex(
                index=active_dates,
                columns=close_panel.columns,
            )
            if returns_panel is not None
            else None
        )
        sub_panels = {
            k: v.reindex(index=active_dates, columns=close_panel.columns)
            for k, v in factor_panels.items()
            if not v.empty
        }
        if not sub_panels:
            continue

        # Branch-local StrategyMeta proxy: just enough for the op to read
        # directional_weights / standardize / weight_compose.
        branch_meta = _branch_meta_proxy(branch, meta)
        op_name = branch.weight_compose or "equal"
        try:
            op = resolve_compose_op(op_name)
        except KeyError:
            op = resolve_compose_op("equal")
        sub_composite = op(sub_panels, sub_returns, sub_close, branch_meta)
        # Align on common columns
        common_cols = out_composite.columns.intersection(sub_composite.columns)
        out_composite.loc[active_dates, common_cols] = sub_composite.loc[
            active_dates, common_cols
        ].values

    from analysis_v2.strategies._runtime.selection import (
        apply_rebalance_mask,
        topk_equal_weights,
    )

    weights = topk_equal_weights(out_composite, top_k)
    # Apply cash_pct scaling post top-K (per-branch — simple approach: take
    # the max cash_pct among branches active on each date).
    cash_per_day = pd.Series(0.0, index=weights.index)
    for label in label_series.unique():
        if pd.isna(label):
            continue
        branch = cond.branches.get(label)
        if branch is None:
            continue
        active = label_series[label_series == label].index
        cash_per_day.loc[active] = cash_per_day.loc[active].clip(lower=branch.cash_pct)
    weights = weights.mul(1.0 - cash_per_day.clip(upper=1.0), axis=0)
    weights = apply_rebalance_mask(weights, rebalance_days)
    return weights


def generate_cross_section_conditional(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame | None,
    close_panel: pd.DataFrame,
    meta: Any,
    label_panel: pd.DataFrame,
    cond: ConditionalFactorSets,
    top_k: int,
) -> pd.DataFrame:
    """Cross-section dispatch — label_panel is ``DataFrame(date x symbol)``.

    Chunk loop over ``chunk_days``; per-chunk per-branch mask dispatch.
    """
    from analysis_v2.strategies._runtime.selection import topk_equal_weights

    out = pd.DataFrame(
        np.nan, index=close_panel.index, columns=close_panel.columns
    )
    n_days = len(close_panel.index)
    chunk = max(1, int(cond.chunk_days))
    for start in range(0, n_days, chunk):
        end = min(start + chunk, n_days)
        date_slice = close_panel.index[start:end]
        chunk_close = close_panel.loc[date_slice]
        chunk_labels = label_panel.reindex(
            index=date_slice,
            columns=close_panel.columns,
        )
        chunk_returns = (
            returns_panel.reindex(
                index=date_slice,
                columns=close_panel.columns,
            )
            if returns_panel is not None
            else None
        )
        for label_name, branch in cond.branches.items():
            if branch.cash_pct >= 1.0:
                continue
            mask = chunk_labels == label_name
            if not mask.values.any():
                continue
            sub_factor_panels = {
                k: v.reindex(
                    index=date_slice,
                    columns=close_panel.columns,
                ).where(mask)
                for k, v in factor_panels.items()
            }
            branch_meta = _branch_meta_proxy(branch, meta)
            op_name = branch.weight_compose or "equal"
            try:
                op = resolve_compose_op(op_name)
            except KeyError:
                op = resolve_compose_op("equal")
            chunk_composite = op(
                sub_factor_panels,
                chunk_returns,
                chunk_close,
                branch_meta,
            )
            out.loc[date_slice] = out.loc[date_slice].where(
                ~mask,
                chunk_composite.where(mask),
            )
    return topk_equal_weights(out, top_k)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _hysteresis_smooth(label: pd.Series, n: int) -> pd.Series:
    """Replace each label with the mode over the trailing ``n`` days.

    Simple smoothing: rolling-mode over a window. For short windows, falls
    back to the original label if no mode can be computed.
    """
    if n <= 1 or label.empty:
        return label
    # Compute rolling mode via apply (slow but correct for short n).
    def _mode(s: pd.Series) -> Any:
        if s.empty:
            return np.nan
        m = s.mode(dropna=True)
        return m.iloc[0] if not m.empty else s.iloc[-1]

    return label.rolling(window=n, min_periods=1).apply(_mode, raw=False)


class _BranchMetaProxy:
    """Lightweight proxy exposing only the fields the compose ops need.

    Avoids mutating the real ``StrategyMeta`` (which is frozen dataclass-
    like; mutating ``config`` would leak into other runs).
    """

    def __init__(self, branch: BranchSpec, parent: Any) -> None:
        self._branch = branch
        self._parent = parent

    @property
    def directional_weights(self) -> dict[str, float]:
        return dict(self._branch.directional_weights)

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._branch.directional_weights)

    @property
    def negate_factors(self) -> list[str]:
        return list(self._branch.negate_factors)

    @property
    def standardize(self) -> str:
        return self._branch.standardize

    @property
    def weight_compose(self) -> Any:
        if self._branch.weight_compose:
            return WeightComposeSpec.parse(self._branch.weight_compose)
        return getattr(self._parent, "weight_compose", None)


def _branch_meta_proxy(branch: BranchSpec, parent: Any) -> _BranchMetaProxy:
    return _BranchMetaProxy(branch, parent)
