"""StrategyMeta field registry — extension point for new declarative fields.

Every P-x stage that adds fields to ``StrategyMeta`` must register them here
so the rule-3 v2 guard ``test_strategy_meta_field_registration`` can verify
that the field set is tracked.

Convention:

    register_field(FieldSpec(
        name="...",
        type=...,
        default=...,
        validator=lambda v: ...,
        added_in_phase="P0",  # or "P1", "P2", ...
        description="...",
    ))

FieldSpec is **declarative metadata** — the dataclass fields on
``StrategyMeta`` are the actual storage. Validation runs through
``validate_meta(meta)`` and may also be re-checked at compile time by
``strategies.compiler.build_strategy``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from analysis_v2.backtesting.portfolio.constraints import ConstraintSet
from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec


@dataclass(frozen=True)
class FieldSpec:
    """Declaration of one StrategyMeta field added by a P-x stage."""

    name: str
    type: type | tuple[type, ...]
    default: Any
    validator: Callable[[Any], bool]
    added_in_phase: str  # "P0" / "P1" / "P2" / "P3"
    description: str


_FIELD_REGISTRY: list[FieldSpec] = []


def register_field(spec: FieldSpec) -> None:
    """Append a field spec to the registry. Idempotent by name."""
    if any(s.name == spec.name for s in _FIELD_REGISTRY):
        return
    _FIELD_REGISTRY.append(spec)


def all_registered_fields() -> list[str]:
    """Return all registered field names in registration order."""
    return [s.name for s in _FIELD_REGISTRY]


def get_fields_in_phase(phase: str) -> list[FieldSpec]:
    """Return all FieldSpecs registered for a given phase."""
    return [s for s in _FIELD_REGISTRY if s.added_in_phase == phase]


# ═══════════════════════════════════════════════════════════════════════════
# P0 field registrations
# ═══════════════════════════════════════════════════════════════════════════


def _is_factor_weight_dict(v: Any) -> bool:
    if not isinstance(v, dict):
        return False
    return all(
        isinstance(k, str) and isinstance(val, (int, float)) for k, val in v.items()
    )


def _is_string_list(v: Any) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def _is_in(v: Any, choices: tuple[str, ...]) -> bool:
    return isinstance(v, str) and v in choices


def _is_int_in_range(v: Any, lo: int, hi: int) -> bool:
    return isinstance(v, int) and lo <= v <= hi


def _is_int_ge(v: Any, lo: int) -> bool:
    return isinstance(v, int) and v >= lo


register_field(
    FieldSpec(
        name="directional_weights",
        type=dict,
        default={},
        validator=_is_factor_weight_dict,
        added_in_phase="P0",
        description="Factor name -> signed weight (negative flips direction).",
    )
)

register_field(
    FieldSpec(
        name="negate_factors",
        type=list,
        default=[],
        validator=_is_string_list,
        added_in_phase="P0",
        description="Subset of factor names to multiply by -1 before blending.",
    )
)

register_field(
    FieldSpec(
        name="cross_section_weighting",
        type=str,
        default="equal",
        validator=lambda v: _is_in(v, ("equal", "zscore", "rank_pct")),
        added_in_phase="P0",
        description="How to aggregate scores across the cross-section before selection.",
    )
)

register_field(
    FieldSpec(
        name="standardize",
        type=str,
        default="raw",
        validator=lambda v: _is_in(v, ("raw", "zscore", "rank_pct")),
        added_in_phase="P0",
        description="Per-factor transformation applied inside the compose op.",
    )
)

register_field(
    FieldSpec(
        name="weight_compose",
        type=WeightComposeSpec,
        default=WeightComposeSpec(),
        validator=lambda v: isinstance(v, WeightComposeSpec),
        added_in_phase="P0",
        description="Composite-score blending algorithm (equal / ic_weighted / ...).",
    )
)

register_field(
    FieldSpec(
        name="top_k",
        type=int,
        default=30,
        validator=lambda v: _is_int_in_range(v, 1, 1000),
        added_in_phase="P0",
        description="Number of symbols to select per rebalance.",
    )
)

register_field(
    FieldSpec(
        name="rebalance_days",
        type=int,
        default=5,
        validator=lambda v: _is_int_in_range(v, 1, 252),
        added_in_phase="P0",
        description="Trading days between rebalances.",
    )
)

register_field(
    FieldSpec(
        name="min_factors_required",
        type=int,
        default=2,
        validator=lambda v: _is_int_ge(v, 1),
        added_in_phase="P0",
        description="Minimum number of factors with non-null data required to compute score.",
    )
)


# ═══════════════════════════════════════════════════════════════════════════
# T3 field registration (2026-08-21) — docs/plans/backend_tasks/T3_constraint_set.md
# ═══════════════════════════════════════════════════════════════════════════

register_field(
    FieldSpec(
        name="constraints",
        type=(ConstraintSet, type(None)),
        default=None,
        validator=lambda v: v is None or isinstance(v, ConstraintSet),
        added_in_phase="T3",
        description=(
            "Declarative portfolio constraint set (individual-stock/style/"
            "industry deviation, holdings, turnover, objective); solver-free "
            "(see backtesting/portfolio/constraints.py)."
        ),
    )
)


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════


def validate_meta(meta: StrategyMeta) -> list[str]:
    """Run all registered validators against ``meta``.

    Returns a list of error messages (empty if all pass). Errors include
    the field name, the actual value, and the validator's complaint.
    """
    errors: list[str] = []
    for spec in _FIELD_REGISTRY:
        val = getattr(meta, spec.name, None)
        try:
            if not spec.validator(val):
                errors.append(
                    f"{spec.name}: validator returned False "
                    f"(type={type(val).__name__}, value={val!r})"
                )
        except Exception as e:  # pragma: no cover - defensive
            errors.append(f"{spec.name}: validator raised {e!r}")
    return errors
