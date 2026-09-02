"""ConstraintDiagnostics — T4 failure-path reporting (§3.5/§4.6).

Two jobs, both delegated to this module so ``builder.py`` stays orchestration
only:

1. **Compliance report** on a successful solve — realized value vs. the
   configured bound for every active constraint group, so ``BuildResult``
   carries the audit evidence T10 needs, not just the raw weights.
2. **Infeasibility diagnosis** — when the full problem is infeasible, a
   leave-one-out (LOO) search: drop each *named* constraint group in turn and
   re-check feasibility. A group whose removal alone restores feasibility is
   a *conflict participant*. This is deliberately simple (no combinatorial
   search over pairs) but it is exactly what LOO needs to expose a genuine
   two-constraint mutual exclusion: dropping *either* one alone unblocks the
   problem, so both surface in ``conflicts`` — see
   ``docs/plans/backend_tasks/T4_portfolio_builder.md`` §3.5 / 验收判据 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_FEASIBLE_STATUSES = {"optimal", "optimal_inaccurate"}


@dataclass(frozen=True)
class ConstraintReport:
    """Realized value vs. configured bound for one named constraint group."""

    name: str
    detail: str
    satisfied: bool | None = None


@dataclass(frozen=True)
class ConstraintDiagnostics:
    """Diagnostics attached to every ``BuildResult`` (success) and to every
    ``InfeasibleConstraints`` raised (failure)."""

    status: str
    reports: tuple[ConstraintReport, ...] = ()
    conflicts: tuple[str, ...] = ()
    relaxed: tuple[str, ...] = ()
    notes: str = ""


_NON_DROPPABLE_GROUPS = frozenset({"budget"})


def diagnose_infeasibility(
    groups: list[tuple[str, list[Any]]],
    w: Any,
    cp: Any,
    solver_kwargs: dict[str, Any],
    non_droppable: frozenset[str] = _NON_DROPPABLE_GROUPS,
) -> ConstraintDiagnostics:
    """Leave-one-out feasibility search over named constraint groups.

    Re-solves a pure feasibility problem (``minimize ||w||^2``, ignoring the
    caller's real objective — the objective is irrelevant to whether the
    feasible region is empty) once per *droppable* group, with that group's
    constraints excluded. Groups whose removal alone makes the problem
    solvable are reported in ``conflicts``.

    ``non_droppable`` (default: ``{"budget"}``) is never a candidate for
    removal — ``sum(w) == 1`` isn't a configurable ``ConstraintSet`` field a
    user could relax, and dropping it trivially "fixes" almost any
    infeasibility (the zero vector satisfies most remaining bound
    constraints), which would drown out the actual conflicting fields in
    every report. It is still solved-with in every trial and still gets a
    report entry, just never a drop candidate.
    """
    feasibility_objective = cp.Minimize(cp.sum_squares(w))
    reports: list[ConstraintReport] = []
    conflicts: list[str] = []

    for i, (name, _cons) in enumerate(groups):
        if name in non_droppable:
            reports.append(
                ConstraintReport(
                    name=name,
                    detail="structural — not a drop candidate",
                    satisfied=None,
                )
            )
            continue

        trial = [c for j, (_, cons) in enumerate(groups) for c in cons if j != i]
        prob = cp.Problem(feasibility_objective, trial)
        try:
            prob.solve(**solver_kwargs)
            status = str(prob.status)
        except Exception as exc:  # diagnostic path, must not crash the caller
            reports.append(
                ConstraintReport(
                    name=name, detail=f"re-solve raised {exc!r}", satisfied=None
                )
            )
            continue

        restores = status in _FEASIBLE_STATUSES
        reports.append(
            ConstraintReport(
                name=name,
                detail=f"dropping {name!r} alone -> status={status}",
                satisfied=restores,
            )
        )
        if restores:
            conflicts.append(name)

    notes = ""
    if not conflicts:
        notes = (
            "removing any single constraint group did not restore "
            "feasibility — the conflict involves 3+ constraints "
            "simultaneously, or the problem is infeasible independent of "
            "these named groups (e.g. bounds/budget alone)."
        )

    return ConstraintDiagnostics(
        status="infeasible",
        reports=tuple(reports),
        conflicts=tuple(conflicts),
        notes=notes,
    )


__all__ = ["ConstraintDiagnostics", "ConstraintReport", "diagnose_infeasibility"]
