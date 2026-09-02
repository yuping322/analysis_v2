"""Portfolio construction — constraint contracts (T3) and the solver-facing
builder (T2). See ``docs/plans/backend_tasks/T3_constraint_set.md`` and
``docs/plans/backend_tasks/T2_qp_descent.md``.
"""

from __future__ import annotations

from portfolio_lab.portfolio.builder import BuildResult, PortfolioBuilder
from portfolio_lab.portfolio.constraints import (
    ConstraintSet,
    validate_constraint_set,
)

__all__ = [
    "BuildResult",
    "ConstraintSet",
    "PortfolioBuilder",
    "validate_constraint_set",
]
