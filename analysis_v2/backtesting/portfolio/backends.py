"""Solver backend resolution for ``PortfolioBuilder`` (T2).

Currently only the cvxpy/OSQP backend is supported — this module exists as
a seam so T4 can add alternative backends without touching
``builder.py``'s solve logic. See
``docs/plans/backend_tasks/T2_qp_descent.md`` §3.1.
"""

from __future__ import annotations

from typing import Any

from analysis_v2.core.exceptions import SolverUnavailable

SUPPORTED_BACKENDS: tuple[str, ...] = ("cvxpy",)


def resolve_backend(backend: str) -> Any:
    """Resolve ``backend`` to its solver module.

    Raises
    ------
    SolverUnavailable
        ``backend`` is not one of ``SUPPORTED_BACKENDS``, or the backend's
        package (cvxpy) is not installed.
    """
    if backend not in SUPPORTED_BACKENDS:
        msg = (
            f"Unsupported backend {backend!r}; supported backends: {SUPPORTED_BACKENDS}"
        )
        raise SolverUnavailable(msg)

    try:
        import cvxpy as cp
    except ImportError as e:
        install_msg = (
            "cvxpy is not installed. cvxpy/osqp are required dependencies "
            "(see pyproject.toml) — run `uv sync`, or "
            "`pip install cvxpy>=1.4 osqp>=0.6`."
        )
        raise SolverUnavailable(install_msg) from e

    return cp


__all__ = ["SUPPORTED_BACKENDS", "resolve_backend"]
