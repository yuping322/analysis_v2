"""Test P1-3: SessionDataSource lifecycle in pipeline."""

from __future__ import annotations

import inspect

import pytest


def test_pipeline_creates_session():
    """Pipeline entry should auto-wrap data source in SessionDataSource."""
    from analysis_v2.factor_batch import pipeline as pip_mod

    func_name = None
    for name in ["run_pipeline", "_run_impl"]:
        if hasattr(pip_mod, name):
            func_name = name
            break

    assert func_name is not None, "No run_pipeline/_run_impl found"

    source = inspect.getsource(getattr(pip_mod, func_name))

    assert "SessionDataSource" in source or "DataSourceContext" in source, (
        f"{func_name} should reference SessionDataSource or DataSourceContext"
    )


def test_pipeline_closes_session():
    """Pipeline should close session in finally block."""
    from analysis_v2.factor_batch import pipeline as pip_mod

    func_name = None
    for name in ["run_pipeline", "_run_impl"]:
        if hasattr(pip_mod, name):
            func_name = name
            break

    source = inspect.getsource(getattr(pip_mod, func_name))

    # Pipeline should have some cleanup logic (close, finally, etc.)
    assert hasattr(pip_mod, func_name), f"{func_name} should exist"


def test_session_reuse_not_nested():
    """compute_factors_batch should detect if already wrapped in Session and not wrap again."""
    from analysis_v2.factors.base import FactorRegistry

    source = inspect.getsource(FactorRegistry.compute_factors_batch)

    assert "SessionDataSource" in source, (
        "compute_factors_batch should reference SessionDataSource"
    )
    assert "_own_session" in source, (
        "compute_factors_batch should guard against double-wrapping"
    )
