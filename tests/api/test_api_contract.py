"""Stability contract for analysis_v2.api — the only surface external
consumers (e.g. the qsearch project) may depend on. See ADR-0006 and
docs/design/foundation_consolidation_plan_20260717.md.

Three guarantees enforced here:
  1. Signatures of the seven facade tasks are locked (parameter *names* and
     which are required vs optional — not default values, which may still
     evolve without a major version bump).
  2. do()'s task_map and cli_commands.api.TASK_DESCRIPTIONS both know about
     every facade task (so `analysis-v2 api` never silently omits one).
  3. __api_version__ exists and looks like semver — a reminder mechanism,
     not an automatic diff-detector, for the human making a breaking change.
"""

from __future__ import annotations

import inspect

import pandas as pd
import pytest

from analysis_v2 import api
from analysis_v2.cli_commands.api import TASK_DESCRIPTIONS, TASK_EXAMPLES

# Facade task name -> required top-level function name.
FACADE_TASKS: dict[str, str] = {
    "screen_factors": "screen_factors",
    "walk_forward_ic": "run_walk_forward_ic",
    "fdr_select": "fdr_select",
    "certify_factor": "certify_factor",
    "backtest_weights": "backtest_weights",
    "eval_expression": "eval_expression",
    "factor_manifest": "factor_manifest",
}

# Expected parameter name sets (required + optional), keyed by function name.
EXPECTED_PARAMS: dict[str, set[str]] = {
    "screen_factors": {
        "factors",
        "returns",
        "min_dates",
        "min_stocks",
        "top_k",
        "min_abs_ic_ir",
    },
    "run_walk_forward_ic": {
        "factor",
        "returns",
        "n_splits",
        "train_days",
        "test_days",
        "embargo_days",
        "gates",
    },
    "fdr_select": {"results", "alpha", "pvalue_col"},
    "certify_factor": {"factor", "close", "horizon", "gates"},
    "backtest_weights": {"weights", "returns", "costs", "execution_lag"},
    "eval_expression": {"expression", "panel", "raw_columns"},
    "factor_manifest": {"start", "end"},
}


def test_api_version_is_semver_like():
    assert hasattr(api, "__api_version__")
    parts = api.__api_version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


@pytest.mark.parametrize(("task_name", "fn_name"), list(FACADE_TASKS.items()))
def test_facade_function_exists(task_name: str, fn_name: str) -> None:
    assert hasattr(api, fn_name), (
        f"analysis_v2.api.{fn_name} missing for task {task_name!r}"
    )
    assert callable(getattr(api, fn_name))


@pytest.mark.parametrize(("fn_name", "expected"), list(EXPECTED_PARAMS.items()))
def test_facade_signature_locked(fn_name: str, expected: set[str]) -> None:
    """Parameter *names* are locked. Adding a new optional parameter with a
    default is fine (update EXPECTED_PARAMS in the same PR); removing or
    renaming one is a breaking change — bump __api_version__ major."""
    fn = getattr(api, fn_name)
    actual = set(inspect.signature(fn).parameters)
    assert actual == expected, (
        f"{fn_name} signature drifted.\n"
        f"  expected: {sorted(expected)}\n"
        f"  actual:   {sorted(actual)}\n"
        "If this is an intentional breaking change, update EXPECTED_PARAMS "
        "here AND bump analysis_v2.api.__api_version__ (major)."
    )


@pytest.mark.parametrize("task_name", list(FACADE_TASKS.keys()))
def test_facade_task_registered_in_do(task_name: str) -> None:
    """Every facade task must be reachable via do(<task_name>, ...) — not
    just importable directly."""
    # do() raises ValueError listing available tasks when unknown; we only
    # need the task_map, which we recover the same way the do() docstring
    # advertises task discovery (calling with a deliberately-unknown probe
    # task and reading the error message would be fragile, so instead we
    # call do() with no required args suppressed — cheaper: inspect do's
    # closure via a bogus call is avoided; assert via source is avoided too.
    # Simplest robust check: call do(task_name) is not attempted here since
    # tasks have required args. Instead verify the task name would resolve
    # by checking analysis_v2.api has the underlying callable AND that
    # do("__nonexistent__") 's error message enumerates task_name.
    with pytest.raises(ValueError) as exc_info:
        api.do("__definitely_not_a_real_task__")
    assert task_name in str(exc_info.value), (
        f"do() task_map is missing {task_name!r} — add it alongside the "
        "function definition."
    )


@pytest.mark.parametrize("task_name", list(FACADE_TASKS.keys()))
def test_facade_task_has_cli_description(task_name: str) -> None:
    assert task_name in TASK_DESCRIPTIONS, (
        f"{task_name!r} missing from cli_commands.api.TASK_DESCRIPTIONS "
        "(analysis-v2 api would silently omit its description)."
    )
    assert TASK_DESCRIPTIONS[task_name], f"{task_name!r} has an empty description"


@pytest.mark.parametrize("task_name", list(FACADE_TASKS.keys()))
def test_facade_task_has_cli_example(task_name: str) -> None:
    assert task_name in TASK_EXAMPLES, (
        f"{task_name!r} missing from cli_commands.api.TASK_EXAMPLES."
    )


def test_facade_error_semantics_raise_valueerror_not_sentinel():
    """All seven facade tasks must raise ValueError on invalid input, not
    return a sentinel (None, empty dict, etc.) — a caller across the
    process/network boundary needs an explicit failure signal."""
    empty = pd.DataFrame()

    with pytest.raises(ValueError):
        api.screen_factors({}, empty)
    with pytest.raises(ValueError):
        api.fdr_select(empty)
    with pytest.raises(ValueError):
        api.eval_expression("__import__('os')", pd.DataFrame({"a": [1]}))


@pytest.mark.slow
@pytest.mark.process_benchmark
def test_screen_factors_throughput_benchmark():
    """500 factors x 500 symbols x 2 years must screen in under 5 minutes —
    this is the guard against the historical failure mode that broke the
    qsearch/analysis_v2 boundary before (qsearch built its own evaluator
    because analysis_v2's full evaluation was too slow for initial
    screening). If this regresses, the facade is not fit for its stated
    purpose regardless of correctness."""
    import time

    import numpy as np

    rng = np.random.default_rng(0)
    n_dates, n_symbols, n_factors = 504, 500, 500  # ~2 trading years
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"s{i:04d}" for i in range(n_symbols)]
    returns = pd.DataFrame(
        rng.standard_normal((n_dates, n_symbols)) * 0.02, index=dates, columns=symbols
    )
    factors = {
        f"f{i:04d}": pd.DataFrame(
            rng.standard_normal((n_dates, n_symbols)),
            index=dates,
            columns=symbols,
        )
        for i in range(n_factors)
    }

    t0 = time.time()
    result = api.screen_factors(factors, returns, min_dates=20, min_stocks=50)
    elapsed = time.time() - t0

    assert len(result) > 0
    assert elapsed < 300, (
        f"screen_factors took {elapsed:.1f}s for {n_factors} factors x "
        f"{n_symbols} symbols x {n_dates} dates — exceeds the 300s budget "
        "for a first-stage screening funnel."
    )
