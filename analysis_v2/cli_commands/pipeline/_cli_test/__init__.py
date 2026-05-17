"""CLI self-test pipeline — runs preflight → parallel → dependents stages.

Uses the stage runner to exercise the entire CLI surface.
"""

from __future__ import annotations

from pathlib import Path

from ._builder import CliTestOptions, CliTestStageBuilder
from ._runner import OUT_JSON_DEFAULT, run_cli_test_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent

DEFAULT_WORKERS = 10
DEFAULT_TIMEOUT = 600

__all__ = [
    "DEFAULT_TIMEOUT",
    "DEFAULT_WORKERS",
    "OUT_JSON_DEFAULT",
    "REPO_ROOT",
    "CliTestOptions",
    "CliTestStageBuilder",
    "run_cli_test_pipeline",
]
