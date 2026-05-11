"""Audit pipeline — formalizes phase0/preflight → parallel → phase2/dependents."""

from __future__ import annotations

from pathlib import Path

from ._builder import AuditOptions, AuditStageBuilder
from ._runner import OUT_JSON_DEFAULT, run_audit_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent

DEFAULT_WORKERS = 10
DEFAULT_TIMEOUT = 600

__all__ = [
    "DEFAULT_TIMEOUT",
    "DEFAULT_WORKERS",
    "OUT_JSON_DEFAULT",
    "REPO_ROOT",
    "AuditOptions",
    "AuditStageBuilder",
    "run_audit_pipeline",
]
