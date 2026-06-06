"""Compatibility shim — console helpers moved to core/console.py (L0)."""

from analysis_v2.core.console import (
    console,
    err,
    err_console,
    error,
    info,
    out,
)

__all__ = ["console", "err", "err_console", "error", "info", "out"]
