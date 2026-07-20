"""Factor mining — genetic algorithms, champion registry, and ingestion pipeline."""

from __future__ import annotations

import importlib

# Lazy imports — most callers use registration-time imports anyway.
# This init ensures the mining directory is a recognized package
# and that the core registries/certificates are reachable.

__all__: list[str] = []


def _lazy(name: str):
    """Return a callable module that defers import until access."""
    def _loader():
        return importlib.import_module(f"analysis_v2.mining.{name}")
    return _loader
