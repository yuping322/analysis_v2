"""Conftest for edge case tests — mocks missing optional dependencies."""
from __future__ import annotations

import sys


class _FakeModule:
    """Lazy fake module for missing optional dependencies."""

    def __getattr__(self, name: str):
        if name == "njit":
            return lambda x=None: (lambda f: f if x is None else x)
        return _FakeModule()

    def __call__(self, *args, **kwargs):
        return _FakeModule()


# Suppress optional dependency import errors
# NOTE: Do NOT mock talib — let the ImportError happen naturally so
# talib_wrapper.py sets _TALIB_AVAILABLE = False correctly.
for _mod in [
    "akshare", "duckdb", "numba", "scipy", "sklearn",
    "tushare", "baostock",
]:
    if _mod not in sys.modules:
        sys.modules[_mod] = _FakeModule()
        sys.modules[f"{_mod}.stats"] = _FakeModule()
        sys.modules[f"{_mod}.linear_model"] = _FakeModule()
        sys.modules[f"{_mod}.ta"] = _FakeModule()
