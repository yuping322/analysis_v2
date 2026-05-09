"""Shared utilities for data adapters."""

from __future__ import annotations

import os
import threading
from collections.abc import Generator
from contextlib import contextmanager

_bypass_proxy_lock = threading.Lock()


@contextmanager
def bypass_proxy() -> Generator[None, None, None]:
    """Temporarily bypass system proxy settings (thread-safe)."""
    _vars = ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]
    saved = {}
    with _bypass_proxy_lock:
        for v in _vars:
            saved[v] = os.environ.pop(v, None)
        try:
            yield
        finally:
            for v, val in saved.items():
                if val is not None:
                    os.environ[v] = val
                else:
                    os.environ.pop(v, None)
