"""Deprecated location — canonical JQ strategy definitions live in
``analysis_v2.strategies.jq.original`` (ADR-0009 Phase 5, strategies is the
唯一家). This shim re-exports them for backward compatibility.
"""

from __future__ import annotations

from analysis_v2.strategies.jq.original import *  # noqa: F403
