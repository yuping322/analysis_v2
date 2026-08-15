"""Champion factor registry and ingestion pipeline.

Consumes champion factors discovered by the separate qsearch project
(file-protocol boundary) and tracks their promotion lifecycle: raw →
certified (OOS/DSR/PBO/neutralized-IC evidence) → graduated (first-class
FactorBase subclass). See ``analysis_v2/factors/champions/graduation.py`` for the
graduation step and ``docs/adr/0006-api-facade-qsearch-boundary.md`` for
the qsearch consumption contract.
"""

from __future__ import annotations

__all__: list[str] = []
