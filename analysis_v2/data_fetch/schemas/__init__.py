"""Backward-compatible re-export from core.schemas."""

from __future__ import annotations

from ...core.schemas import (
    TABLES,
    CacheTable,
    TableRegistry,
    build_flatten_config,
    build_method_table_map,
    get_provider_method,
    get_table_schema,
    list_session_cache_tables,
    list_tables,
    list_tables_by_frequency,
    list_tables_by_ttl,
)
