from __future__ import annotations

from .base import CacheTable, TABLES

INDEX_COMPONENTS = CacheTable(
    name="index_components",
    partition_by="date",
    ttl_hours=720,
    schema={
        "index_code": "string",
        "date": "date",
        "symbol": "string",
    },
    primary_key=["index_code", "date", "symbol"],
    storage_layer="snapshot",
    frequency="none",
    provider_method="get_index_components",
)

TABLES.register(INDEX_COMPONENTS)
