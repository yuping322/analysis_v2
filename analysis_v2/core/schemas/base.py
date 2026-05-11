from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CacheTable:
    name: str
    partition_by: str | None
    ttl_hours: int
    schema: dict[str, str]
    primary_key: list[str]
    aggregation_enabled: bool = True
    compaction_threshold: int = 20
    priority: str = "P0"
    storage_layer: str = "daily"
    frequency: str = "daily"
    provider_method: str | None = None
    concurrent_fetch: bool = False
    fetch_workers: int = 8
    fetch_batch_size: int = 500
    storage_entity_col: str | None = "symbol"
    custom_storage: bool = False
    session_cache_enabled: bool = False
    session_cache_extra_where: str = ""
    flatten_enabled: bool = False
    flatten_max_lag: int = 0
    flatten_fields: list | None = None
    session_cache_flat_file: bool = False
    # ---- field-level merge ----
    merge_enabled: bool = False
    """是否支持字段级合并（merge=\"field\"）。"""
    merge_strategy: str | None = None
    """合并策略：\"prefer_trust\" | \"cross_validate\"。"""
    merge_storage: bool = False
    """merge 结果是否持久化到 parquet（默认 False，不额外落盘）。"""


class TableRegistry:
    def __init__(self):
        self._tables: dict[str, CacheTable] = {}

    def register(self, table: CacheTable):
        self._tables[table.name] = table

    def get(self, name: str) -> CacheTable:
        return self._tables[name]

    def get_or_none(self, name: str) -> CacheTable | None:
        return self._tables.get(name)

    def list_all(self) -> dict[str, CacheTable]:
        return dict(self._tables)

    def has(self, name: str) -> bool:
        return name in self._tables


TABLES = TableRegistry()
