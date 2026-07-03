"""StoreManager - simplified orchestration layer for Parquet storage."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ..cache.memory import DataCache
from ..config import FILE_LOCK_TIMEOUT
from ..lock import FileLock
from .duckdb import DuckDBEngine
from .parquet import AtomicWriter, PartitionManager

logger = logging.getLogger(__name__)

CACHE_KEY_VERSION = "sv2"


class StoreManager:
    def __init__(self, base_dir: str | Path, table_registry=None):
        self.base_dir = Path(base_dir)
        self._table_registry = table_registry
        self._partition = PartitionManager(self.base_dir)
        self._writer = AtomicWriter(self.base_dir, strict_level="warn")
        self._engine = DuckDBEngine(self.base_dir)
        self._cache = DataCache(max_items=200, ttl_seconds=300)

    # ====== Write ======

    def write(
        self, table: str, data: pd.DataFrame, partition_value: str | None = None
    ) -> Path | None:
        if data.empty:
            logger.debug("Empty DataFrame for table=%s, skipping write", table)
            return None

        schema_def = self._get_table_meta(table)
        if schema_def is None:
            raise ValueError(f"Unknown table: {table}")

        lock_key = f"{table}_{partition_value or 'all'}"
        lock_path = self._partition.lock_path(lock_key)
        with FileLock(lock_path, timeout=FILE_LOCK_TIMEOUT, allowed_base=self.base_dir):
            file_path = self._writer.write(
                table=table,
                storage_layer=schema_def.storage_layer,
                data=data,
                partition_by=schema_def.partition_by,
                partition_value=partition_value,
                schema=schema_def.schema,
                primary_key=schema_def.primary_key,
            )

            if schema_def.partition_by and partition_value:
                partition_path = self._partition.raw_partition_path(
                    table,
                    schema_def.storage_layer,
                    schema_def.partition_by,
                    partition_value,
                )
                if partition_path.exists():
                    target_name = self._partition.generate_filename(partition_value)
                    for old_file in partition_path.glob("part_*.parquet"):
                        if old_file.name == target_name:
                            continue
                        try:
                            old_file.unlink()
                        except OSError:
                            logger.warning("清理旧文件失败: %s", old_file)
                self._partition.write_partition_parquet(
                    table,
                    schema_def.storage_layer,
                    schema_def.partition_by,
                    partition_value,
                    df=data,
                    schema=schema_def.schema,
                )

        self._invalidate_cache(table)
        logger.info(
            "Wrote %d rows to table=%s partition=%s", len(data), table, partition_value
        )
        return file_path

    def write_meta(self, table: str, data: pd.DataFrame) -> Path:
        schema_def = self._get_table_meta(table)
        lock_key = f"{table}_meta"
        lock_path = self._partition.lock_path(lock_key)
        with FileLock(lock_path, timeout=FILE_LOCK_TIMEOUT, allowed_base=self.base_dir):
            file_path = self._writer.write_meta(
                table=table,
                data=data,
                schema=schema_def.schema if schema_def else None,
                primary_key=schema_def.primary_key if schema_def else None,
                storage_layer=schema_def.storage_layer if schema_def else "meta",
            )
        self._invalidate_cache(table)
        return file_path

    def upsert_write(self, table: str, data: pd.DataFrame, partition_value: str) -> int:
        """原子 upsert：读已有分区 → 拼新数据 → 去重 → 写回。全流程在锁内。

        Returns:
            写入的行数
        """
        if data is None or data.empty:
            return 0
        schema_def = self._get_table_meta(table)
        partition_col = schema_def.partition_by
        if partition_col is None:
            return self._upsert_write_meta(table, data)

        for col in schema_def.schema:
            if col not in data.columns:
                data[col] = None

        lock_key = f"{table}_{partition_value}"
        lock_path = self._partition.lock_path(lock_key)
        total = 0
        with FileLock(lock_path, timeout=FILE_LOCK_TIMEOUT, allowed_base=self.base_dir):
            existing = self.read(table, where={partition_col: partition_value})
            for col in schema_def.schema:
                if col not in existing.columns:
                    existing[col] = None

            # 丢弃新数据中 PK 列为空的行（无效数据）
            pk = schema_def.primary_key
            if pk is not None:
                pk_cols = [pk] if isinstance(pk, str) else list(pk)
                data_pk_cols = [c for c in pk_cols if c in data.columns]
                if data_pk_cols:
                    before = len(data)
                    data = data.dropna(subset=data_pk_cols)
                    if len(data) < before:
                        logger.warning(
                            "Dropped %d rows with null PK in table=%s partition=%s",
                            before - len(data),
                            table,
                            partition_value,
                        )

            # 裁剪到 schema 列（与 _upsert_write_meta 对齐）
            keep_cols = list(schema_def.schema.keys())
            existing = existing[[c for c in keep_cols if c in existing.columns]]
            data = data[[c for c in keep_cols if c in data.columns]]

            merged = pd.concat([existing, data], ignore_index=True)

            # 去重前：兼容旧的 __NULL__ 哨兵并清理 NaN PK
            if pk is not None:
                pk_cols = [pk] if isinstance(pk, str) else list(pk)
                pk_cols_present = [c for c in pk_cols if c in merged.columns]
                if pk_cols_present:
                    for col in pk_cols_present:
                        merged[col] = merged[col].replace("__NULL__", pd.NA)
                    merged = merged.dropna(subset=pk_cols_present)
                merged = merged.drop_duplicates(subset=pk_cols_present, keep="last")

            self._writer.write(
                table=table,
                storage_layer=schema_def.storage_layer,
                data=merged,
                partition_by=schema_def.partition_by,
                partition_value=partition_value,
                schema=schema_def.schema,
                primary_key=schema_def.primary_key,
            )
            total = len(merged)

            partition_path = self._partition.raw_partition_path(
                table,
                schema_def.storage_layer,
                schema_def.partition_by,
                partition_value,
            )
            if partition_path.exists():
                target_name = self._partition.generate_filename(partition_value)
                for old_file in partition_path.glob("part_*.parquet"):
                    if old_file.name == target_name:
                        continue
                    try:
                        old_file.unlink()
                    except OSError:
                        logger.debug("Failed to clean old part file: %s", old_file)

        self._invalidate_cache(table)
        logger.info(
            "Upsert %d rows to table=%s partition=%s", total, table, partition_value
        )
        return total

    def upsert_write_meta(self, table: str, data: pd.DataFrame) -> int:
        """原子 upsert 非分区表：读全表 → 拼新数据 → 去重 → 写回。全流程在锁内。

        Returns:
            写入的行数
        """
        return self._upsert_write_meta(table, data)

    def _upsert_write_meta(self, table: str, data: pd.DataFrame) -> int:
        if data is None or data.empty:
            return 0
        schema_def = self._get_table_meta(table)

        lock_key = f"{table}_meta"
        lock_path = self._partition.lock_path(lock_key)
        with FileLock(lock_path, timeout=FILE_LOCK_TIMEOUT, allowed_base=self.base_dir):
            existing = self.read(table)
            for col in schema_def.schema:
                if col not in data.columns:
                    data[col] = None
                if col not in existing.columns:
                    existing[col] = None

            keep_cols = list(schema_def.schema.keys())
            existing = existing[[c for c in keep_cols if c in existing.columns]]
            data = data[[c for c in keep_cols if c in data.columns]]

            # 丢弃新数据中 PK 列为空的行（无效数据）
            pk = schema_def.primary_key
            if pk is not None:
                pk_cols = [pk] if isinstance(pk, str) else list(pk)
                data_pk_cols = [c for c in pk_cols if c in data.columns]
                if data_pk_cols:
                    before = len(data)
                    data = data.dropna(subset=data_pk_cols)
                    if len(data) < before:
                        logger.warning(
                            "Dropped %d rows with null PK in table=%s",
                            before - len(data),
                            table,
                        )

            merged = pd.concat([existing, data], ignore_index=True)

            # 去重前：兼容旧的 __NULL__ 哨兵并清理 NaN PK
            if pk is not None:
                pk_cols = [pk] if isinstance(pk, str) else list(pk)
                pk_cols_present = [c for c in pk_cols if c in merged.columns]
                if pk_cols_present:
                    for col in pk_cols_present:
                        merged[col] = merged[col].replace("__NULL__", pd.NA)
                    merged = merged.dropna(subset=pk_cols_present)
                merged = merged.drop_duplicates(subset=pk_cols_present, keep="last")

            self._writer.write_meta(
                table=table,
                data=merged,
                schema=schema_def.schema,
                primary_key=schema_def.primary_key,
                storage_layer=schema_def.storage_layer,
            )
            total = len(merged)

        self._invalidate_cache(table)
        logger.info("Upsert meta %d rows to table=%s", total, table)
        return total

    # ====== Read ======

    def read(
        self,
        table: str,
        where: dict[str, Any] | None = None,
        columns: list[str] | None = None,
        order_by: list[str] | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        schema_def = self._get_table_meta(table)
        if schema_def is None:
            raise ValueError(f"Unknown table: {table}")

        cache_key = self._make_cache_key(table, where, columns, order_by, limit)
        cached = self._cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache hit for table=%s", table)
            return (
                cached.copy()
                if isinstance(cached, pd.DataFrame)
                else pd.DataFrame(cached)
            )

        df = self._engine.query(
            table=table,
            storage_layer=schema_def.storage_layer,
            partition_by=schema_def.partition_by,
            where=where,
            columns=columns,
            order_by=order_by,
            limit=limit,
        )

        if df is not None and not df.empty:
            self._cache.put(cache_key, df.copy())
        return df if df is not None else pd.DataFrame()

    def query(
        self,
        table: str,
        where: dict[str, Any] | None = None,
        columns: list[str] | None = None,
        order_by: list[str] | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        return self.read(
            table, where=where, columns=columns, order_by=order_by, limit=limit
        )

    def distinct(
        self, table: str, column: str, partition_value: str | None = None
    ) -> list[str]:
        """获取表中某列的去重值列表（用于校验 symbol 完整性）。"""
        schema_def = self._get_table_meta(table)
        if schema_def is None:
            raise ValueError(f"Unknown table: {table}")
        return self._engine.distinct(
            table=table,
            storage_layer=schema_def.storage_layer,
            column=column,
            partition_by=schema_def.partition_by,
            partition_value=partition_value,
        )

    # ====== Existence ======

    def has_partition(self, table: str, partition_value: str) -> bool:
        schema_def = self._get_table_meta(table)
        if schema_def is None:
            return False
        files = self._partition.list_partition_files(
            table, schema_def.storage_layer, schema_def.partition_by, partition_value
        )
        return len(files) > 0

    def exists(self, table: str, where: dict[str, Any] | None = None) -> bool:
        schema_def = self._get_table_meta(table)
        if schema_def is None:
            return False
        return self._engine.exists(
            table,
            schema_def.storage_layer,
            partition_by=schema_def.partition_by,
            where=where,
        )

    # ====== Metadata & TTL ======

    def latest_partition_value(self, table: str) -> str | None:
        schema_def = self._get_table_meta(table)
        values = self._partition.list_all_partitions(
            table, schema_def.storage_layer, schema_def.partition_by
        )
        return values[-1] if values else None

    def last_modified(self, table: str) -> float | None:
        schema_def = self._get_table_meta(table)
        files = self._partition.list_partition_files(
            table, schema_def.storage_layer, None
        )
        if not files:
            return None
        return max(f.stat().st_mtime for f in files)

    def partition_modified_time(self, table: str, partition_value: str) -> float | None:
        schema_def = self._get_table_meta(table)
        return self._partition.partition_modified_time(
            table,
            schema_def.storage_layer,
            schema_def.partition_by,
            partition_value,
        )

    # ====== Stats ======

    def table_info(self, table: str) -> dict:
        schema_def = self._get_table_meta(table)
        if schema_def is None:
            return {"name": table, "error": "unknown_table"}
        partitions = self._partition.list_all_partitions(
            table, schema_def.storage_layer, schema_def.partition_by
        )
        total_files = 0
        total_size = 0
        for pv in partitions:
            files = self._partition.list_partition_files(
                table, schema_def.storage_layer, schema_def.partition_by, pv
            )
            total_files += len(files)
            total_size += sum(f.stat().st_size for f in files)
        return {
            "name": table,
            "partitions": len(partitions),
            "files": total_files,
            "size_bytes": total_size,
            "size_mb": round(total_size / (1024 * 1024), 2),
        }

    def list_partitions(self, table: str) -> list[str]:
        """Return all partition values for a partitioned table."""
        schema_def = self._get_table_meta(table)
        if schema_def is None or schema_def.partition_by is None:
            return []
        return self._partition.list_all_partitions(
            table, schema_def.storage_layer, schema_def.partition_by
        )

    def list_tables(self) -> list[str]:
        if self._table_registry:
            return sorted(self._table_registry.list_all().keys())
        return []

    # ====== Cache ======

    def _make_cache_key(
        self,
        table: str,
        where: dict | None,
        columns: list[str] | None,
        order_by: list[str] | None,
        limit: int | None,
    ) -> str:
        raw = json.dumps(
            {
                "table": table,
                "where": where,
                "columns": columns,
                "order_by": order_by,
                "limit": limit,
            },
            sort_keys=True,
            default=str,
        )
        h = hashlib.md5(raw.encode()).hexdigest()[:16]
        return f"{CACHE_KEY_VERSION}:{table}:{h}"

    def _invalidate_cache(self, table: str):
        prefix = f"{CACHE_KEY_VERSION}:{table}:"
        count = self._cache.invalidate_prefix(prefix)
        logger.debug("Invalidated %d memory cache entries for table=%s", count, table)

    def clear_cache(self):
        self._cache.invalidate()
        logger.info("Cleared all memory cache")

    def _get_table_meta(self, table):
        if self._table_registry:
            meta = self._table_registry.get_or_none(table)
            if meta:
                return meta
        raise ValueError(
            f"Unknown table: {table}. Provide table_registry to StoreManager."
        )


__all__ = ["StoreManager"]
