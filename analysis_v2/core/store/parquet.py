"""Partition manager and atomic parquet writer."""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .validator import SchemaValidationError, SchemaValidator

logger = logging.getLogger(__name__)

_TYPE_MAP = {
    "string": str,
    "float64": "float64",
    "int64": "int64",
    "bool": "bool",
    "date": "datetime64[ns]",
    "timestamp": "datetime64[ns]",
}


class PartitionManager:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)

    @staticmethod
    def _normalize_partition_value(
        partition_by: str | None, value: str | None
    ) -> str | None:
        if value is None or partition_by is None:
            return value
        if partition_by in (
            "date",
            "report_date",
            "announce_date",
            "release_date",
            "survey_date",
            "fetch_date",
            "effective_date",
            "ex_date",
            "include_date",
        ):
            value = value.split(" ")[0]
            if len(value) == 8 and value.isdigit():
                value = f"{value[:4]}-{value[4:6]}-{value[6:8]}"
        return value

    def raw_partition_path(
        self,
        table: str,
        storage_layer: str,
        partition_by: str | None,
        partition_value: str | None = None,
    ) -> Path:
        norm_value = self._normalize_partition_value(partition_by, partition_value)
        if partition_by and norm_value:
            return (
                self.base_dir / storage_layer / table / f"{partition_by}={norm_value}"
            )
        return self.base_dir / storage_layer / table

    def aggregated_path(
        self,
        table: str,
        storage_layer: str,
        partition_by: str | None,
        partition_value: str | None = None,
    ) -> Path:
        if partition_by and partition_value:
            return (
                self.base_dir
                / "aggregated"
                / storage_layer
                / table
                / f"{partition_by}={partition_value}.parquet"
            )
        return self.base_dir / "aggregated" / "meta" / f"{table}.parquet"

    def generate_filename(self, partition_value: str | None = None) -> str:
        return "data.parquet"

    def list_partition_files(
        self,
        table: str,
        storage_layer: str,
        partition_by: str | None,
        partition_value: str | None = None,
    ) -> list[Path]:
        path = self.raw_partition_path(
            table, storage_layer, partition_by, partition_value
        )
        if not path.exists():
            return []
        return [f for f in path.glob("*.parquet") if not f.name.endswith(".tmp")]

    def list_all_partitions(
        self, table: str, storage_layer: str, partition_by: str | None
    ) -> list[str]:
        if partition_by is None:
            return [""]
        path = self.base_dir / storage_layer / table
        if not path.exists():
            return []
        partitions = []
        for d in path.iterdir():
            if d.is_dir() and d.name.startswith(f"{partition_by}="):
                partitions.append(d.name.split("=", 1)[1])
        return sorted(partitions)

    def list_all_glob_paths(
        self,
        table: str,
        storage_layer: str,
        partition_by: str | None,
        layer: str = "raw",
    ) -> str:
        if layer == "raw":
            base = self.base_dir / storage_layer / table
        else:
            base = self.base_dir / "aggregated" / storage_layer / table

        if partition_by is None:
            return str(base / "*.parquet")
        if layer == "raw":
            return str(base / "**/*.parquet")
        return str(base / "*.parquet")

    def ensure_dir(self, path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        return path

    def file_count(
        self,
        table: str,
        storage_layer: str,
        partition_by: str | None,
        partition_value: str | None = None,
    ) -> int:
        return len(
            self.list_partition_files(
                table, storage_layer, partition_by, partition_value
            )
        )

    def total_size_bytes(
        self,
        table: str,
        storage_layer: str,
        partition_by: str | None,
        partition_value: str | None = None,
    ) -> int:
        files = self.list_partition_files(
            table, storage_layer, partition_by, partition_value
        )
        return sum(f.stat().st_size for f in files)

    def lock_path(self, name: str) -> Path:
        return self.base_dir / "_locks" / f"{name}.lock"

    def partition_modified_time(
        self,
        table: str,
        storage_layer: str,
        partition_by: str | None,
        partition_value: str | None = None,
    ) -> float | None:
        files = self.list_partition_files(
            table, storage_layer, partition_by, partition_value
        )
        if not files:
            return None
        return max(f.stat().st_mtime for f in files)

    def remove_file(self, path: Path) -> bool:
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False

    def remove_dir(self, path: Path) -> bool:
        try:
            import shutil

            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return False

    def write_partition_parquet(
        self,
        table: str,
        storage_layer: str,
        partition_by: str | None,
        partition_value: str | None,
        df: pd.DataFrame,
    ) -> Path:
        partition_path = self.raw_partition_path(
            table, storage_layer, partition_by, partition_value
        )
        self.ensure_dir(partition_path)
        filename = f"part_{partition_value}.parquet"
        target = partition_path / filename
        tmp = target.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, target)
        return target


class AtomicWriter:
    def __init__(
        self,
        base_dir: str | Path,
        compression: str = "snappy",
        row_group_size: int = 100_000,
        strict_level: Literal["none", "warn", "error"] = "error",
        **kwargs,
    ):
        if "strict_schema" in kwargs:
            _legacy = kwargs.pop("strict_schema")
            if isinstance(_legacy, bool):
                warnings.warn(
                    "strict_schema bool is deprecated, use strict_level='error'/'warn'/'none'",
                    DeprecationWarning,
                    stacklevel=2,
                )
                strict_level = "error" if _legacy else "warn"
        self.base_dir = Path(base_dir)
        self.compression = compression
        self.row_group_size = row_group_size
        self.strict_level = strict_level
        self.partition_manager = PartitionManager(self.base_dir)

    def write(
        self,
        table: str,
        storage_layer: str,
        data: pd.DataFrame,
        partition_by: str | None = None,
        partition_value: str | None = None,
        schema: dict[str, str] | None = None,
        primary_key: list[str] | None = None,
        skip_validation: bool = False,
        strict_level: Literal["none", "warn", "error"] | None = None,
    ) -> Path:
        partition_path = self.partition_manager.raw_partition_path(
            table, storage_layer, partition_by, partition_value
        )
        self.partition_manager.ensure_dir(partition_path)

        effective_strict = (
            strict_level if strict_level is not None else self.strict_level
        )
        prepared_data = self._validate_and_prepare(
            table,
            data,
            schema,
            primary_key,
            storage_layer=storage_layer,
            skip_validation=skip_validation,
            strict_level=effective_strict,
        )

        filename = self.partition_manager.generate_filename(partition_value)
        target_path = partition_path / filename
        return self._write_atomic(prepared_data, target_path)

    def write_meta(
        self,
        table: str,
        data: pd.DataFrame,
        schema: dict[str, str] | None = None,
        primary_key: list[str] | None = None,
        storage_layer: str = "meta",
    ) -> Path:
        out_dir = self.base_dir / storage_layer / table
        self.partition_manager.ensure_dir(out_dir)
        prepared_data = self._validate_and_prepare(
            table,
            data,
            schema,
            primary_key,
            storage_layer=storage_layer,
            skip_validation=True,
            strict_level=self.strict_level,
        )
        target_path = out_dir / "data.parquet"
        return self._write_atomic(prepared_data, target_path)

    def _validate_and_prepare(
        self,
        table: str,
        data: pd.DataFrame,
        schema: dict[str, str] | None,
        primary_key: list[str] | None,
        storage_layer: str = "raw",
        skip_validation: bool = False,
        strict_level: str = "error",
    ) -> pd.DataFrame:
        if skip_validation:
            return data

        effective_schema = schema

        # Drop lingering pandas index columns from corrupted data
        cols_to_drop = [c for c in data.columns if c.startswith("__index_level_0")]
        if cols_to_drop:
            data = data.drop(columns=cols_to_drop)

        # Reset index to prevent __index_level_0__ from being serialized as a column
        data = data.reset_index(drop=True)

        effective_pk = primary_key

        if effective_schema is not None:
            validator = SchemaValidator(table, effective_schema)
            try:
                result = validator.validate_and_cast(data, primary_key=effective_pk)
            except SchemaValidationError as e:
                if strict_level == "none":
                    result = data
                elif strict_level == "warn":
                    logger.warning(
                        "Schema validation failed for table=%s: %s. Coercing columns.",
                        table,
                        e,
                    )
                    result = self._coerce_columns(data, effective_schema)
                else:
                    raise
        else:
            result = data

        if effective_pk is not None:
            pk_cols = [c for c in effective_pk if c in result.columns]
            if pk_cols:
                result = result.drop_duplicates(subset=pk_cols, keep="last")

        return result

    def _coerce_columns(self, df: pd.DataFrame, schema: dict[str, str]) -> pd.DataFrame:
        result = df.copy()
        for col, dtype_str in schema.items():
            if col not in result.columns:
                target_type = _TYPE_MAP.get(dtype_str)
                if target_type is None:
                    continue
                if dtype_str in ("date", "timestamp"):
                    result[col] = pd.NaT
                else:
                    result[col] = None
                continue
            target_type = _TYPE_MAP.get(dtype_str)
            if target_type is None:
                continue
            try:
                if dtype_str in ("date", "timestamp"):
                    result[col] = pd.to_datetime(result[col], errors="coerce")
                else:
                    result[col] = result[col].astype(target_type)
            except (ValueError, TypeError):
                pass
        return result

    def _write_atomic(self, data: pd.DataFrame, target_path: Path) -> Path:
        tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
        try:
            table = pa.Table.from_pandas(data, preserve_index=False)
            pq.write_table(
                table,
                str(tmp_path),
                compression=self.compression,
                row_group_size=self.row_group_size,
            )
            os.replace(str(tmp_path), str(target_path))
        except OSError as e:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise OSError(f"Failed to write parquet file '{target_path}': {e}") from e
        return target_path


__all__ = ["AtomicWriter", "PartitionManager"]
