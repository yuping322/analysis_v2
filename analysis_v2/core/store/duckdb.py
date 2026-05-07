"""DuckDB query engine for reading Parquet files."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .parquet import PartitionManager

logger = logging.getLogger(__name__)


def _NORMALIZE_DATE(d: str | None) -> str | None:
    """Convert YYYYMMDD or YYYY-MM-DD to YYYY-MM-DD for DuckDB compatibility."""
    if d is None:
        return d
    s = str(d)
    if re.match(r"^\d{8}$", s):
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s


class DuckDBEngine:
    def __init__(
        self,
        base_dir: str | Path,
        threads: int = 4,
        memory_limit: str = "4GB",
    ):
        self.base_dir = Path(base_dir)
        self.threads = threads
        self.memory_limit = memory_limit
        self._local = threading.local()
        self._partition = PartitionManager(self.base_dir)

    def query(
        self,
        table: str,
        storage_layer: str,
        partition_by: str | None = None,
        partition_value: str | None = None,
        where: dict[str, Any] | None = None,
        columns: list[str] | None = None,
        order_by: list[str] | None = None,
        limit: int | None = None,
        prefer_aggregated: bool = False,
    ) -> pd.DataFrame:
        if prefer_aggregated:
            agg_base = self.base_dir / "aggregated" / storage_layer / table
            if partition_by is not None and partition_value is not None:
                agg_dir = agg_base / f"{partition_by}={partition_value}"
                agg_paths = sorted(agg_dir.glob("*.parquet")) if agg_dir.exists() else []
            else:
                agg_paths = sorted(agg_base.rglob("*.parquet")) if agg_base.exists() else []
            agg_paths = [p for p in agg_paths if p.suffix == ".parquet"]
            if agg_paths:
                result = self.query_by_paths(agg_paths, where, columns, order_by, limit)
                if result is not None and len(result) > 0:
                    return result

        raw_base = self.base_dir / storage_layer / table
        if not raw_base.exists():
            # 向后兼容：检查 flat file 模式 storage_layer/table.parquet
            flat_file = self.base_dir / storage_layer / f"{table}.parquet"
            if flat_file.exists():
                raw_paths = [flat_file]
            else:
                return pd.DataFrame()
            raw_paths = [p for p in raw_paths if p.suffix == ".parquet" and not p.name.endswith(".tmp")]
            if raw_paths:
                return self.query_by_paths(raw_paths, where, columns, order_by, limit)
            return pd.DataFrame()
        if partition_by is not None and partition_value is not None:
            raw_dir = self._partition.raw_partition_path(table, storage_layer, partition_by, partition_value)
            raw_paths = sorted(raw_dir.glob("*.parquet")) if raw_dir.exists() else []
        elif partition_by is not None:
            raw_paths = sorted(raw_base.rglob("*.parquet"))
        else:
            raw_paths = sorted(raw_base.glob("*.parquet"))
        raw_paths = [p for p in raw_paths if p.suffix == ".parquet" and not p.name.endswith(".tmp")]
        if raw_paths:
            return self.query_by_paths(raw_paths, where, columns, order_by, limit)

        return pd.DataFrame()

    def query_simple(
        self,
        table: str,
        symbol: str | None = None,
        start: str | None = None,
        end: str | None = None,
        columns: list[str] | None = None,
        order_by: str | None = "date",
        limit: int | None = None,
    ) -> pd.DataFrame:
        base = self.base_dir / table
        if not base.exists():
            return pd.DataFrame()

        parquet_files = sorted(f for f in base.rglob("*.parquet") if not f.name.endswith(".tmp"))
        if not parquet_files:
            return pd.DataFrame()

        cols = ", ".join(columns) if columns else "*"
        files_str = ", ".join(f"'" + str(f).replace("'", "''") + "'" for f in parquet_files)
        sql = f"SELECT {cols} FROM read_parquet([{files_str}])"

        conditions = []
        if symbol:
            conditions.append(f"symbol = '" + str(symbol).replace("'", "''") + "'")
        if start:
            conditions.append(f"date >= '" + _NORMALIZE_DATE(start).replace("'", "''") + "'")
        if end:
            conditions.append(f"date <= '" + _NORMALIZE_DATE(end).replace("'", "''") + "'")
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        if order_by:
            sql += f" ORDER BY {order_by}"
        if limit:
            sql += f" LIMIT {limit}"
        return self._execute(sql)

    def query_by_paths(
        self,
        paths: list[Path],
        where: dict[str, Any] | None = None,
        columns: list[str] | None = None,
        order_by: list[str] | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        if not paths:
            return pd.DataFrame()

        where_clause = self._build_where_clause(where) if where else ""
        paths_str = ", ".join(f"'{p}'" for p in paths)

        sql = f"SELECT {', '.join(columns) if columns else '*'} FROM read_parquet([{paths_str}])"
        if where_clause:
            sql += f" WHERE {where_clause}"
        if order_by:
            sql += f" ORDER BY {', '.join(order_by)}"
        if limit is not None:
            sql += f" LIMIT {limit}"

        try:
            return self._execute(sql)
        except Exception as e:
            logger.warning("Query failed with strict schema, retrying with union_by_name: %s", e)
            sql_union = f"SELECT {', '.join(columns) if columns else '*'} FROM read_parquet([{paths_str}], union_by_name=true)"
            if where_clause:
                sql_union += f" WHERE {where_clause}"
            if order_by:
                sql_union += f" ORDER BY {', '.join(order_by)}"
            if limit is not None:
                sql_union += f" LIMIT {limit}"
            try:
                return self._execute(sql_union)
            except Exception as e2:
                logger.error("Query failed for paths: %s", e2)
                return pd.DataFrame()

    def exists(self, table: str, storage_layer: str, partition_by: str | None = None,
               where: dict[str, Any] | None = None) -> bool:
        result = self.query(table, storage_layer, partition_by=partition_by,
                           where=where, columns=["1"], limit=1)
        return result is not None and len(result) > 0

    def count(self, table: str, storage_layer: str, partition_by: str | None = None,
              where: dict[str, Any] | None = None) -> int:
        result = self.query(table, storage_layer, partition_by=partition_by,
                           where=where, columns=["COUNT(*) as cnt"])
        if result is not None and not result.empty:
            return int(result["cnt"].iloc[0])
        return 0

    def _execute(self, sql: str) -> pd.DataFrame:
        conn = self._get_connection()
        try:
            conn.execute(f"SET threads={self.threads}")
            conn.execute(f"SET memory_limit='{self.memory_limit}'")
            return conn.execute(sql).fetchdf()
        except Exception as e:
            msg = str(e)
            if "No files found that match the pattern" in msg:
                logger.debug("No parquet files for query (expected): %s", sql[:200])
            else:
                logger.error("Query failed: %s\nSQL: %s", e, sql[:300])
            return pd.DataFrame()

    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = duckdb.connect(database=":memory:")
            self._local.conn.execute(f"SET threads={self.threads}")
            self._local.conn.execute(f"SET memory_limit='{self.memory_limit}'")
        return self._local.conn

    def _glob_path(self, table: str, storage_layer: str, partition_by: str | None,
                   partition_value: str | None = None, layer: str = "raw") -> str:
        if layer == "raw":
            base = self.base_dir / storage_layer / table
        elif layer == "aggregated":
            base = self.base_dir / "aggregated" / storage_layer / table
        else:
            base = self.base_dir / storage_layer / table

        norm_value = self._partition._normalize_partition_value(partition_by, partition_value)
        if partition_by is not None and norm_value is not None:
            if layer == "raw":
                return str(base / f"{partition_by}={norm_value}" / "*.parquet")
            return str(base / f"{partition_by}={norm_value}.parquet")
        if partition_by is None:
            return str(base / "*.parquet")
        if layer == "raw":
            return str(base / "**/*.parquet")
        return str(base / "*.parquet")

    def _build_where_clause(self, where: dict[str, Any]) -> str:
        conditions = []
        for key, value in where.items():
            if isinstance(value, (list, tuple)) and len(value) == 2 and not isinstance(value, str):
                if value[0] is None and value[1] is not None:
                    conditions.append(f"{key} <= {self._fmt(value[1])}")
                elif value[1] is None and value[0] is not None:
                    conditions.append(f"{key} >= {self._fmt(value[0])}")
                elif all(isinstance(v, (int, float)) for v in value):
                    conditions.append(f"{key} >= {self._fmt(value[0])} AND {key} <= {self._fmt(value[1])}")
                elif all(hasattr(v, "strftime") for v in value):
                    conditions.append(f"{key} >= {self._fmt(value[0])} AND {key} <= {self._fmt(value[1])}")
                elif all(isinstance(v, str) and self._looks_like_date(v) for v in value):
                    conditions.append(f"{key} >= {self._fmt(value[0])} AND {key} <= {self._fmt(value[1])}")
                else:
                    formatted_values = ", ".join(self._fmt(v) for v in value)
                    conditions.append(f"{key} IN ({formatted_values})")
            elif isinstance(value, list):
                formatted_values = ", ".join(self._fmt(v) for v in value)
                conditions.append(f"{key} IN ({formatted_values})")
            else:
                conditions.append(f"{key} = {self._fmt(value)}")
        return " AND ".join(conditions)

    def _looks_like_date(self, value: str) -> bool:
        return bool(re.match(r"^(?:\d{4}-\d{2}-\d{2}|\d{8})(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$", value))

    def _fmt(self, value: Any) -> str:
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        if isinstance(value, str):
            if self._looks_like_date(value):
                value = _NORMALIZE_DATE(value)
            return f"'{value.replace(chr(39), chr(39)+chr(39))}'"
        if isinstance(value, (int, float)):
            return str(value)
        if hasattr(value, "strftime"):
            return f"'{value.strftime('%Y-%m-%d')}'"
        return str(value)

    def close(self):
        if hasattr(self._local, "conn") and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None


__all__ = ["DuckDBEngine"]
