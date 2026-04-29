"""
DuckDB-based lake storage implementation.

Features:
- SQL query optimization for time ranges and entity_id queries
- Index optimization and performance monitoring
- Lightweight local development environment
"""

import time
import logging
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd
import duckdb

from .storage_base import BaseLakeStorage, IngestionResult, QueryResult

logger = logging.getLogger(__name__)


class DuckDBLakeStorage(BaseLakeStorage):
    """
    DuckDB-based lake storage with SQL query optimization.

    Uses DuckDB for both storage and querying, providing:
    - Fast analytical queries with SQL
    - Automatic indexing for common query patterns
    - Memory-efficient processing
    - ACID transactions
    """

    def __init__(
        self,
        base_path: Union[str, Path],
        duckdb_threads: int = 4,
        duckdb_memory: str = "4GB",
        enable_compression: bool = True,
        **kwargs
    ):
        super().__init__(base_path, **kwargs)

        self.duckdb_threads = duckdb_threads
        self.duckdb_memory = duckdb_memory
        self.enable_compression = enable_compression

        # Database file
        self.db_path = self.base_path / "lake.duckdb"

        # Schema registry
        self.schemas_path = self.base_path / "schemas"
        self.schemas_path.mkdir(exist_ok=True)

        # Initialize database
        self._init_database()

    def _init_database(self):
        """Initialize DuckDB database with optimizations"""
        with self._get_connection() as conn:
            # Set performance parameters
            conn.execute(f"SET threads={self.duckdb_threads}")
            conn.execute(f"SET memory_limit='{self.duckdb_memory}'")

            # Enable extensions
            conn.execute("INSTALL parquet")
            conn.execute("LOAD parquet")

            if self.enable_compression:
                conn.execute("INSTALL httpfs")
                conn.execute("LOAD httpfs")

    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        """Get a DuckDB connection with proper configuration"""
        conn = duckdb.connect(str(self.db_path))
        conn.execute(f"SET threads={self.duckdb_threads}")
        conn.execute(f"SET memory_limit='{self.duckdb_memory}'")
        return conn

    def ingest_data(
        self,
        data: pd.DataFrame,
        source: str,
        partition_keys: Optional[List[str]] = None,
        **kwargs
    ) -> IngestionResult:
        """
        Ingest data using DuckDB's efficient bulk insert capabilities.
        """
        errors = []
        warnings = []
        files_written = []

        try:
            # Ensure required columns
            data = self._prepare_data_for_ingestion(data, source)

            table_name = self._get_table_name(source)

            with self._get_connection() as conn:
                # Create table if not exists
                self._create_table_if_not_exists(conn, table_name, data)

                # Insert data
                records_before = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]

                # Use DuckDB's efficient insert
                conn.register("temp_df", data)
                conn.execute(f"INSERT INTO {table_name} SELECT * FROM temp_df")

                records_after = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
                records_ingested = records_after - records_before

                # Create indexes for common query patterns
                self._create_indexes(conn, table_name)

                # Update schema registry
                self._update_schema_registry(source, data)

            files_written = [str(self.db_path)]  # DuckDB file

            logger.info(f"Successfully ingested {records_ingested} records into {source}")

            return IngestionResult(
                success=True,
                records_ingested=records_ingested,
                files_written=files_written,
                errors=errors,
                warnings=warnings
            )

        except Exception as e:
            error_msg = f"Ingestion failed for {source}: {str(e)}"
            logger.error(error_msg)
            return IngestionResult(
                success=False,
                records_ingested=0,
                files_written=[],
                errors=[error_msg],
                warnings=warnings
            )

    def _prepare_data_for_ingestion(self, data: pd.DataFrame, source: str) -> pd.DataFrame:
        """Prepare data for ingestion with required metadata"""
        df = data.copy()

        # Add ingestion metadata
        if "ingested_at" not in df.columns:
            df["ingested_at"] = pd.Timestamp.now(tz='UTC')

        # Ensure source column
        if "source" not in df.columns:
            df["source"] = source

        # Ensure timestamp columns are proper
        timestamp_cols = ["event_time", "as_of", "received_at", "ingested_at"]
        for col in timestamp_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True)

        return df

    def _get_table_name(self, source: str) -> str:
        """Get sanitized table name"""
        return source.replace("-", "_").replace(".", "_").lower()

    def _create_table_if_not_exists(self, conn: duckdb.DuckDBPyConnection, table_name: str, data: pd.DataFrame):
        """Create table with proper schema inference"""
        if conn.execute(f"SELECT COUNT(*) FROM information_schema.tables WHERE table_name = '{table_name}'").fetchone()[0] > 0:
            return  # Table already exists

        # Infer schema from data
        schema_sql = self._infer_schema_sql(data)

        create_sql = f"""
        CREATE TABLE {table_name} (
            {schema_sql}
        )
        """

        conn.execute(create_sql)

    def _infer_schema_sql(self, data: pd.DataFrame) -> str:
        """Infer DuckDB schema from pandas DataFrame"""
        schema_parts = []

        for col, dtype in data.dtypes.items():
            duckdb_type = self._pandas_to_duckdb_type(dtype, col, data)
            schema_parts.append(f"{col} {duckdb_type}")

        return ",\n".join(schema_parts)

    def _pandas_to_duckdb_type(self, dtype, col_name: str, data: pd.DataFrame) -> str:
        """Convert pandas dtype to DuckDB type"""
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return "TIMESTAMP WITH TIME ZONE"
        elif pd.api.types.is_integer_dtype(dtype):
            return "BIGINT"
        elif pd.api.types.is_float_dtype(dtype):
            return "DOUBLE"
        elif pd.api.types.is_bool_dtype(dtype):
            return "BOOLEAN"
        elif pd.api.types.is_string_dtype(dtype):
            # Check if it looks like JSON
            sample = data[col_name].dropna().head(5)
            if any(isinstance(x, str) and (x.startswith('{') or x.startswith('[')) for x in sample):
                return "VARCHAR"  # Store JSON as string, can be parsed later
            return "VARCHAR"
        else:
            return "VARCHAR"

    def _create_indexes(self, conn: duckdb.DuckDBPyConnection, table_name: str):
        """Create indexes for common query patterns"""
        indexes = [
            f"CREATE INDEX IF NOT EXISTS idx_{table_name}_time ON {table_name}(event_time)",
            f"CREATE INDEX IF NOT EXISTS idx_{table_name}_entity ON {table_name}(entity_id)" if "entity_id" in self._get_columns(conn, table_name) else None,
            f"CREATE INDEX IF NOT EXISTS idx_{table_name}_symbol ON {table_name}(symbol)" if "symbol" in self._get_columns(conn, table_name) else None,
            f"CREATE INDEX IF NOT EXISTS idx_{table_name}_source_time ON {table_name}(source, event_time)",
        ]

        for index_sql in indexes:
            if index_sql:
                try:
                    conn.execute(index_sql)
                except Exception as e:
                    logger.warning(f"Failed to create index: {e}")

    def _get_columns(self, conn: duckdb.DuckDBPyConnection, table_name: str) -> List[str]:
        """Get column names for a table"""
        result = conn.execute(f"DESCRIBE {table_name}")
        return [row[0] for row in result.fetchall()]

    def _update_schema_registry(self, source: str, data: pd.DataFrame):
        """Update schema registry with current schema"""
        schema_file = self.schemas_path / f"{source}.json"

        schema_info = {
            "source": source,
            "columns": {col: str(dtype) for col, dtype in data.dtypes.items()},
            "last_updated": pd.Timestamp.now(tz='UTC').isoformat(),
            "row_count": len(data)
        }

        import json
        with open(schema_file, 'w') as f:
            json.dump(schema_info, f, indent=2)

    def query_data(
        self,
        source: str,
        filters: Optional[Dict[str, Any]] = None,
        columns: Optional[List[str]] = None,
        time_range: Optional[tuple[date, date]] = None,
        **kwargs
    ) -> QueryResult:
        """
        Query data using optimized SQL queries.
        """
        start_time = time.time()

        try:
            table_name = self._get_table_name(source)

            with self._get_connection() as conn:
                # Build query
                select_cols = "*" if not columns else ", ".join(columns)

                where_clauses = [f"source = '{source}'"]

                # Time range filter
                if time_range:
                    start_date, end_date = time_range
                    where_clauses.append(f"event_time >= '{start_date}' AND event_time <= '{end_date}'")

                # Additional filters
                if filters:
                    for key, value in filters.items():
                        if isinstance(value, list):
                            values_str = ", ".join(f"'{v}'" for v in value)
                            where_clauses.append(f"{key} IN ({values_str})")
                        elif isinstance(value, str):
                            where_clauses.append(f"{key} = '{value}'")
                        else:
                            where_clauses.append(f"{key} = {value}")

                where_sql = " AND ".join(where_clauses)

                query = f"SELECT {select_cols} FROM {table_name} WHERE {where_sql}"

                # Execute query
                result_df = conn.execute(query).fetchdf()

                execution_time = time.time() - start_time

                return QueryResult(
                    data=result_df,
                    execution_time=execution_time,
                    records_returned=len(result_df)
                )

        except Exception as e:
            logger.error(f"Query failed for {source}: {e}")
            execution_time = time.time() - start_time
            return QueryResult(
                data=pd.DataFrame(),
                execution_time=execution_time,
                records_returned=0
            )

    def get_schema(self, source: str) -> Dict[str, Any]:
        """Get schema information"""
        schema_file = self.schemas_path / f"{source}.json"

        if schema_file.exists():
            import json
            with open(schema_file) as f:
                return json.load(f)

        # Fallback: get from database
        table_name = self._get_table_name(source)
        with self._get_connection() as conn:
            try:
                result = conn.execute(f"DESCRIBE {table_name}")
                columns = {row[0]: row[1] for row in result.fetchall()}
                return {
                    "source": source,
                    "columns": columns,
                    "last_updated": None,
                    "row_count": None
                }
            except Exception:
                return {"source": source, "columns": {}, "error": "Schema not found"}

    def optimize_storage(self, source: Optional[str] = None) -> Dict[str, Any]:
        """Optimize storage - ANALYZE and VACUUM"""
        results = {}

        with self._get_connection() as conn:
            if source:
                table_name = self._get_table_name(source)
                try:
                    conn.execute(f"ANALYZE {table_name}")
                    results[source] = {"status": "optimized", "table": table_name}
                except Exception as e:
                    results[source] = {"status": "error", "error": str(e)}
            else:
                # Optimize all tables
                tables_result = conn.execute("SHOW TABLES")
                tables = [row[0] for row in tables_result.fetchall()]

                for table in tables:
                    try:
                        conn.execute(f"ANALYZE {table}")
                        results[table] = {"status": "optimized"}
                    except Exception as e:
                        results[table] = {"status": "error", "error": str(e)}

        return results

    def get_storage_stats(self, source: Optional[str] = None) -> Dict[str, Any]:
        """Get storage statistics"""
        stats = {
            "backend": "duckdb",
            "database_size_mb": self.db_path.stat().st_size / (1024 * 1024) if self.db_path.exists() else 0,
            "tables": {}
        }

        with self._get_connection() as conn:
            if source:
                table_name = self._get_table_name(source)
                try:
                    count_result = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
                    stats["tables"][source] = {"row_count": count_result[0]}
                except Exception as e:
                    stats["tables"][source] = {"error": str(e)}
            else:
                tables_result = conn.execute("SHOW TABLES")
                tables = [row[0] for row in tables_result.fetchall()]

                for table in tables:
                    try:
                        count_result = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                        stats["tables"][table] = {"row_count": count_result[0]}
                    except Exception as e:
                        stats["tables"][table] = {"error": str(e)}

        return stats</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/storage/duckdb_storage.py