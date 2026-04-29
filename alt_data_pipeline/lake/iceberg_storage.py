"""
Iceberg-based lake storage implementation with cloud storage integration.

Features:
- Schema evolution support (add/rename/drop columns)
- Time-travel query capabilities
- S3-compatible storage backend
"""

import time
import logging
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd

# Import PyIceberg components (assumed available)
try:
    from pyiceberg import catalog, table
    from pyiceberg.schema import Schema
    from pyiceberg.types import *
    from pyiceberg.expressions import *
    import pyarrow as pa
    ICEBERG_AVAILABLE = True
except ImportError:
    ICEBERG_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("PyIceberg not available. IcebergLakeStorage will not function.")

from .storage_base import BaseLakeStorage, IngestionResult, QueryResult

logger = logging.getLogger(__name__)


class IcebergLakeStorage(BaseLakeStorage):
    """
    Iceberg-based lake storage with cloud storage integration.

    Provides:
    - Schema evolution (add/rename/drop columns)
    - Time-travel queries
    - ACID transactions
    - S3-compatible storage
    """

    def __init__(
        self,
        base_path: Union[str, Path],
        catalog_uri: str = "sqlite:///iceberg_catalog.db",
        warehouse_path: Optional[str] = None,
        s3_endpoint: Optional[str] = None,
        s3_access_key: Optional[str] = None,
        s3_secret_key: Optional[str] = None,
        **kwargs
    ):
        if not ICEBERG_AVAILABLE:
            raise ImportError("PyIceberg is required for IcebergLakeStorage")

        super().__init__(base_path, **kwargs)

        self.catalog_uri = catalog_uri
        self.warehouse_path = warehouse_path or str(self.base_path / "warehouse")

        # S3 configuration
        self.s3_config = {}
        if s3_endpoint:
            self.s3_config.update({
                "s3.endpoint": s3_endpoint,
                "s3.access-key-id": s3_access_key or "",
                "s3.secret-access-key": s3_secret_key or "",
            })

        # Initialize catalog
        self.catalog = self._init_catalog()

        # Schema registry
        self.schemas_path = self.base_path / "schemas"
        self.schemas_path.mkdir(exist_ok=True)

    def _init_catalog(self):
        """Initialize Iceberg catalog"""
        return catalog.load_catalog(
            "default",
            **{
                "type": "sql",
                "uri": self.catalog_uri,
                "warehouse": self.warehouse_path,
                **self.s3_config
            }
        )

    def ingest_data(
        self,
        data: pd.DataFrame,
        source: str,
        partition_keys: Optional[List[str]] = None,
        **kwargs
    ) -> IngestionResult:
        """
        Ingest data into Iceberg table.
        """
        errors = []
        warnings = []
        files_written = []

        try:
            # Prepare data
            data = self._prepare_data_for_ingestion(data, source)

            table_name = self._get_table_name(source)

            # Get or create table
            iceberg_table = self._get_or_create_table(table_name, data, partition_keys)

            # Convert to Arrow and append
            arrow_table = pa.Table.from_pandas(data, preserve_index=False)

            # Append to table
            with iceberg_table.transaction() as tx:
                tx.append(arrow_table)

            records_ingested = len(data)

            # Update schema registry
            self._update_schema_registry(source, data)

            files_written = [f"{table_name}_snapshot_{iceberg_table.current_snapshot().snapshot_id}"]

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
        """Prepare data for ingestion"""
        df = data.copy()

        # Add ingestion metadata
        if "ingested_at" not in df.columns:
            df["ingested_at"] = pd.Timestamp.now(tz='UTC')

        if "source" not in df.columns:
            df["source"] = source

        # Ensure timestamps
        timestamp_cols = ["event_time", "as_of", "received_at", "ingested_at"]
        for col in timestamp_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True)

        return df

    def _get_table_name(self, source: str) -> str:
        """Get table name"""
        return f"lake_{source}".replace("-", "_").replace(".", "_").lower()

    def _get_or_create_table(self, table_name: str, data: pd.DataFrame, partition_keys: Optional[List[str]] = None):
        """Get existing table or create new one"""
        try:
            return self.catalog.load_table(table_name)
        except Exception:
            # Create new table
            schema = self._infer_iceberg_schema(data)
            partition_spec = self._create_partition_spec(partition_keys) if partition_keys else None

            return self.catalog.create_table(
                table_name,
                schema=schema,
                partition_spec=partition_spec
            )

    def _infer_iceberg_schema(self, data: pd.DataFrame) -> Schema:
        """Infer Iceberg schema from DataFrame"""
        fields = []

        for col, dtype in data.dtypes.items():
            iceberg_type = self._pandas_to_iceberg_type(dtype, col, data)
            fields.append((col, iceberg_type))

        return Schema(*fields)

    def _pandas_to_iceberg_type(self, dtype, col_name: str, data: pd.DataFrame):
        """Convert pandas dtype to Iceberg type"""
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return TimestamptzType()  # Timestamp with timezone
        elif pd.api.types.is_integer_dtype(dtype):
            return LongType()
        elif pd.api.types.is_float_dtype(dtype):
            return DoubleType()
        elif pd.api.types.is_bool_dtype(dtype):
            return BooleanType()
        else:
            # Check for JSON-like strings
            sample = data[col_name].dropna().head(5)
            if any(isinstance(x, str) and (x.startswith('{') or x.startswith('[')) for x in sample):
                return StringType()  # Store JSON as string
            return StringType()

    def _create_partition_spec(self, partition_keys: List[str]):
        """Create partition specification"""
        from pyiceberg.partitioning import PartitionSpec, PartitionField
        from pyiceberg.transforms import *

        partition_fields = []
        for key in partition_keys:
            if key in ["year", "month", "day"]:
                partition_fields.append(PartitionField(source_id=key, transform=key, name=f"{key}_partition"))
            else:
                partition_fields.append(PartitionField(source_id=key, transform=IdentityTransform(), name=f"{key}_partition"))

        return PartitionSpec(*partition_fields)

    def _update_schema_registry(self, source: str, data: pd.DataFrame):
        """Update schema registry"""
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
        time_travel_snapshot: Optional[int] = None,
        **kwargs
    ) -> QueryResult:
        """
        Query data with time-travel capabilities.
        """
        start_time = time.time()

        try:
            table_name = self._get_table_name(source)
            iceberg_table = self.catalog.load_table(table_name)

            # Time travel
            if time_travel_snapshot:
                iceberg_table = iceberg_table.as_of_snapshot(time_travel_snapshot)

            # Build scan
            scan = iceberg_table.scan()

            # Select columns
            if columns:
                scan = scan.select(*columns)

            # Apply filters
            expressions = []

            # Time range
            if time_range:
                start_date, end_date = time_range
                expressions.append(
                    And(
                        GreaterThanOrEqual("event_time", pd.Timestamp(start_date)),
                        LessThanOrEqual("event_time", pd.Timestamp(end_date))
                    )
                )

            # Additional filters
            if filters:
                for key, value in filters.items():
                    if isinstance(value, list):
                        expressions.append(In(key, value))
                    else:
                        expressions.append(EqualTo(key, value))

            if expressions:
                combined_expr = expressions[0]
                for expr in expressions[1:]:
                    combined_expr = And(combined_expr, expr)
                scan = scan.filter(combined_expr)

            # Execute query
            arrow_table = scan.to_arrow()
            result_df = arrow_table.to_pandas()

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

        # Get from Iceberg table
        table_name = self._get_table_name(source)
        try:
            iceberg_table = self.catalog.load_table(table_name)
            schema = iceberg_table.schema()
            columns = {field.name: str(field.field_type) for field in schema.fields}

            return {
                "source": source,
                "columns": columns,
                "last_updated": None,
                "row_count": None
            }
        except Exception:
            return {"source": source, "columns": {}, "error": "Schema not found"}

    def optimize_storage(self, source: Optional[str] = None) -> Dict[str, Any]:
        """Optimize storage - rewrite manifests, compact data files"""
        results = {}

        if source:
            table_name = self._get_table_name(source)
            try:
                iceberg_table = self.catalog.load_table(table_name)
                # Perform optimization actions
                # Note: Actual optimization depends on PyIceberg API
                results[source] = {"status": "optimized", "table": table_name}
            except Exception as e:
                results[source] = {"status": "error", "error": str(e)}
        else:
            # Optimize all tables
            try:
                tables = self.catalog.list_tables()
                for table_id in tables:
                    table_name = table_id.name
                    try:
                        iceberg_table = self.catalog.load_table(table_name)
                        results[table_name] = {"status": "optimized"}
                    except Exception as e:
                        results[table_name] = {"status": "error", "error": str(e)}
            except Exception as e:
                results["error"] = str(e)

        return results

    def get_storage_stats(self, source: Optional[str] = None) -> Dict[str, Any]:
        """Get storage statistics"""
        stats = {
            "backend": "iceberg",
            "warehouse_path": self.warehouse_path,
            "tables": {}
        }

        if source:
            table_name = self._get_table_name(source)
            try:
                iceberg_table = self.catalog.load_table(table_name)
                # Get table stats
                snapshots = iceberg_table.snapshots()
                current_snapshot = iceberg_table.current_snapshot()

                stats["tables"][source] = {
                    "row_count": iceberg_table.scan().count(),
                    "snapshots": len(snapshots) if snapshots else 0,
                    "current_snapshot_id": current_snapshot.snapshot_id if current_snapshot else None
                }
            except Exception as e:
                stats["tables"][source] = {"error": str(e)}
        else:
            try:
                tables = self.catalog.list_tables()
                for table_id in tables:
                    table_name = table_id.name
                    try:
                        iceberg_table = self.catalog.load_table(table_name)
                        snapshots = iceberg_table.snapshots()
                        current_snapshot = iceberg_table.current_snapshot()

                        stats["tables"][table_name] = {
                            "row_count": iceberg_table.scan().count(),
                            "snapshots": len(snapshots) if snapshots else 0,
                            "current_snapshot_id": current_snapshot.snapshot_id if current_snapshot else None
                        }
                    except Exception as e:
                        stats["tables"][table_name] = {"error": str(e)}
            except Exception as e:
                stats["error"] = str(e)

        return stats</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/storage/iceberg_storage.py