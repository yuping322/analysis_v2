"""
Layer 1: Raw Lake Storage

Handles ingestion, storage, and retrieval of raw alternative data.
Implements immutable storage principles with schema validation.
"""

from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import logging
from dataclasses import dataclass

from connectors.base import AltDataConnector, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    """Result of data ingestion operation"""
    success: bool
    records_ingested: int
    files_written: List[str]
    errors: List[str]
    warnings: List[str]


class RawLakeStorage:
    """
    Raw data lake storage with immutable append-only semantics.

    Key principles:
    - Immutable: Raw data is never modified once written
    - Append-only: New data is always appended, never overwrites
    - Schema validation: Strict validation before storage
    - Partitioned: Data partitioned by source, date for efficient querying
    """

    def __init__(
        self,
        base_path: Union[str, Path],
        file_format: str = "parquet",
        partition_by: List[str] = None
    ):
        """
        Initialize raw lake storage

        Args:
            base_path: Base directory for storing raw data
            file_format: Storage format ("parquet", "delta", "iceberg")
            partition_by: Columns to partition by (default: ["source", "year", "month", "day"])
        """
        self.base_path = Path(base_path)
        self.file_format = file_format
        self.partition_by = partition_by or ["source", "year", "month", "day"]

        # Create base directory if it doesn't exist
        self.base_path.mkdir(parents=True, exist_ok=True)

        # Initialize subdirectories
        self.data_path = self.base_path / "data"
        self.metadata_path = self.base_path / "_metadata"
        self.temp_path = self.base_path / "_temp"

        for path in [self.data_path, self.metadata_path, self.temp_path]:
            path.mkdir(exist_ok=True)

    def ingest_data(
        self,
        connector: AltDataConnector,
        start_date: date,
        end_date: date,
        symbols: Optional[List[str]] = None,
        validate_schema: bool = True,
        dry_run: bool = False
    ) -> IngestionResult:
        """
        Ingest data from a connector into the raw lake

        Args:
            connector: Data source connector
            start_date: Start date for data fetching
            end_date: End date for data fetching
            symbols: Optional symbols to fetch
            validate_schema: Whether to validate schema before ingestion
            dry_run: If True, validate but don't write data

        Returns:
            IngestionResult with operation details
        """
        errors = []
        warnings = []
        files_written = []

        try:
            # Fetch data from connector
            logger.info(f"Fetching data from {connector.source_name} for {start_date} to {end_date}")
            df = connector.fetch(start_date, end_date, symbols)

            if df.empty:
                return IngestionResult(
                    success=True,
                    records_ingested=0,
                    files_written=[],
                    errors=[],
                    warnings=["No data returned from connector"]
                )

            # Validate schema if requested
            if validate_schema:
                validation = connector.validate_schema(df)
                if not validation.is_valid:
                    errors.extend(validation.errors)
                if validation.warnings:
                    warnings.extend(validation.warnings)

                if errors:
                    return IngestionResult(
                        success=False,
                        records_ingested=0,
                        files_written=[],
                        errors=errors,
                        warnings=warnings
                    )

            # Add ingestion metadata
            df = self._add_ingestion_metadata(df)

            # Skip writing if dry run
            if dry_run:
                return IngestionResult(
                    success=True,
                    records_ingested=len(df),
                    files_written=[],
                    errors=[],
                    warnings=warnings + ["Dry run - no data written"]
                )

            # Write data to lake
            files_written = self._write_partitioned_data(df)

            # Update metadata
            self._update_ingestion_metadata(connector, df)

            logger.info(f"Successfully ingested {len(df)} records from {connector.source_name}")

            return IngestionResult(
                success=True,
                records_ingested=len(df),
                files_written=files_written,
                errors=[],
                warnings=warnings
            )

        except Exception as e:
            error_msg = f"Ingestion failed for {connector.source_name}: {str(e)}"
            logger.error(error_msg)
            return IngestionResult(
                success=False,
                records_ingested=0,
                files_written=[],
                errors=[error_msg],
                warnings=warnings
            )

    def _add_ingestion_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ingestion timestamp and other metadata"""
        df_copy = df.copy()

        # Add ingestion timestamp if not present
        if "ingested_at" not in df_copy.columns:
            df_copy["ingested_at"] = pd.Timestamp.now(tz='UTC')

        # Ensure all timestamp columns are UTC
        timestamp_cols = ["event_time", "received_at", "as_of", "ingested_at"]
        for col in timestamp_cols:
            if col in df_copy.columns:
                df_copy[col] = pd.to_datetime(df_copy[col], utc=True)

        # Add partition columns
        df_copy["year"] = df_copy["event_time"].dt.year
        df_copy["month"] = df_copy["event_time"].dt.month
        df_copy["day"] = df_copy["event_time"].dt.day

        return df_copy

    def _write_partitioned_data(self, df: pd.DataFrame) -> List[str]:
        """Write data partitioned by source and date"""
        files_written = []

        # Group by partition keys
        partition_cols = [col for col in self.partition_by if col in df.columns]
        if not partition_cols:
            # Fallback to single file if no partition columns
            output_path = self.data_path / f"data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
            self._write_parquet_file(df, output_path)
            files_written.append(str(output_path))
            return files_written

        # Partition and write
        grouped = df.groupby(partition_cols)
        for partition_values, group_df in grouped:
            if isinstance(partition_values, tuple):
                partition_path = "/".join(str(v) for v in partition_values)
            else:
                partition_path = str(partition_values)

            partition_dir = self.data_path / partition_path
            partition_dir.mkdir(parents=True, exist_ok=True)

            filename = f"part_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
            output_path = partition_dir / filename

            self._write_parquet_file(group_df, output_path)
            files_written.append(str(output_path))

        return files_written

    def _write_parquet_file(self, df: pd.DataFrame, output_path: Path):
        """Write DataFrame to Parquet file with proper schema"""
        # Convert to PyArrow table for better type handling
        table = pa.Table.from_pandas(df, preserve_index=False)

        # Write with compression and other optimizations
        pq.write_table(
            table,
            output_path,
            compression='snappy',
            use_dictionary=True,
            row_group_size=50000
        )

    def _update_ingestion_metadata(self, connector: AltDataConnector, df: pd.DataFrame):
        """Update ingestion metadata and schema history"""
        metadata_file = self.metadata_path / "ingestion_log.parquet"

        # Create metadata record
        metadata_record = pd.DataFrame([{
            "source": connector.source_name,
            "ingestion_time": pd.Timestamp.now(tz='UTC'),
            "start_date": df["event_time"].min(),
            "end_date": df["event_time"].max(),
            "records_ingested": len(df),
            "schema_version": df["schema_version"].iloc[0] if "schema_version" in df.columns else 1,
            "data_quality_score": self._calculate_data_quality_score(df)
        }])

        # Append to existing metadata or create new
        if metadata_file.exists():
            existing = pd.read_parquet(metadata_file)
            updated = pd.concat([existing, metadata_record], ignore_index=True)
        else:
            updated = metadata_record

        updated.to_parquet(metadata_file, index=False)

    def _calculate_data_quality_score(self, df: pd.DataFrame) -> float:
        """Calculate a simple data quality score (0-1)"""
        score = 1.0

        # Penalize for null values in critical columns
        critical_cols = ["symbol", "event_time", "received_at", "as_of"]
        for col in critical_cols:
            if col in df.columns:
                null_rate = df[col].isnull().mean()
                score -= null_rate * 0.5  # 50% penalty per critical column

        # Penalize for unreasonable timestamp ordering
        if all(col in df.columns for col in ["event_time", "as_of", "received_at"]):
            invalid_order = (df["received_at"] < df["as_of"]).mean()
            score -= invalid_order * 0.3

        return max(0.0, score)

    def query_raw_data(
        self,
        source: str,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        symbols: Optional[List[str]] = None,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Query raw data from the lake

        Args:
            source: Data source name
            start_date: Start date filter
            end_date: End date filter
            symbols: Symbol filter
            columns: Columns to select

        Returns:
            Filtered DataFrame
        """
        # This is a simplified implementation
        # In production, would use partitioning for efficient querying
        import glob

        pattern = str(self.data_path / source / "**" / "*.parquet")
        files = glob.glob(pattern, recursive=True)

        if not files:
            return pd.DataFrame()

        # Read and concatenate all matching files
        dfs = []
        for file in files:
            df = pd.read_parquet(file)

            # Apply filters
            if start_date:
                df = df[df["event_time"].dt.date >= start_date]
            if end_date:
                df = df[df["event_time"].dt.date <= end_date]
            if symbols:
                df = df[df["symbol"].isin(symbols)]
            if columns:
                available_cols = [col for col in columns if col in df.columns]
                df = df[available_cols]

            if not df.empty:
                dfs.append(df)

        if not dfs:
            return pd.DataFrame()

        return pd.concat(dfs, ignore_index=True)

    def get_ingestion_history(self, source: Optional[str] = None) -> pd.DataFrame:
        """Get ingestion history and metadata"""
        metadata_file = self.metadata_path / "ingestion_log.parquet"
        if not metadata_file.exists():
            return pd.DataFrame()

        df = pd.read_parquet(metadata_file)
        if source:
            df = df[df["source"] == source]

        return df.sort_values("ingestion_time", ascending=False)