"""
Base storage interfaces for lake storage implementations.
"""

from abc import ABC, abstractmethod
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd
from dataclasses import dataclass


@dataclass
class IngestionResult:
    """Result of data ingestion operation"""
    success: bool
    records_ingested: int
    files_written: List[str]
    errors: List[str]
    warnings: List[str]


@dataclass
class QueryResult:
    """Result of data query operation"""
    data: pd.DataFrame
    execution_time: float
    records_returned: int


class BaseLakeStorage(ABC):
    """
    Abstract base class for lake storage implementations.

    Provides common interface for different storage backends like DuckDB and Iceberg.
    """

    def __init__(self, base_path: Union[str, Path], **kwargs):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def ingest_data(
        self,
        data: pd.DataFrame,
        source: str,
        partition_keys: Optional[List[str]] = None,
        **kwargs
    ) -> IngestionResult:
        """
        Ingest data into the storage system.

        Args:
            data: DataFrame to ingest
            source: Data source identifier
            partition_keys: Optional partition keys
            **kwargs: Implementation-specific parameters

        Returns:
            IngestionResult with operation details
        """
        pass

    @abstractmethod
    def query_data(
        self,
        source: str,
        filters: Optional[Dict[str, Any]] = None,
        columns: Optional[List[str]] = None,
        time_range: Optional[tuple[date, date]] = None,
        **kwargs
    ) -> QueryResult:
        """
        Query data from the storage system.

        Args:
            source: Data source identifier
            filters: Additional filters (e.g., entity_id, symbol)
            columns: Columns to select
            time_range: Optional time range filter
            **kwargs: Implementation-specific parameters

        Returns:
            QueryResult with data and metadata
        """
        pass

    @abstractmethod
    def get_schema(self, source: str) -> Dict[str, Any]:
        """
        Get schema information for a data source.

        Args:
            source: Data source identifier

        Returns:
            Schema information
        """
        pass

    @abstractmethod
    def optimize_storage(self, source: Optional[str] = None) -> Dict[str, Any]:
        """
        Optimize storage (indexes, compaction, etc.).

        Args:
            source: Optional specific source to optimize

        Returns:
            Optimization results
        """
        pass

    @abstractmethod
    def get_storage_stats(self, source: Optional[str] = None) -> Dict[str, Any]:
        """
        Get storage statistics.

        Args:
            source: Optional specific source

        Returns:
            Storage statistics
        """
        pass</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/storage/base.py