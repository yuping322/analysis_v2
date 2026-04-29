"""
Layer 0: Data Source Connectors

Unified interface for alternative data source ingestion.
All connectors must implement the AltDataConnector interface.
"""

from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Optional, List, Dict, Any, Union
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class ValidationResult:
    """Schema validation result"""

    def __init__(self, is_valid: bool, errors: List[str] = None, warnings: List[str] = None):
        self.is_valid = is_valid
        self.errors = errors or []
        self.warnings = warnings or []

    def __bool__(self):
        return self.is_valid


class AltDataConnector(ABC):
    """
    Base class for all alternative data source connectors.

    All alternative data sources must implement this interface to ensure
    consistent data ingestion, validation, and metadata handling.
    """

    def __init__(self, source_name: str, config: Dict[str, Any] = None):
        self.source_name = source_name
        self.config = config or {}

    @abstractmethod
    def fetch(
        self,
        start_date: date,
        end_date: date,
        symbols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Fetch data from the alternative data source.

        Returns a DataFrame with mandatory columns:
          - symbol: Security identifier (unified to ISIN or internal entity_id)
          - event_time: When the data event occurred (data's claimed timestamp)
          - received_at: When we received the data (system timestamp, UTC)
          - as_of: Data's publication/availability timestamp
          - raw_value: The actual data value (JSON/dict for complex data)
          - source: Data source identifier
          - schema_version: Internal schema version for this data type

        Args:
            start_date: Start date for data fetching
            end_date: End date for data fetching
            symbols: Optional list of symbols to fetch (if supported)

        Returns:
            DataFrame with standardized columns
        """
        pass

    @abstractmethod
    def validate_schema(self, df: pd.DataFrame) -> ValidationResult:
        """
        Validate the fetched data against expected schema.

        Checks:
        - Required columns present
        - Data types correct
        - Value ranges reasonable
        - Symbol format valid
        - Timestamps in correct order (received_at >= as_of >= event_time)

        Args:
            df: DataFrame to validate

        Returns:
            ValidationResult with pass/fail status and any issues
        """
        pass

    @abstractmethod
    def get_publication_lag_days(self) -> int:
        """
        Return the typical publication lag for this data source.

        This is used for Point-in-Time correction to determine when
        data becomes available for backtesting.

        Returns:
            Typical lag in trading days
        """
        pass

    def get_metadata(self) -> Dict[str, Any]:
        """Return metadata about this data source"""
        return {
            "source_name": self.source_name,
            "connector_type": self.__class__.__name__,
            "publication_lag_days": self.get_publication_lag_days(),
            "supported_frequencies": getattr(self, "supported_frequencies", ["daily"]),
            "data_type": getattr(self, "data_type", "unknown"),
        }


class BaseConnector(AltDataConnector):
    """
    Base implementation with common functionality for all connectors
    """

    # Mandatory columns that all connectors must provide
    REQUIRED_COLUMNS = [
        "symbol", "event_time", "received_at", "as_of",
        "raw_value", "source", "schema_version"
    ]

    # Expected data types for each column
    COLUMN_DTYPES = {
        "symbol": "string",
        "event_time": "datetime64[ns, UTC]",
        "received_at": "datetime64[ns, UTC]",
        "as_of": "datetime64[ns, UTC]",
        "raw_value": "object",  # Can be scalar, dict, or JSON string
        "source": "string",
        "schema_version": "int64"
    }

    def validate_schema(self, df: pd.DataFrame) -> ValidationResult:
        """Default schema validation implementation"""
        errors = []
        warnings = []

        # Check required columns
        missing_cols = set(self.REQUIRED_COLUMNS) - set(df.columns)
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")

        # Check data types
        for col, expected_dtype in self.COLUMN_DTYPES.items():
            if col in df.columns:
                actual_dtype = str(df[col].dtype)
                if expected_dtype not in actual_dtype:
                    warnings.append(f"Column {col}: expected {expected_dtype}, got {actual_dtype}")

        # Check for empty dataframe
        if df.empty:
            errors.append("DataFrame is empty")

        # Check timestamp ordering
        if not df.empty and all(col in df.columns for col in ["event_time", "as_of", "received_at"]):
            invalid_order = df[df["received_at"] < df["as_of"]]
            if not invalid_order.empty:
                errors.append(f"{len(invalid_order)} rows have received_at < as_of")

            # Publication lag should be reasonable (not negative, not > 1 year)
            lag_days = (df["received_at"] - df["as_of"]).dt.days
            unreasonable_lags = lag_days[(lag_days < 0) | (lag_days > 365)]
            if not unreasonable_lags.empty:
                warnings.append(f"{len(unreasonable_lags)} rows have unreasonable publication lags")

        # Check for null values in critical columns
        for col in ["symbol", "source", "schema_version"]:
            if col in df.columns:
                null_count = df[col].isnull().sum()
                if null_count > 0:
                    errors.append(f"Column {col} has {null_count} null values")

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )