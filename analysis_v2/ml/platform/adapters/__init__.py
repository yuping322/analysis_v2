"""Adapters — connect external data sources to the platform."""

from analysis_v2.ml.platform.adapters.parquet import (
    ParquetAdapter,
    parquet_reader,
)

__all__ = [
    "ParquetAdapter",
    "parquet_reader",
]
