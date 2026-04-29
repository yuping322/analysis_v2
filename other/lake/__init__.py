"""
Raw Lake Storage Layer

Provides immutable, append-only storage for raw alternative data
with schema validation and partitioned organization.
"""

from .storage import RawLakeStorage, IngestionResult

__all__ = [
    "RawLakeStorage",
    "IngestionResult",
]