"""
Layer 8: Factor Library Management

Manages factor metadata, versioning, and registry for production deployment.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..statistics import FactorMetadata

logger = logging.getLogger(__name__)


class ProductionFactorRegistry:
    """
    Production factor registry with versioning and metadata management.

    命名：不叫 FactorRegistry——那个名字已经被 factors/base.py::FactorRegistry
    （表达式/因子计算注册表，几乎全仓库都在用）占用；曾经 evaluation/__init__.py
    的兼容层把 `from analysis_v2.evaluation import FactorRegistry` 解析到
    *这个*类而不是 factors.base 的那个，是一个容易踩的命名陷阱。
    """

    def __init__(self, storage_path: str | Path):
        """
        Initialize factor registry

        Args:
            storage_path: Path to store factor metadata
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self._metadata_cache: dict[str, FactorMetadata] = {}
        self._load_metadata()

    def register_factor(
        self, factor_id: str, metadata: FactorMetadata, overwrite: bool = False
    ) -> bool:
        """
        Register or update a factor in the library

        Args:
            factor_id: Unique factor identifier
            metadata: Factor metadata
            overwrite: Whether to overwrite existing factor

        Returns:
            True if registration successful
        """
        if factor_id in self._metadata_cache and not overwrite:
            logger.warning(
                f"Factor {factor_id} already exists. Use overwrite=True to update."
            )
            return False

        # Update timestamp
        metadata.last_updated = datetime.now().isoformat()
        metadata.code_version = self._get_current_code_version()

        # Validate metadata
        if not self._validate_metadata(metadata):
            logger.error(f"Invalid metadata for factor {factor_id}")
            return False

        # Save to storage
        self._save_metadata(factor_id, metadata)
        self._metadata_cache[factor_id] = metadata

        logger.info(f"Registered factor {factor_id} v{metadata.version}")
        return True

    def get_factor(self, factor_id: str) -> FactorMetadata | None:
        """Retrieve factor metadata"""
        return self._metadata_cache.get(factor_id)

    def list_factors(
        self, status: str | None = None, data_source: str | None = None
    ) -> list[str]:
        """List factors with optional filtering"""
        factors = list(self._metadata_cache.keys())

        if status:
            factors = [f for f in factors if self._metadata_cache[f].status == status]

        if data_source:
            factors = [
                f for f in factors if self._metadata_cache[f].data_source == data_source
            ]

        return factors

    def update_validation_results(
        self, factor_id: str, validation_results: dict[str, Any]
    ) -> bool:
        """Update factor validation results"""
        if factor_id not in self._metadata_cache:
            logger.error(f"Factor {factor_id} not found")
            return False

        metadata = self._metadata_cache[factor_id]
        metadata.validation_results.update(validation_results)
        metadata.last_updated = datetime.now().isoformat()

        self._save_metadata(factor_id, metadata)
        return True

    def deprecate_factor(self, factor_id: str, reason: str) -> bool:
        """Mark factor as deprecated"""
        if factor_id not in self._metadata_cache:
            return False

        metadata = self._metadata_cache[factor_id]
        metadata.status = "deprecated"
        metadata.validation_results["deprecation_reason"] = reason
        metadata.last_updated = datetime.now().isoformat()

        self._save_metadata(factor_id, metadata)
        return True

    def get_lineage(self, factor_id: str) -> dict[str, Any]:
        """Get factor lineage information"""
        metadata = self.get_factor(factor_id)
        if not metadata:
            return {}

        return {
            "factor_id": factor_id,
            "data_sources": [metadata.data_source],
            "construction_steps": list(metadata.construction.keys()),
            "code_version": metadata.code_version,
            "pipeline_run_id": metadata.pipeline_run_id,
            "created_at": metadata.created_at,
            "last_updated": metadata.last_updated,
        }

    def _validate_metadata(self, metadata: FactorMetadata) -> bool:
        """Validate factor metadata"""
        required_fields = [
            "factor_id",
            "display_name",
            "data_source",
            "version",
            "construction",
            "validation_results",
        ]

        for field in required_fields:
            val = getattr(metadata, field, None)
            if val is None or (isinstance(val, str) and not val):
                logger.error(f"Missing required field: {field}")
                return False

        # Validate version format
        try:
            version_parts = metadata.version.split(".")
            if len(version_parts) < 2:
                raise ValueError
            int(version_parts[0])  # Major version should be int
        except (ValueError, IndexError):
            logger.exception(f"Invalid version format: {metadata.version}")
            return False

        return True

    def _save_metadata(self, factor_id: str, metadata: FactorMetadata):
        """Save metadata to storage"""
        file_path = self.storage_path / f"{factor_id}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, indent=2, ensure_ascii=False)

    def _load_metadata(self):
        """Load all metadata from storage"""
        if not self.storage_path.exists():
            return

        for json_file in self.storage_path.glob("*.json"):
            try:
                with open(json_file, encoding="utf-8") as f:
                    data = json.load(f)
                    metadata = FactorMetadata.from_dict(data)
                    self._metadata_cache[metadata.factor_id] = metadata
            except Exception as e:
                logger.warning(f"Failed to load metadata from {json_file}: {e}")

    def _get_current_code_version(self) -> str:
        """Get current code version (simplified)"""
        # In practice, would get from git
        return "v1.0.0"

    def generate_report(self) -> pd.DataFrame:
        """Generate summary report of all factors"""
        if not self._metadata_cache:
            return pd.DataFrame()

        records = []
        for metadata in self._metadata_cache.values():
            record = {
                "factor_id": metadata.factor_id,
                "display_name": metadata.display_name,
                "data_source": metadata.data_source,
                "version": metadata.version,
                "status": metadata.status,
                "ic_mean": metadata.validation_results.get("rank_ic_mean", 0),
                "coverage": metadata.validation_results.get("coverage_ratio", 0),
                "sharpe": metadata.validation_results.get("long_short_sharpe", 0),
                "created_at": metadata.created_at,
                "last_updated": metadata.last_updated,
            }
            records.append(record)

        return pd.DataFrame(records)
