"""
Schema registry for version management and compatibility checks.

Features:
- Version management for schemas
- Automatic schema detection and registration
- Forward/backward compatibility validation
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd
import json
import hashlib

logger = logging.getLogger(__name__)


class SchemaVersion:
    """Represents a schema version"""

    def __init__(
        self,
        version: int,
        schema: Dict[str, Any],
        created_at: datetime,
        compatible_versions: Optional[List[int]] = None
    ):
        self.version = version
        self.schema = schema
        self.created_at = created_at
        self.compatible_versions = compatible_versions or []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "schema": self.schema,
            "created_at": self.created_at.isoformat(),
            "compatible_versions": self.compatible_versions
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SchemaVersion':
        return cls(
            version=data["version"],
            schema=data["schema"],
            created_at=datetime.fromisoformat(data["created_at"]),
            compatible_versions=data.get("compatible_versions", [])
        )


class SchemaRegistry:
    """
    Schema registry for managing schema versions and compatibility.

    Provides:
    - Schema version management
    - Automatic schema detection and registration
    - Forward/backward compatibility validation
    """

    def __init__(self, registry_path: Union[str, Path]):
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)

        # In-memory cache
        self._cache: Dict[str, List[SchemaVersion]] = {}
        self._load_cache()

    def _load_cache(self):
        """Load schema versions from disk"""
        for schema_file in self.registry_path.glob("*.json"):
            source = schema_file.stem
            with open(schema_file) as f:
                data = json.load(f)
                versions = [SchemaVersion.from_dict(v) for v in data.get("versions", [])]
                self._cache[source] = versions

    def _save_cache(self):
        """Save schema versions to disk"""
        for source, versions in self._cache.items():
            schema_file = self.registry_path / f"{source}.json"
            data = {
                "source": source,
                "versions": [v.to_dict() for v in versions],
                "last_updated": datetime.now().isoformat()
            }
            with open(schema_file, 'w') as f:
                json.dump(data, f, indent=2)

    def register_schema(
        self,
        source: str,
        schema: Dict[str, Any],
        check_compatibility: bool = True
    ) -> SchemaVersion:
        """
        Register a new schema version.

        Args:
            source: Data source name
            schema: Schema definition
            check_compatibility: Whether to check compatibility with existing versions

        Returns:
            The registered schema version
        """
        if source not in self._cache:
            self._cache[source] = []

        existing_versions = self._cache[source]

        # Check if schema already exists
        schema_hash = self._hash_schema(schema)
        for version in existing_versions:
            if self._hash_schema(version.schema) == schema_hash:
                logger.info(f"Schema for {source} already exists as version {version.version}")
                return version

        # Check compatibility if requested
        if check_compatibility and existing_versions:
            latest_version = max(existing_versions, key=lambda v: v.version)
            if not self._is_compatible(schema, latest_version.schema):
                raise ValueError(f"New schema for {source} is not compatible with version {latest_version.version}")

        # Create new version
        new_version_num = max((v.version for v in existing_versions), default=0) + 1
        new_version = SchemaVersion(
            version=new_version_num,
            schema=schema,
            created_at=datetime.now(),
            compatible_versions=[v.version for v in existing_versions if self._is_compatible(schema, v.schema)]
        )

        self._cache[source].append(new_version)
        self._save_cache()

        logger.info(f"Registered new schema version {new_version_num} for {source}")
        return new_version

    def get_schema(self, source: str, version: Optional[int] = None) -> Optional[SchemaVersion]:
        """Get schema for a source"""
        if source not in self._cache:
            return None

        versions = self._cache[source]
        if not versions:
            return None

        if version is None:
            # Return latest
            return max(versions, key=lambda v: v.version)

        # Find specific version
        for v in versions:
            if v.version == version:
                return v

        return None

    def get_all_versions(self, source: str) -> List[SchemaVersion]:
        """Get all schema versions for a source"""
        return self._cache.get(source, [])

    def detect_schema(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Automatically detect schema from data"""
        schema = {}

        for col, dtype in data.dtypes.items():
            schema[col] = {
                "type": self._infer_type(dtype, col, data),
                "nullable": data[col].isnull().any(),
                "description": ""  # Could be enhanced with metadata
            }

        return schema

    def _infer_type(self, dtype, col_name: str, data: pd.DataFrame) -> str:
        """Infer type string from pandas dtype"""
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return "timestamp"
        elif pd.api.types.is_integer_dtype(dtype):
            return "integer"
        elif pd.api.types.is_float_dtype(dtype):
            return "float"
        elif pd.api.types.is_bool_dtype(dtype):
            return "boolean"
        else:
            # Check for JSON-like content
            sample = data[col_name].dropna().head(5)
            if any(isinstance(x, str) and (x.startswith('{') or x.startswith('[')) for x in sample):
                return "json"
            return "string"

    def _hash_schema(self, schema: Dict[str, Any]) -> str:
        """Create hash of schema for comparison"""
        # Sort keys for consistent hashing
        schema_str = json.dumps(schema, sort_keys=True)
        return hashlib.md5(schema_str.encode()).hexdigest()

    def _is_compatible(self, new_schema: Dict[str, Any], existing_schema: Dict[str, Any]) -> bool:
        """
        Check if new schema is backward compatible with existing schema.

        Compatibility rules:
        - New columns can be added
        - Existing columns cannot be removed
        - Existing column types cannot change
        - Nullable can change from false to true, but not vice versa
        """
        existing_cols = set(existing_schema.keys())
        new_cols = set(new_schema.keys())

        # Check for removed columns
        removed_cols = existing_cols - new_cols
        if removed_cols:
            logger.warning(f"Schema compatibility: removed columns {removed_cols}")
            return False

        # Check existing columns
        for col in existing_cols:
            existing_info = existing_schema[col]
            new_info = new_schema[col]

            # Type must match
            if existing_info["type"] != new_info["type"]:
                logger.warning(f"Schema compatibility: type change for {col}: {existing_info['type']} -> {new_info['type']}")
                return False

            # Nullable can only change from false to true
            if existing_info["nullable"] and not new_info["nullable"]:
                logger.warning(f"Schema compatibility: nullable change for {col}: {existing_info['nullable']} -> {new_info['nullable']}")
                return False

        # New columns are allowed
        added_cols = new_cols - existing_cols
        if added_cols:
            logger.info(f"Schema compatibility: added columns {added_cols}")

        return True

    def validate_data_against_schema(self, data: pd.DataFrame, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Validate data against schema"""
        validation_result = {
            "valid": True,
            "errors": [],
            "warnings": []
        }

        # Check required columns
        data_cols = set(data.columns)
        schema_cols = set(schema.keys())

        missing_cols = schema_cols - data_cols
        if missing_cols:
            validation_result["errors"].append(f"Missing required columns: {missing_cols}")
            validation_result["valid"] = False

        # Check column types
        for col in data_cols & schema_cols:
            expected_type = schema[col]["type"]
            actual_type = self._infer_type(data[col].dtype, col, data)

            if not self._types_compatible(expected_type, actual_type):
                validation_result["errors"].append(f"Type mismatch for {col}: expected {expected_type}, got {actual_type}")
                validation_result["valid"] = False

        # Check nullability
        for col in data_cols & schema_cols:
            if not schema[col]["nullable"] and data[col].isnull().any():
                validation_result["errors"].append(f"Column {col} contains null values but is not nullable")
                validation_result["valid"] = False

        return validation_result

    def _types_compatible(self, expected: str, actual: str) -> bool:
        """Check if actual type is compatible with expected type"""
        # Simple compatibility check - could be more sophisticated
        type_mapping = {
            "integer": ["integer"],
            "float": ["float", "integer"],
            "string": ["string", "json"],
            "json": ["json", "string"],
            "boolean": ["boolean"],
            "timestamp": ["timestamp"]
        }

        return actual in type_mapping.get(expected, [])

    def get_compatibility_matrix(self, source: str) -> Dict[str, List[int]]:
        """Get compatibility matrix for all versions of a source"""
        versions = self.get_all_versions(source)

        matrix = {}
        for version in versions:
            matrix[f"v{version.version}"] = version.compatible_versions

        return matrix

    def migrate_data_to_version(
        self,
        data: pd.DataFrame,
        from_version: int,
        to_version: int,
        source: str
    ) -> pd.DataFrame:
        """
        Migrate data from one schema version to another.

        This is a basic implementation - real migration might require custom logic.
        """
        from_schema = self.get_schema(source, from_version)
        to_schema = self.get_schema(source, to_version)

        if not from_schema or not to_schema:
            raise ValueError(f"Schema version not found: from={from_version}, to={to_version}")

        migrated_data = data.copy()

        # Handle added columns
        for col in set(to_schema.schema.keys()) - set(from_schema.schema.keys()):
            if to_schema.schema[col]["nullable"]:
                migrated_data[col] = None
            else:
                raise ValueError(f"Cannot migrate: new non-nullable column {col}")

        # Handle removed columns (shouldn't happen if compatible)
        removed_cols = set(from_schema.schema.keys()) - set(to_schema.schema.keys())
        if removed_cols:
            logger.warning(f"Dropping columns during migration: {removed_cols}")
            migrated_data = migrated_data.drop(columns=removed_cols)

        return migrated_data</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/storage/registry.py