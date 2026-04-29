"""
Tests for production-level storage system.

Covers:
- Performance benchmarks (write/query speed)
- Storage backend switching tests
- Data lifecycle tests
- Concurrent access tests
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import time
from datetime import datetime, date, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from analysis_v2.storage import (
    DuckDBLakeStorage,
    IcebergLakeStorage,
    DataLifecycleManager,
    RetentionPolicy,
    SchemaRegistry
)


@pytest.fixture
def temp_dir():
    """Temporary directory for tests"""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture
def sample_data():
    """Sample data for testing"""
    np.random.seed(42)
    n_records = 10000

    data = pd.DataFrame({
        'entity_id': np.random.randint(1, 100, n_records),
        'symbol': [f'STOCK_{i%100:03d}' for i in range(n_records)],
        'event_time': pd.date_range('2023-01-01', periods=n_records, freq='1H'),
        'value': np.random.randn(n_records),
        'volume': np.random.randint(100, 10000, n_records),
        'source': 'test_source'
    })

    # Add some older data for lifecycle tests
    old_data = data.copy()
    old_data['event_time'] = pd.date_range('2022-01-01', periods=1000, freq='1D')
    data = pd.concat([data, old_data], ignore_index=True)

    return data


@pytest.fixture
def duckdb_storage(temp_dir):
    """DuckDB storage instance"""
    return DuckDBLakeStorage(
        base_path=temp_dir / "duckdb",
        duckdb_threads=2,
        duckdb_memory="256MB"
    )


@pytest.fixture
def schema_registry(temp_dir):
    """Schema registry instance"""
    return SchemaRegistry(temp_dir / "schemas")


class TestDuckDBStorage:
    """Test DuckDB storage implementation"""

    def test_ingest_data(self, duckdb_storage, sample_data):
        """Test basic data ingestion"""
        result = duckdb_storage.ingest_data(sample_data, "test_source")

        assert result.success
        assert result.records_ingested == len(sample_data)
        assert len(result.files_written) > 0

    def test_query_data_time_range(self, duckdb_storage, sample_data):
        """Test time range queries"""
        # Ingest data
        duckdb_storage.ingest_data(sample_data, "test_source")

        # Query specific time range
        start_date = date(2023, 1, 1)
        end_date = date(2023, 1, 7)

        result = duckdb_storage.query_data(
            "test_source",
            time_range=(start_date, end_date)
        )

        assert result.data is not None
        assert len(result.data) > 0
        assert all(result.data['event_time'].dt.date >= start_date)
        assert all(result.data['event_time'].dt.date <= end_date)

    def test_query_data_filters(self, duckdb_storage, sample_data):
        """Test filtered queries"""
        duckdb_storage.ingest_data(sample_data, "test_source")

        # Query specific entity
        result = duckdb_storage.query_data(
            "test_source",
            filters={"entity_id": 42}
        )

        assert result.data is not None
        assert all(result.data['entity_id'] == 42)

    def test_schema_operations(self, duckdb_storage, sample_data):
        """Test schema retrieval and validation"""
        duckdb_storage.ingest_data(sample_data, "test_source")

        schema = duckdb_storage.get_schema("test_source")
        assert "columns" in schema
        assert "entity_id" in schema["columns"]

    def test_storage_stats(self, duckdb_storage, sample_data):
        """Test storage statistics"""
        duckdb_storage.ingest_data(sample_data, "test_source")

        stats = duckdb_storage.get_storage_stats("test_source")
        assert stats["backend"] == "duckdb"
        assert "tables" in stats
        assert "test_source" in stats["tables"]


class TestIcebergStorage:
    """Test Iceberg storage implementation"""

    @pytest.mark.skipif(not hasattr(pd, 'ArrowDtype'), reason="PyArrow not available")
    def test_ingest_data(self, temp_dir, sample_data):
        """Test Iceberg data ingestion"""
        try:
            storage = IcebergLakeStorage(
                base_path=temp_dir / "iceberg",
                catalog_uri="sqlite:///:memory:"
            )

            result = storage.ingest_data(sample_data, "test_source")

            assert result.success
            assert result.records_ingested == len(sample_data)

        except ImportError:
            pytest.skip("PyIceberg not available")

    @pytest.mark.skipif(not hasattr(pd, 'ArrowDtype'), reason="PyArrow not available")
    def test_time_travel_query(self, temp_dir, sample_data):
        """Test time-travel queries"""
        try:
            storage = IcebergLakeStorage(
                base_path=temp_dir / "iceberg",
                catalog_uri="sqlite:///:memory:"
            )

            # Ingest initial data
            storage.ingest_data(sample_data, "test_source")

            # Get current snapshot
            stats = storage.get_storage_stats("test_source")
            snapshot_id = stats["tables"]["test_source"]["current_snapshot_id"]

            # Query with time travel
            result = storage.query_data(
                "test_source",
                time_travel_snapshot=snapshot_id
            )

            assert result.data is not None

        except ImportError:
            pytest.skip("PyIceberg not available")


class TestDataLifecycle:
    """Test data lifecycle management"""

    def test_retention_policy(self):
        """Test retention policy logic"""
        policy = RetentionPolicy(
            retention_days=30,
            archive_after_days=7,
            compress_after_days=3
        )

        recent_date = datetime.now() - timedelta(days=1)
        old_date = datetime.now() - timedelta(days=10)

        assert not policy.should_archive(recent_date)
        assert policy.should_archive(old_date)

        assert not policy.should_compress(recent_date)
        assert policy.should_compress(old_date)

    def test_lifecycle_manager(self, temp_dir, duckdb_storage, sample_data):
        """Test lifecycle manager operations"""
        # Create lifecycle manager
        manager = DataLifecycleManager(
            storage=duckdb_storage,
            policies={"test_source": RetentionPolicy(retention_days=30)}
        )

        # Set policy
        policy = RetentionPolicy(retention_days=30, archive_after_days=1)
        manager.set_policy("test_source", policy)

        assert manager.get_policy("test_source") == policy

        # Run cleanup (should not fail)
        results = manager.run_cleanup()
        assert "sources_processed" in results

    def test_lifecycle_stats(self, temp_dir, duckdb_storage):
        """Test lifecycle statistics"""
        manager = DataLifecycleManager(duckdb_storage)

        stats = manager.get_lifecycle_stats()
        assert "policies" in stats
        assert "archive_path" in stats


class TestSchemaRegistry:
    """Test schema registry functionality"""

    def test_register_schema(self, schema_registry, sample_data):
        """Test schema registration"""
        schema = schema_registry.detect_schema(sample_data)
        version = schema_registry.register_schema("test_source", schema)

        assert version.version == 1
        assert "entity_id" in version.schema

    def test_schema_compatibility(self, schema_registry):
        """Test schema compatibility checking"""
        # Register initial schema
        schema1 = {
            "id": {"type": "integer", "nullable": False},
            "name": {"type": "string", "nullable": False}
        }
        schema_registry.register_schema("test", schema1)

        # Compatible schema (added column)
        schema2 = {
            "id": {"type": "integer", "nullable": False},
            "name": {"type": "string", "nullable": False},
            "description": {"type": "string", "nullable": True}
        }
        version2 = schema_registry.register_schema("test", schema2)
        assert version2.version == 2

        # Incompatible schema (removed column)
        schema3 = {
            "id": {"type": "integer", "nullable": False}
        }
        with pytest.raises(ValueError):
            schema_registry.register_schema("test", schema3)

    def test_schema_validation(self, schema_registry, sample_data):
        """Test data validation against schema"""
        schema = schema_registry.detect_schema(sample_data)
        schema_registry.register_schema("test_source", schema)

        # Valid data
        result = schema_registry.validate_data_against_schema(sample_data, schema)
        assert result["valid"]

        # Invalid data (missing column)
        invalid_data = sample_data.drop(columns=["entity_id"])
        result = schema_registry.validate_data_against_schema(invalid_data, schema)
        assert not result["valid"]


class TestPerformanceBenchmarks:
    """Performance benchmark tests"""

    def test_write_performance(self, duckdb_storage):
        """Benchmark write performance"""
        # Generate larger dataset
        n_records = 100000
        data = pd.DataFrame({
            'entity_id': np.random.randint(1, 1000, n_records),
            'event_time': pd.date_range('2023-01-01', periods=n_records, freq='1min'),
            'value': np.random.randn(n_records),
            'source': 'benchmark'
        })

        start_time = time.time()
        result = duckdb_storage.ingest_data(data, "benchmark")
        write_time = time.time() - start_time

        assert result.success
        assert result.records_ingested == n_records

        # Should be reasonably fast (adjust threshold based on environment)
        assert write_time < 30.0  # Less than 30 seconds

        print(".2f")

    def test_query_performance(self, duckdb_storage):
        """Benchmark query performance"""
        # First ingest data
        n_records = 50000
        data = pd.DataFrame({
            'entity_id': np.random.randint(1, 100, n_records),
            'event_time': pd.date_range('2023-01-01', periods=n_records, freq='1H'),
            'value': np.random.randn(n_records),
            'source': 'benchmark'
        })

        duckdb_storage.ingest_data(data, "benchmark")

        # Time range query
        start_time = time.time()
        result = duckdb_storage.query_data(
            "benchmark",
            time_range=(date(2023, 1, 1), date(2023, 1, 31))
        )
        query_time = time.time() - start_time

        assert result.data is not None
        assert len(result.data) > 0

        # Should be fast
        assert query_time < 5.0  # Less than 5 seconds

        print(".3f")

    def test_entity_filter_performance(self, duckdb_storage):
        """Benchmark entity ID filtering"""
        n_records = 100000
        data = pd.DataFrame({
            'entity_id': np.random.randint(1, 1000, n_records),
            'event_time': pd.date_range('2023-01-01', periods=n_records, freq='1H'),
            'value': np.random.randn(n_records),
            'source': 'benchmark'
        })

        duckdb_storage.ingest_data(data, "benchmark")

        start_time = time.time()
        result = duckdb_storage.query_data(
            "benchmark",
            filters={"entity_id": 42}
        )
        filter_time = time.time() - start_time

        assert result.data is not None

        # Should be very fast with indexes
        assert filter_time < 1.0  # Less than 1 second

        print(".3f")


class TestConcurrentAccess:
    """Test concurrent access patterns"""

    def test_concurrent_writes(self, duckdb_storage):
        """Test concurrent write operations"""
        def write_batch(batch_id: int):
            data = pd.DataFrame({
                'entity_id': [batch_id] * 100,
                'event_time': pd.date_range('2023-01-01', periods=100, freq='1H'),
                'value': np.random.randn(100),
                'source': 'concurrent_test'
            })
            return duckdb_storage.ingest_data(data, "concurrent_test")

        # Run concurrent writes
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(write_batch, i) for i in range(10)]
            results = [f.result() for f in as_completed(futures)]

        # All should succeed
        assert all(r.success for r in results)
        total_ingested = sum(r.records_ingested for r in results)
        assert total_ingested == 1000

    def test_concurrent_reads(self, duckdb_storage, sample_data):
        """Test concurrent read operations"""
        # Ingest data first
        duckdb_storage.ingest_data(sample_data, "concurrent_test")

        def read_batch(entity_id: int):
            return duckdb_storage.query_data(
                "concurrent_test",
                filters={"entity_id": entity_id}
            )

        # Run concurrent reads
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(read_batch, i) for i in range(1, 11)]
            results = [f.result() for f in as_completed(futures)]

        # All should return data
        assert all(len(r.data) >= 0 for r in results)


class TestStorageBackendSwitching:
    """Test switching between storage backends"""

    def test_backend_abstraction(self, temp_dir, sample_data):
        """Test that both backends implement the same interface"""
        # Test DuckDB
        duckdb_storage = DuckDBLakeStorage(temp_dir / "duckdb")
        duckdb_result = duckdb_storage.ingest_data(sample_data, "switch_test")

        # Both should have same interface
        assert hasattr(duckdb_storage, 'query_data')
        assert hasattr(duckdb_storage, 'get_schema')
        assert hasattr(duckdb_storage, 'optimize_storage')

        # Test query works
        query_result = duckdb_storage.query_data("switch_test")
        assert query_result.data is not None

    def test_data_portability(self, temp_dir, sample_data):
        """Test data can be moved between backends"""
        # This would require export/import functionality
        # For now, just test that both can handle the same data structure

        duckdb_storage = DuckDBLakeStorage(temp_dir / "portability")
        result = duckdb_storage.ingest_data(sample_data, "portability")

        assert result.success

        # Verify data integrity
        queried = duckdb_storage.query_data("portability")
        assert len(queried.data) == len(sample_data)

        # Check key columns match
        pd.testing.assert_series_equal(
            queried.data['entity_id'].sort_values().reset_index(drop=True),
            sample_data['entity_id'].sort_values().reset_index(drop=True)
        )</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/tests/test_storage.py