"""Load and Stress Testing for Pipeline Scalability."""

import pytest
import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import psutil
import os

from alt_data_pipeline.features import FeatureEngineeringPipeline
from alt_data_pipeline.lake import RawLakeStorage
from alt_data_pipeline.pit import PITCorrector
from alt_data_pipeline.alignment import FrequencyAlignmentPipeline


class TestLoadStressIntegration:
    """Load and stress tests for pipeline performance under various conditions."""

    @pytest.fixture
    def large_dataset(self):
        """Generate large dataset for performance testing."""
        np.random.seed(42)

        # Generate 2 years of daily data for 1000 entities
        dates = pd.date_range('2022-01-01', '2023-12-31', freq='D')
        entities = [f'entity_{i:04d}' for i in range(1000)]

        print(f"Generating large dataset: {len(dates)} dates × {len(entities)} entities = {len(dates) * len(entities)} records")

        data = []
        for i, date in enumerate(dates):
            for entity in entities:
                data.append({
                    'entity_id': entity,
                    'date': date,
                    'close': np.random.uniform(10, 1000),
                    'volume': np.random.randint(1000, 10000000),
                    'returns': np.random.normal(0, 0.03),
                    'high': np.random.uniform(10, 1000),
                    'low': np.random.uniform(10, 1000),
                    'open': np.random.uniform(10, 1000)
                })

            # Progress indicator for large data generation
            if i % 100 == 0:
                print(f"Generated {i}/{len(dates)} dates...")

        return pd.DataFrame(data)

    @pytest.fixture
    def massive_dataset(self):
        """Generate massive dataset for extreme stress testing."""
        np.random.seed(42)

        # Generate 5 years of data for 5000 entities
        dates = pd.date_range('2019-01-01', '2023-12-31', freq='D')
        entities = [f'entity_{i:04d}' for i in range(5000)]

        print(f"Generating massive dataset: {len(dates)} dates × {len(entities)} entities")

        # Use more memory-efficient generation
        data = {
            'entity_id': [],
            'date': [],
            'close': [],
            'volume': [],
            'returns': []
        }

        for date in dates:
            data['entity_id'].extend(entities)
            data['date'].extend([date] * len(entities))
            data['close'].extend(np.random.uniform(10, 1000, len(entities)))
            data['volume'].extend(np.random.randint(1000, 10000000, len(entities)))
            data['returns'].extend(np.random.normal(0, 0.03, len(entities)))

        return pd.DataFrame(data)

    def test_large_dataset_processing(self, large_dataset):
        """Test processing of large datasets."""
        print(f"Testing large dataset with {len(large_dataset)} records")

        start_time = time.time()
        memory_before = psutil.Process().memory_info().rss / 1024 / 1024  # MB

        try:
            # Test feature engineering on large dataset
            feature_pipeline = FeatureEngineeringPipeline()

            # Process in chunks to avoid memory issues
            chunk_size = 100000
            all_features = []

            for i in range(0, len(large_dataset), chunk_size):
                chunk = large_dataset.iloc[i:i+chunk_size]
                aligned_data = {
                    'market_data': chunk.set_index(['entity_id', 'date'])
                }

                chunk_features = feature_pipeline.extract_features(aligned_data)
                all_features.append(chunk_features)

                print(f"Processed chunk {i//chunk_size + 1}/{(len(large_dataset)-1)//chunk_size + 1}")

            features_df = pd.concat(all_features, ignore_index=True)

            end_time = time.time()
            memory_after = psutil.Process().memory_info().rss / 1024 / 1024

            processing_time = end_time - start_time
            memory_used = memory_after - memory_before

            print(f"Large dataset processing completed in {processing_time:.2f}s")
            print(f"Memory usage: {memory_used:.2f} MB")
            print(f"Generated {len(features_df)} feature observations")

            # Performance assertions
            assert processing_time < 300  # Should complete within 5 minutes
            assert memory_used < 2000  # Should use less than 2GB additional memory
            assert not features_df.empty
            assert len(features_df) > 0

        except MemoryError:
            pytest.skip("Insufficient memory for large dataset test")
        except Exception as e:
            print(f"Large dataset test failed: {e}")
            raise

    def test_concurrent_user_access(self, large_dataset):
        """Test concurrent access by multiple users."""
        num_users = 10
        results = []

        def simulate_user_pipeline(user_id):
            """Simulate a single user's pipeline execution."""
            try:
                # Each user gets a subset of data
                user_data = large_dataset.sample(frac=0.1, random_state=user_id)

                feature_pipeline = FeatureEngineeringPipeline()
                aligned_data = {
                    'market_data': user_data.set_index(['entity_id', 'date'])
                }

                features = feature_pipeline.extract_features(aligned_data)
                return {
                    'user_id': user_id,
                    'success': True,
                    'records_processed': len(user_data),
                    'features_generated': len(features)
                }
            except Exception as e:
                return {
                    'user_id': user_id,
                    'success': False,
                    'error': str(e)
                }

        # Run concurrent users
        with ThreadPoolExecutor(max_workers=num_users) as executor:
            futures = [executor.submit(simulate_user_pipeline, i) for i in range(num_users)]

            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"User {result['user_id']}: {'SUCCESS' if result['success'] else 'FAILED'}")

        # Verify results
        successful_users = sum(1 for r in results if r['success'])
        success_rate = successful_users / num_users

        print(f"Concurrent access test: {successful_users}/{num_users} users succeeded ({success_rate:.1%})")

        assert success_rate >= 0.8  # At least 80% success rate
        assert all(r['records_processed'] > 0 for r in results if r['success'])

    def test_system_resource_pressure(self, large_dataset):
        """Test system resource usage under load."""
        import resource

        # Monitor system resources
        initial_memory = psutil.virtual_memory().available / 1024 / 1024  # MB
        initial_cpu = psutil.cpu_percent(interval=None)

        print(f"Initial memory available: {initial_memory:.0f} MB")

        try:
            # Run intensive processing
            feature_pipeline = FeatureEngineeringPipeline()

            # Process data in multiple batches
            batch_size = 50000
            batches = []

            for i in range(0, min(len(large_dataset), 200000), batch_size):  # Limit for testing
                batch = large_dataset.iloc[i:i+batch_size]
                aligned_data = {
                    'market_data': batch.set_index(['entity_id', 'date'])
                }

                features = feature_pipeline.extract_features(aligned_data)
                batches.append(features)

                # Check memory usage periodically
                current_memory = psutil.virtual_memory().available / 1024 / 1024
                memory_used = initial_memory - current_memory

                if memory_used > 1000:  # If using more than 1GB
                    print(f"High memory usage detected: {memory_used:.0f} MB used")
                    break

            # Combine results
            all_features = pd.concat(batches, ignore_index=True) if batches else pd.DataFrame()

            # Final resource check
            final_memory = psutil.virtual_memory().available / 1024 / 1024
            final_cpu = psutil.cpu_percent(interval=None)

            memory_used = initial_memory - final_memory
            cpu_used = final_cpu - initial_cpu

            print(f"Resource usage - Memory: {memory_used:.0f} MB, CPU: {cpu_used:.1f}%")
            print(f"Processed {len(all_features) if not all_features.empty else 0} feature observations")

            # Resource assertions
            assert memory_used < 2000  # Less than 2GB memory usage
            assert not all_features.empty
            assert len(all_features) > 0

        except MemoryError:
            pytest.skip("Memory limit exceeded during resource pressure test")

    def test_network_fault_tolerance(self):
        """Test tolerance to network faults and connection issues."""
        from unittest.mock import patch, Mock

        # Mock network failures
        network_errors = [
            ConnectionError("Network unreachable"),
            TimeoutError("Connection timeout"),
            OSError("DNS resolution failed")
        ]

        error_count = 0

        def failing_network_call():
            nonlocal error_count
            if error_count < len(network_errors):
                error = network_errors[error_count]
                error_count += 1
                raise error
            return {'data': 'success'}

        # Test retry mechanism
        from alt_data_pipeline.utils.retry import retry_with_backoff

        @retry_with_backoff(max_attempts=5, backoff_factor=0.1, max_delay=1.0)
        def resilient_network_call():
            return failing_network_call()

        # Should eventually succeed despite network failures
        result = resilient_network_call()

        assert result['data'] == 'success'
        assert error_count == len(network_errors)  # Should have failed all initial attempts

    def test_data_pipeline_resilience(self, large_dataset):
        """Test pipeline resilience under various stress conditions."""
        # Test with corrupted data segments
        corrupted_data = large_dataset.copy()

        # Introduce corruption in random segments
        corruption_indices = np.random.choice(len(corrupted_data), size=int(len(corrupted_data) * 0.05), replace=False)
        corrupted_data.loc[corruption_indices, 'close'] = np.nan
        corrupted_data.loc[corruption_indices, 'volume'] = 'invalid'

        print(f"Introduced corruption in {len(corruption_indices)} records")

        try:
            feature_pipeline = FeatureEngineeringPipeline()

            # Process corrupted data
            aligned_data = {
                'market_data': corrupted_data.set_index(['entity_id', 'date'])
            }

            features = feature_pipeline.extract_features(aligned_data)

            # Should still produce results despite corruption
            assert not features.empty
            assert len(features) > 0

            # Check data quality after processing
            valid_features = features.dropna()
            validity_ratio = len(valid_features) / len(features)

            print(f"Feature validity ratio: {validity_ratio:.2%}")
            assert validity_ratio > 0.8  # At least 80% valid features despite corruption

        except Exception as e:
            # Pipeline should handle corruption gracefully
            print(f"Pipeline handled corruption with error: {e}")
            # If it fails, the error should be informative
            assert 'corrupt' in str(e).lower() or 'invalid' in str(e).lower()

    def test_memory_efficiency_scaling(self):
        """Test memory efficiency as data size scales."""
        sizes = [1000, 10000, 50000]  # Increasing data sizes
        memory_usage = []

        for size in sizes:
            # Generate test data of varying sizes
            dates = pd.date_range('2023-01-01', periods=min(size // 10, 365), freq='D')
            entities = [f'entity_{i:03d}' for i in range(min(size // len(dates), 100))]

            data = []
            for date in dates:
                for entity in entities:
                    data.append({
                        'entity_id': entity,
                        'date': date,
                        'close': np.random.uniform(100, 200),
                        'volume': np.random.randint(100000, 1000000)
                    })

            test_data = pd.DataFrame(data)

            # Measure memory usage during processing
            memory_before = psutil.Process().memory_info().rss / 1024 / 1024

            feature_pipeline = FeatureEngineeringPipeline()
            aligned_data = {
                'market_data': test_data.set_index(['entity_id', 'date'])
            }

            features = feature_pipeline.extract_features(aligned_data)

            memory_after = psutil.Process().memory_info().rss / 1024 / 1024
            memory_used = memory_after - memory_before

            memory_usage.append(memory_used)
            print(f"Size {size}: {memory_used:.2f} MB memory used")

            assert not features.empty

        # Check memory scaling (should not grow exponentially)
        scaling_ratios = [memory_usage[i] / memory_usage[i-1] for i in range(1, len(memory_usage))]
        avg_scaling = sum(scaling_ratios) / len(scaling_ratios)

        print(f"Average memory scaling ratio: {avg_scaling:.2f}")
        assert avg_scaling < 10  # Memory should not scale worse than linearly (allowing some overhead)</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/tests/test_integration_load_stress.py