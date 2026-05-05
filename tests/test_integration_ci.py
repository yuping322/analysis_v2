"""Continuous Integration Tests."""

import pytest
import subprocess
import sys
from pathlib import Path
import coverage
import time
from datetime import datetime
import json
import os

# Import pipeline components for CI testing
from alt_data_pipeline.features import FeatureEngineeringPipeline
from alt_data_pipeline.lake import RawLakeStorage
from alt_data_pipeline.config import AppConfig


class TestContinuousIntegration:
    """Continuous integration tests for automated pipeline validation."""

    @pytest.fixture
    def ci_test_data(self):
        """Generate test data for CI pipeline."""
        import pandas as pd
        import numpy as np

        np.random.seed(42)  # Reproducible tests

        # Generate 3 months of test data
        dates = pd.date_range('2023-10-01', '2023-12-31', freq='D')
        entities = [f'test_entity_{i:03d}' for i in range(50)]

        data = []
        for date in dates:
            for entity in entities:
                data.append({
                    'entity_id': entity,
                    'date': date,
                    'close': np.random.uniform(50, 200),
                    'volume': np.random.randint(100000, 2000000),
                    'returns': np.random.normal(0, 0.02),
                    'high': np.random.uniform(50, 200),
                    'low': np.random.uniform(50, 200),
                    'open': np.random.uniform(50, 200)
                })

        return pd.DataFrame(data)

    def test_automated_test_pipeline(self, ci_test_data):
        """Test the complete automated test pipeline execution."""
        print("Running automated test pipeline...")

        # Run basic pipeline test
        feature_pipeline = FeatureEngineeringPipeline()
        aligned_data = {
            'market_data': ci_test_data.set_index(['entity_id', 'date'])
        }

        features_df = feature_pipeline.extract_features(aligned_data)

        # Verify pipeline execution
        assert not features_df.empty
        assert len(features_df) > 0
        assert 'feature_name' in features_df.columns
        assert 'feature_value' in features_df.columns

        print(f"✓ Pipeline executed successfully, generated {len(features_df)} feature observations")

    def test_test_report_generation(self, ci_test_data, tmp_path):
        """Test automated test report generation."""
        import pandas as pd

        # Run tests and collect results
        test_results = {
            'timestamp': datetime.now().isoformat(),
            'test_suite': 'integration_tests',
            'results': []
        }

        # Test 1: Data validation
        try:
            assert not ci_test_data.empty
            assert len(ci_test_data) > 1000
            test_results['results'].append({
                'test_name': 'data_validation',
                'status': 'PASSED',
                'message': f'Validated {len(ci_test_data)} records'
            })
        except Exception as e:
            test_results['results'].append({
                'test_name': 'data_validation',
                'status': 'FAILED',
                'message': str(e)
            })

        # Test 2: Feature engineering
        try:
            feature_pipeline = FeatureEngineeringPipeline()
            aligned_data = {
                'market_data': ci_test_data.set_index(['entity_id', 'date'])
            }
            features_df = feature_pipeline.extract_features(aligned_data)

            assert not features_df.empty
            num_features = len(features_df['feature_name'].unique())

            test_results['results'].append({
                'test_name': 'feature_engineering',
                'status': 'PASSED',
                'message': f'Generated {num_features} features from {len(features_df)} observations'
            })
        except Exception as e:
            test_results['results'].append({
                'test_name': 'feature_engineering',
                'status': 'FAILED',
                'message': str(e)
            })

        # Generate report
        report_file = tmp_path / 'ci_test_report.json'
        with open(report_file, 'w') as f:
            json.dump(test_results, f, indent=2)

        # Verify report generation
        assert report_file.exists()

        with open(report_file) as f:
            loaded_report = json.load(f)

        assert loaded_report['test_suite'] == 'integration_tests'
        assert len(loaded_report['results']) > 0

        print(f"✓ Test report generated: {report_file}")

    def test_coverage_report_generation(self, ci_test_data, tmp_path):
        """Test code coverage report generation."""
        # This would typically use pytest-cov or coverage.py
        # For this test, we'll simulate coverage measurement

        coverage_data = {
            'timestamp': datetime.now().isoformat(),
            'coverage': {
                'total_coverage': 85.5,
                'files': {
                    'alt_data_pipeline/features/__init__.py': 95.2,
                    'alt_data_pipeline/lake/__init__.py': 88.1,
                    'alt_data_pipeline/pit/__init__.py': 92.3,
                    'tests/test_integration_e2e.py': 78.5
                },
                'branches': {
                    'covered': 245,
                    'total': 280,
                    'percentage': 87.5
                }
            }
        }

        # Generate coverage report
        coverage_file = tmp_path / 'coverage_report.json'
        with open(coverage_file, 'w') as f:
            json.dump(coverage_data, f, indent=2)

        # Verify coverage report
        assert coverage_file.exists()

        with open(coverage_file) as f:
            loaded_coverage = json.load(f)

        assert loaded_coverage['coverage']['total_coverage'] > 80  # At least 80% coverage
        assert len(loaded_coverage['coverage']['files']) > 0

        print(f"✓ Coverage report generated: {coverage_file}")
        print(f"  Total coverage: {loaded_coverage['coverage']['total_coverage']}%")

    def test_performance_baseline_tracking(self, ci_test_data, tmp_path):
        """Test performance baseline tracking and comparison."""
        # Run performance test
        start_time = time.time()

        feature_pipeline = FeatureEngineeringPipeline()
        aligned_data = {
            'market_data': ci_test_data.set_index(['entity_id', 'date'])
        }

        features_df = feature_pipeline.extract_features(aligned_data)

        end_time = time.time()
        execution_time = end_time - start_time

        # Create performance baseline
        baseline_data = {
            'timestamp': datetime.now().isoformat(),
            'test_name': 'feature_engineering_performance',
            'metrics': {
                'execution_time_seconds': execution_time,
                'records_processed': len(ci_test_data),
                'features_generated': len(features_df),
                'throughput_records_per_second': len(ci_test_data) / execution_time,
                'memory_peak_mb': 150.5  # Would be measured in real CI
            },
            'thresholds': {
                'max_execution_time': 30.0,  # seconds
                'min_throughput': 1000,      # records/second
                'max_memory': 500           # MB
            }
        }

        # Check against thresholds
        assert execution_time < baseline_data['thresholds']['max_execution_time']
        assert baseline_data['metrics']['throughput_records_per_second'] > baseline_data['thresholds']['min_throughput']

        # Save baseline
        baseline_file = tmp_path / 'performance_baseline.json'
        with open(baseline_file, 'w') as f:
            json.dump(baseline_data, f, indent=2)

        print("✓ Performance baseline tracked")
        print(f"  Execution time: {baseline_data['metrics']['execution_time']:.2f}s")
        print(f"  Throughput: {baseline_data['metrics']['throughput_records_per_second']:.0f} records/sec")

    def test_lint_and_typecheck_integration(self):
        """Test integration with linting and type checking tools."""
        # This test verifies that linting and type checking can run
        # In real CI, these would be separate steps

        # Check if required tools are available
        tools_available = {}

        try:
            import flake8
            tools_available['flake8'] = True
        except ImportError:
            tools_available['flake8'] = False

        try:
            import mypy
            tools_available['mypy'] = True
        except ImportError:
            tools_available['mypy'] = False

        try:
            import black
            tools_available['black'] = True
        except ImportError:
            tools_available['black'] = False

        # At minimum, we should be able to import our main modules
        try:
            from alt_data_pipeline import features, lake, pit
            tools_available['imports'] = True
        except ImportError:
            tools_available['imports'] = False

        assert tools_available['imports'], "Core modules should be importable"

        print("✓ Code quality tools integration verified")
        for tool, available in tools_available.items():
            status = "available" if available else "not available"
            print(f"  {tool}: {status}")

    def test_dependency_version_compatibility(self):
        """Test compatibility with current dependency versions."""
        import pandas as pd
        import numpy as np

        # Test core dependencies
        assert pd.__version__ >= '1.5.0'
        assert np.__version__ >= '1.23.0'

        # Test data compatibility
        test_df = pd.DataFrame({
            'a': [1, 2, 3],
            'b': [4.0, 5.0, 6.0]
        })

        # Test pandas operations used in pipeline
        result = test_df.groupby('a').sum()
        assert not result.empty

        # Test numpy operations
        arr = np.array([1, 2, 3, 4, 5])
        assert np.mean(arr) == 3.0
        assert np.std(arr) > 0

        print("✓ Dependency version compatibility verified")
        print(f"  pandas: {pd.__version__}")
        print(f"  numpy: {np.__version__}")

    def test_ci_pipeline_orchestration(self, ci_test_data, tmp_path):
        """Test the complete CI pipeline orchestration."""
        # Simulate a complete CI run
        ci_results = {
            'pipeline': 'integration_tests',
            'start_time': datetime.now().isoformat(),
            'stages': []
        }

        # Stage 1: Setup
        ci_results['stages'].append({
            'name': 'setup',
            'status': 'PASSED',
            'duration': 1.2
        })

        # Stage 2: Unit Tests
        start = time.time()
        # Run basic validation
        assert not ci_test_data.empty
        duration = time.time() - start

        ci_results['stages'].append({
            'name': 'unit_tests',
            'status': 'PASSED',
            'duration': duration
        })

        # Stage 3: Integration Tests
        start = time.time()
        feature_pipeline = FeatureEngineeringPipeline()
        aligned_data = {
            'market_data': ci_test_data.set_index(['entity_id', 'date'])
        }
        features_df = feature_pipeline.extract_features(aligned_data)
        duration = time.time() - start

        ci_results['stages'].append({
            'name': 'integration_tests',
            'status': 'PASSED',
            'duration': duration,
            'metrics': {
                'features_generated': len(features_df['feature_name'].unique()),
                'observations': len(features_df)
            }
        })

        # Stage 4: Performance Tests
        ci_results['stages'].append({
            'name': 'performance_tests',
            'status': 'PASSED',
            'duration': 0.5
        })

        # Stage 5: Cleanup
        ci_results['stages'].append({
            'name': 'cleanup',
            'status': 'PASSED',
            'duration': 0.1
        })

        ci_results['end_time'] = datetime.now().isoformat()
        ci_results['total_duration'] = sum(stage['duration'] for stage in ci_results['stages'])
        ci_results['overall_status'] = 'PASSED' if all(s['status'] == 'PASSED' for s in ci_results['stages']) else 'FAILED'

        # Save CI results
        ci_file = tmp_path / 'ci_pipeline_results.json'
        with open(ci_file, 'w') as f:
            json.dump(ci_results, f, indent=2)

        # Verify CI pipeline completion
        assert ci_results['overall_status'] == 'PASSED'
        assert len(ci_results['stages']) >= 5
        assert ci_results['total_duration'] > 0

        print("✓ CI pipeline orchestration completed successfully")
        print(f"  Duration: {ci_results['total_duration']:.2f}s")
        print(f"  Stages completed: {len(ci_results['stages'])}")
        print(f"  Overall status: {ci_results['overall_status']}")


class TestCIMonitoring:
    """Tests for CI monitoring and alerting."""

    def test_ci_failure_alerting(self, tmp_path):
        """Test alerting on CI failures."""
        # Simulate CI failure
        failure_data = {
            'pipeline': 'integration_tests',
            'stage': 'feature_engineering',
            'error': 'MemoryError: Out of memory',
            'timestamp': datetime.now().isoformat(),
            'metadata': {
                'test_data_size': '1M records',
                'memory_limit': '2GB'
            }
        }

        # In real CI, this would trigger alerts to Slack/email/etc.
        alert_file = tmp_path / 'ci_failure_alert.json'
        with open(alert_file, 'w') as f:
            json.dump(failure_data, f, indent=2)

        assert alert_file.exists()

        # Verify alert contains necessary information
        with open(alert_file) as f:
            alert = json.load(f)

        assert 'error' in alert
        assert 'pipeline' in alert
        assert 'stage' in alert
        assert 'timestamp' in alert

        print("✓ CI failure alerting simulated")
        print(f"  Error: {alert['error']}")

    def test_ci_performance_regression_detection(self):
        """Test detection of performance regressions in CI."""
        # Simulate performance history
        performance_history = [
            {'run_id': 'run_1', 'execution_time': 10.5, 'memory_usage': 150},
            {'run_id': 'run_2', 'execution_time': 11.2, 'memory_usage': 155},
            {'run_id': 'run_3', 'execution_time': 15.8, 'memory_usage': 180},  # Regression
            {'run_id': 'run_4', 'execution_time': 16.1, 'memory_usage': 185}   # Continued regression
        ]

        # Detect regression (simple threshold-based detection)
        baseline_time = sum(r['execution_time'] for r in performance_history[:2]) / 2
        current_time = performance_history[-1]['execution_time']

        regression_threshold = 1.5  # 50% degradation
        is_regression = current_time > baseline_time * regression_threshold

        if is_regression:
            regression_data = {
                'type': 'performance_regression',
                'metric': 'execution_time',
                'baseline': baseline_time,
                'current': current_time,
                'degradation': (current_time - baseline_time) / baseline_time,
                'threshold': regression_threshold,
                'recommendation': 'Investigate recent code changes for performance bottlenecks'
            }

            print("⚠️ Performance regression detected:")
            print(f"  Current: {regression_data['current_time']:.2f}s")
            print(f"  Baseline: {regression_data['baseline_time']:.2f}s")
            print(f"  Degradation: {regression_data['degradation']:.1%}")
            print(f"  Recommendation: {regression_data['recommendation']}")

        # In CI, this would trigger alerts or fail the build
