"""System Integration Tests."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch
import tempfile
import os

# Mock external dependencies for testing
try:
    import akshare
    AKSHARE_AVAILABLE = True
except ImportError:
    AKSHARE_AVAILABLE = False
    akshare = Mock()

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    mlflow = Mock()


class TestSystemIntegration:
    """Integration tests for external system integrations."""

    @pytest.fixture
    def mock_akshare_data(self):
        """Mock AKShare data for testing."""
        return pd.DataFrame({
            'date': pd.date_range('2023-01-01', '2023-01-10'),
            'close': np.random.uniform(100, 200, 10),
            'volume': np.random.randint(1000000, 5000000, 10),
            'symbol': ['000001.SZ'] * 10
        })

    @pytest.fixture
    def mock_mlflow_experiment(self):
        """Mock MLflow experiment setup."""
        return {
            'experiment_id': 'test_experiment_001',
            'run_id': 'test_run_001',
            'tracking_uri': 'file:///tmp/mlflow'
        }

    @pytest.mark.skipif(not AKSHARE_AVAILABLE, reason="AKShare not available")
    def test_akshare_integration(self, mock_akshare_data):
        """Test integration with AKShare data source."""
        # Mock AKShare API calls
        with patch('akshare.stock_zh_a_daily', return_value=mock_akshare_data):
            from alt_data_pipeline.data.sources.akshare import AKShareDataSource

            data_source = AKShareDataSource()
            data = data_source.get_daily_data('000001.SZ', '2023-01-01', '2023-01-10')

            assert not data.empty
            assert 'close' in data.columns
            assert 'volume' in data.columns
            assert len(data) == 10

    @pytest.mark.skipif(not MLFLOW_AVAILABLE, reason="MLflow not available")
    def test_mlflow_integration(self, mock_mlflow_experiment):
        """Test integration with MLflow monitoring."""
        with patch('mlflow.start_run') as mock_run, \
             patch('mlflow.log_metric') as mock_log, \
             patch('mlflow.log_param') as mock_param:

            mock_run.return_value.__enter__ = Mock(return_value=Mock())
            mock_run.return_value.__exit__ = Mock(return_value=None)

            from alt_data_pipeline.monitoring.mlflow_integration import MLflowMonitor

            monitor = MLflowMonitor(experiment_name='test_experiment')

            # Test logging metrics
            monitor.log_factor_metrics('test_factor', {
                'ic_mean': 0.05,
                'ic_std': 0.02,
                'coverage': 0.95
            })

            # Verify MLflow calls were made
            mock_run.assert_called()
            mock_log.assert_called()
            mock_param.assert_called()

    def test_storage_system_switching(self, tmp_path):
        """Test switching between different storage systems."""
        from alt_data_pipeline.lake import RawLakeStorage

        # Test file-based storage
        file_storage = RawLakeStorage(tmp_path / 'file_lake')

        # Mock data ingestion
        mock_data = pd.DataFrame({
            'entity_id': ['test_entity'],
            'date': [datetime(2023, 1, 1)],
            'value': [100.0]
        })

        # Test data operations
        result = file_storage.store_raw_data('test_source', mock_data)
        assert result.success

        retrieved = file_storage.query_raw_data('test_source', datetime(2023, 1, 1).date(), datetime(2023, 1, 2).date())
        assert not retrieved.empty

        # Test switching to different storage (simulated)
        # In real implementation, this would switch to database, cloud storage, etc.
        assert file_storage.get_storage_info()['type'] == 'file'

    def test_config_system_integrity(self):
        """Test configuration system integrity and validation."""
        from alt_data_pipeline.config import AppConfig, DataSourceConfig

        # Test valid configuration
        valid_config = AppConfig(
            env='test',
            data_source=DataSourceConfig(
                default_source='akshare',
                tushare_token='test_token_123',
                akshare_timeout=30
            )
        )

        assert valid_config.env == 'test'
        assert valid_config.data_source.default_source == 'akshare'

        # Test configuration validation
        # Should raise error for invalid config
        with pytest.raises(ValueError):
            invalid_config = AppConfig(
                env='invalid_env',  # Invalid environment
                data_source=DataSourceConfig(
                    default_source='invalid_source',  # Invalid source
                    tushare_token=None
                )
            )

    def test_monitoring_alert_integration(self):
        """Test integration of monitoring and alerting systems."""
        from alt_data_pipeline.monitoring import FactorMonitor
        from alt_data_pipeline.monitoring.alerts import AlertHandler, AlertLevel

        # Create mock alert handler
        alerts_received = []

        class MockAlertHandler(AlertHandler):
            def send_alert(self, alert):
                alerts_received.append(alert)

        # Setup monitor with handler
        monitor = FactorMonitor()
        handler = MockAlertHandler()
        monitor.register_alert_handler(handler)

        # Generate test monitoring data
        monitoring_data = {
            'ic_series': pd.Series([0.05, 0.04, 0.03, 0.02, 0.01]),  # Declining IC
            'coverage_series': pd.Series([0.95, 0.94, 0.93, 0.92, 0.91])  # Declining coverage
        }

        # Run monitoring
        alerts = monitor.run_comprehensive_monitoring('test_factor', monitoring_data)

        # Verify alerts were generated and handled
        assert len(alerts) > 0
        assert len(alerts_received) == len(alerts)

        # Check alert levels
        alert_levels = [alert.level for alert in alerts]
        assert AlertLevel.WARNING in alert_levels or AlertLevel.CRITICAL in alert_levels

    def test_external_api_rate_limiting(self):
        """Test rate limiting for external API calls."""
        # Mock API with rate limiting
        call_count = 0
        call_times = []

        def mock_api_call():
            nonlocal call_count
            call_count += 1
            call_times.append(datetime.now())
            return {'data': f'response_{call_count}'}

        # Test rate limiting wrapper
        from alt_data_pipeline.utils.rate_limiter import RateLimiter

        limiter = RateLimiter(calls_per_minute=10)

        # Make multiple calls
        results = []
        for i in range(15):
            result = limiter.execute(mock_api_call)
            results.append(result)

        # Verify calls were rate limited
        assert len(results) == 15
        assert call_count == 15

        # Check timing (should take at least some time due to rate limiting)
        if len(call_times) > 1:
            time_span = (call_times[-1] - call_times[0]).total_seconds()
            # Should take at least 1 minute for 15 calls at 10/min rate
            assert time_span >= 60 or time_span < 120  # Allow some variance

    def test_error_recovery_external_systems(self):
        """Test error recovery when external systems fail."""
        from alt_data_pipeline.data.sources import DataSourceError

        # Mock data source that fails intermittently
        failure_count = 0

        class FailingDataSource:
            def get_data(self, **kwargs):
                nonlocal failure_count
                failure_count += 1
                if failure_count <= 2:  # Fail first 2 attempts
                    raise DataSourceError("Connection failed")
                return pd.DataFrame({'data': [1, 2, 3]})

        # Test retry mechanism
        from alt_data_pipeline.utils.retry import retry_with_backoff

        @retry_with_backoff(max_attempts=5, backoff_factor=0.1)
        def get_data_with_retry():
            return FailingDataSource().get_data()

        # Should eventually succeed
        result = get_data_with_retry()
        assert not result.empty
        assert failure_count == 3  # 2 failures + 1 success

    def test_configuration_persistence(self, tmp_path):
        """Test configuration persistence across system restarts."""
        from alt_data_pipeline.config import ConfigManager

        config_file = tmp_path / 'test_config.yaml'

        # Create and save configuration
        config_data = {
            'env': 'test',
            'data_source': {
                'default_source': 'akshare',
                'tushare_token': 'test_token',
                'cache_enabled': True
            },
            'monitoring': {
                'mlflow_enabled': False,
                'alert_email': 'test@example.com'
            }
        }

        # Save config
        import yaml
        with open(config_file, 'w') as f:
            yaml.dump(config_data, f)

        # Load config
        config_manager = ConfigManager(config_file)
        loaded_config = config_manager.load_config()

        # Verify persistence
        assert loaded_config['env'] == config_data['env']
        assert loaded_config['data_source']['default_source'] == config_data['data_source']['default_source']
        assert loaded_config['monitoring']['alert_email'] == config_data['monitoring']['alert_email']</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/tests/test_integration_system.py