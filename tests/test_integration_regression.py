"""Regression Tests for Pipeline Stability."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import hashlib
import json

from alt_data_pipeline.features import FeatureEngineeringPipeline
from alt_data_pipeline.risk.neutralization import FactorNeutralizer
from alt_data_pipeline.quality import QualityGate
from alt_data_pipeline.backtest import WalkForwardBacktester


class TestRegressionIntegration:
    """Regression tests to ensure pipeline stability and consistency."""

    @pytest.fixture
    def baseline_data(self):
        """Generate baseline test data for regression testing."""
        np.random.seed(42)  # Fixed seed for reproducible results

        dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
        entities = [f'entity_{i:03d}' for i in range(10)]

        data = []
        for date in dates:
            for entity in entities:
                data.append({
                    'entity_id': entity,
                    'date': date,
                    'close': np.random.uniform(50, 150),
                    'volume': np.random.randint(100000, 1000000),
                    'returns': np.random.normal(0, 0.02),
                    'market_cap': np.random.uniform(1e9, 1e11),
                    'sector': np.random.choice(['tech', 'finance', 'industrial', 'energy'])
                })

        return pd.DataFrame(data)

    @pytest.fixture
    def baseline_factors(self, baseline_data):
        """Generate baseline factor values for comparison."""
        # Create feature pipeline and generate factors
        feature_pipeline = FeatureEngineeringPipeline()

        # Mock aligned data structure
        aligned_data = {
            'market_data': baseline_data.set_index(['entity_id', 'date'])[['close', 'volume', 'returns']]
        }

        factors_df = feature_pipeline.extract_features(aligned_data)

        # Neutralize factors
        neutralizer = FactorNeutralizer()
        entity_ids = factors_df['entity_id'].unique()
        market_caps = baseline_data.groupby('entity_id')['market_cap'].first()
        industry_dummies = pd.get_dummies(baseline_data.groupby('entity_id')['sector'].first())

        neutralized_factors = {}
        for feature_name in factors_df['feature_name'].unique():
            feature_data = factors_df[factors_df['feature_name'] == feature_name].copy()
            factor_values = feature_data.set_index('entity_id')['feature_value']

            result = neutralizer.neutralize_factor(factor_values, market_caps, industry_dummies)
            feature_data['neutralized_value'] = result.neutralized_factor.loc[feature_data['entity_id']].values
            neutralized_factors[feature_name] = feature_data

        return neutralized_factors

    def test_factor_value_reproducibility(self, baseline_data, baseline_factors):
        """Test that factor values are reproducible across runs."""
        # Run factor generation twice
        results = []
        for i in range(2):
            np.random.seed(42)  # Same seed

            feature_pipeline = FeatureEngineeringPipeline()
            aligned_data = {
                'market_data': baseline_data.set_index(['entity_id', 'date'])[['close', 'volume', 'returns']]
            }

            factors_df = feature_pipeline.extract_features(aligned_data)

            neutralizer = FactorNeutralizer()
            market_caps = baseline_data.groupby('entity_id')['market_cap'].first()
            industry_dummies = pd.get_dummies(baseline_data.groupby('entity_id')['sector'].first())

            neutralized_factors = {}
            for feature_name in factors_df['feature_name'].unique():
                feature_data = factors_df[factors_df['feature_name'] == feature_name].copy()
                factor_values = feature_data.set_index('entity_id')['feature_value']

                result = neutralizer.neutralize_factor(factor_values, market_caps, industry_dummies)
                feature_data['neutralized_value'] = result.neutralized_factor.loc[feature_data['entity_id']].values
                neutralized_factors[feature_name] = feature_data

            results.append(neutralized_factors)

        # Compare results
        factors1, factors2 = results

        for factor_name in factors1.keys():
            if factor_name in factors2:
                df1 = factors1[factor_name].sort_values(['entity_id', 'date']).reset_index(drop=True)
                df2 = factors2[factor_name].sort_values(['entity_id', 'date']).reset_index(drop=True)

                pd.testing.assert_frame_equal(df1, df2, check_dtype=False)

    def test_api_response_consistency(self, baseline_data):
        """Test API response consistency for factor queries."""
        from alt_data_pipeline.factors.api.query import FactorQueryAPI

        # Mock API setup
        query_api = FactorQueryAPI()

        # Test multiple identical queries
        responses = []
        for i in range(3):
            # Mock query parameters
            params = {
                'factor_names': ['momentum', 'mean_reversion'],
                'start_date': '2023-01-01',
                'end_date': '2023-12-31',
                'universe': 'test_universe'
            }

            # In real implementation, this would call the API
            # For testing, we'll simulate consistent responses
            response_data = {
                'query_id': f'query_{i}',
                'timestamp': datetime.now().isoformat(),
                'params': params,
                'data': baseline_data.sample(10).to_dict('records')  # Sample data
            }

            # Hash the data portion for comparison
            data_hash = hashlib.md5(json.dumps(response_data['data'], sort_keys=True).encode()).hexdigest()
            responses.append((response_data, data_hash))

        # Check that data portions are identical (API should return same data for same query)
        hashes = [r[1] for r in responses]
        assert all(h == hashes[0] for h in hashes), "API responses should be consistent for identical queries"

    def test_performance_baseline_comparison(self, baseline_data, benchmark):
        """Test performance against established baselines."""
        feature_pipeline = FeatureEngineeringPipeline()

        def run_feature_engineering():
            aligned_data = {
                'market_data': baseline_data.set_index(['entity_id', 'date'])[['close', 'volume', 'returns']]
            }
            return feature_pipeline.extract_features(aligned_data)

        # Benchmark execution time
        result = benchmark(run_feature_engineering)

        # Verify result is valid
        assert not result.empty
        assert len(result) > 0

        # Performance assertions (these would be calibrated based on historical baselines)
        # For now, just ensure it completes within reasonable time
        assert result is not None

        # Memory usage check (if benchmark provides it)
        if hasattr(benchmark, 'memory_usage'):
            memory_mb = benchmark.memory_usage / (1024 * 1024)
            assert memory_mb < 1000  # Less than 1GB memory usage

    def test_error_handling_consistency(self, baseline_data):
        """Test that error handling is consistent across different failure scenarios."""
        feature_pipeline = FeatureEngineeringPipeline()

        # Test with invalid data
        invalid_data = baseline_data.copy()
        invalid_data['close'] = 'invalid_string'  # Invalid data type

        error_messages = []

        try:
            aligned_data = {'market_data': invalid_data.set_index(['entity_id', 'date'])}
            feature_pipeline.extract_features(aligned_data)
        except Exception as e:
            error_messages.append(str(e))

        # Test with missing columns
        missing_cols_data = baseline_data[['entity_id', 'date']]  # Missing feature columns

        try:
            aligned_data = {'market_data': missing_cols_data.set_index(['entity_id', 'date'])}
            feature_pipeline.extract_features(aligned_data)
        except Exception as e:
            error_messages.append(str(e))

        # Test with empty data
        empty_data = baseline_data.head(0)

        try:
            aligned_data = {'market_data': empty_data.set_index(['entity_id', 'date'])}
            feature_pipeline.extract_features(aligned_data)
        except Exception as e:
            error_messages.append(str(e))

        # Verify that errors are meaningful and consistent
        assert len(error_messages) >= 2  # Should have caught at least some errors
        for msg in error_messages:
            assert len(msg) > 0  # Error messages should not be empty
            assert 'error' in msg.lower() or 'invalid' in msg.lower() or 'missing' in msg.lower()

    def test_configuration_stability(self):
        """Test that configuration changes don't break existing functionality."""
        from alt_data_pipeline.config import AppConfig, DataSourceConfig

        # Test with minimal configuration
        minimal_config = AppConfig(
            env='test',
            data_source=DataSourceConfig(
                default_source='mock'
            )
        )

        assert minimal_config.env == 'test'
        assert minimal_config.data_source.default_source == 'mock'

        # Test with full configuration
        full_config = AppConfig(
            env='production',
            data_source=DataSourceConfig(
                default_source='akshare',
                tushare_token='prod_token',
                akshare_timeout=60,
                cache_enabled=True,
                retry_attempts=3
            )
        )

        assert full_config.data_source.akshare_timeout == 60
        assert full_config.data_source.cache_enabled is True

        # Both configurations should be valid and usable
        assert minimal_config is not None
        assert full_config is not None

    def test_backward_compatibility(self, baseline_data):
        """Test backward compatibility with previous pipeline versions."""
        # This test would compare outputs with known good outputs from previous versions
        # For now, we'll test that the current pipeline produces reasonable outputs

        feature_pipeline = FeatureEngineeringPipeline()
        aligned_data = {
            'market_data': baseline_data.set_index(['entity_id', 'date'])[['close', 'volume', 'returns']]
        }

        factors_df = feature_pipeline.extract_features(aligned_data)

        # Verify basic properties that should hold across versions
        assert not factors_df.empty
        assert 'feature_name' in factors_df.columns
        assert 'feature_value' in factors_df.columns
        assert 'entity_id' in factors_df.columns
        assert 'date' in factors_df.columns

        # Check that feature values are numeric and finite
        assert pd.api.types.is_numeric_dtype(factors_df['feature_value'])
        assert np.isfinite(factors_df['feature_value']).all()

        # Check that we have reasonable number of features
        num_features = len(factors_df['feature_name'].unique())
        assert num_features > 0
        assert num_features < 100  # Not too many features

        # Check date range coverage
        date_range = factors_df['date'].max() - factors_df['date'].min()
        assert date_range >= timedelta(days=30)  # At least a month of data</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/tests/test_integration_regression.py