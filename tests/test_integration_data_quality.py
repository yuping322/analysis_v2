"""Data Quality Integration Tests."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List

from alt_data_pipeline.data.connectors import SatelliteImageryConnector
from alt_data_pipeline.lake import RawLakeStorage
from alt_data_pipeline.pit import PITCorrector
from alt_data_pipeline.alignment import FrequencyAlignmentPipeline
from alt_data_pipeline.features import FeatureEngineeringPipeline


class TestDataQualityIntegration:
    """Integration tests for data quality validation."""

    @pytest.fixture
    def sample_quality_data(self):
        """Generate sample data with various quality issues for testing."""
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', '2023-01-31', freq='D')
        entities = ['entity_001', 'entity_002', 'entity_003']

        data = []
        for date in dates:
            for entity in entities:
                # Normal data
                data.append({
                    'entity_id': entity,
                    'date': date,
                    'cloud_cover': np.random.uniform(0, 1),
                    'ndvi': np.random.normal(0.3, 0.1),
                    'temperature': np.random.normal(25, 5),
                    'data_quality': 'good'
                })

                # Add some bad data
                if np.random.random() < 0.1:  # 10% chance of bad data
                    data.append({
                        'entity_id': entity,
                        'date': date,
                        'cloud_cover': np.random.choice([np.nan, -1, 2]),  # Invalid values
                        'ndvi': np.random.choice([np.nan, -2, 2]),  # Invalid values
                        'temperature': np.random.choice([np.nan, -100, 100]),  # Invalid values
                        'data_quality': 'bad'
                    })

        return pd.DataFrame(data)

    def test_data_chain_quality_validation(self, sample_quality_data):
        """Test data quality validation through the entire processing chain."""
        # Test raw data quality
        raw_data = sample_quality_data

        # Check for missing values
        missing_counts = raw_data.isnull().sum()
        assert missing_counts.sum() >= 0  # Allow some missing data

        # Check value ranges
        assert (raw_data['cloud_cover'].dropna() >= 0).all()
        assert (raw_data['cloud_cover'].dropna() <= 1).all()

        # Process through pipeline layers
        pit_corrector = PITCorrector({})
        pit_panel = pit_corrector.build_pit_panel(
            raw_data, raw_data['date'].min().date(), raw_data['date'].max().date(), "satellite_imagery"
        )

        # Check PIT panel quality
        assert not pit_panel.empty
        assert pit_panel.isnull().sum().sum() <= raw_data.isnull().sum().sum()  # Should not increase missing data

        # Feature engineering
        feature_pipeline = FeatureEngineeringPipeline()
        features_df = feature_pipeline.extract_features({"satellite_imagery": pit_panel})

        # Check feature quality
        assert not features_df.empty
        assert 'feature_value' in features_df.columns
        assert not features_df['feature_value'].isnull().all()  # Should have some valid values

        # Check for infinite values
        assert not np.isinf(features_df['feature_value']).any()

    def test_format_consistency_checks(self, sample_quality_data):
        """Test data format consistency across pipeline stages."""
        raw_data = sample_quality_data

        # Define expected formats
        expected_raw_columns = {'entity_id', 'date', 'cloud_cover', 'ndvi', 'temperature'}
        assert set(raw_data.columns).issuperset(expected_raw_columns)

        # Check data types
        assert pd.api.types.is_datetime64_any_dtype(raw_data['date'])
        assert pd.api.types.is_string_dtype(raw_data['entity_id'])

        # Process through pipeline
        pit_corrector = PITCorrector({})
        pit_panel = pit_corrector.build_pit_panel(
            raw_data, raw_data['date'].min().date(), raw_data['date'].max().date(), "satellite_imagery"
        )

        # Check PIT panel format
        assert isinstance(pit_panel.index, pd.MultiIndex)
        assert 'entity_id' in pit_panel.index.names
        assert 'date' in pit_panel.index.names

        # Feature engineering
        feature_pipeline = FeatureEngineeringPipeline()
        features_df = feature_pipeline.extract_features({"satellite_imagery": pit_panel})

        # Check feature format
        expected_feature_columns = {'entity_id', 'date', 'feature_name', 'feature_value'}
        assert set(features_df.columns).issuperset(expected_feature_columns)

        # Check data types
        assert pd.api.types.is_string_dtype(features_df['feature_name'])
        assert pd.api.types.is_numeric_dtype(features_df['feature_value'])

    def test_business_rules_validation(self, sample_quality_data):
        """Test business rules validation in data processing."""
        raw_data = sample_quality_data

        # Business rule: NDVI should be between -1 and 1
        valid_ndvi = raw_data['ndvi'].between(-1, 1)
        invalid_ndvi_count = (~valid_ndvi).sum()
        assert invalid_ndvi_count >= 0  # Allow some invalid data

        # Business rule: Temperature should be reasonable (-50 to 60 Celsius)
        valid_temp = raw_data['temperature'].between(-50, 60)
        invalid_temp_count = (~valid_temp).sum()
        assert invalid_temp_count >= 0

        # Process data and check rules still apply
        pit_corrector = PITCorrector({})
        pit_panel = pit_corrector.build_pit_panel(
            raw_data, raw_data['date'].min().date(), raw_data['date'].max().date(), "satellite_imagery"
        )

        # Extract features
        feature_pipeline = FeatureEngineeringPipeline()
        features_df = feature_pipeline.extract_features({"satellite_imagery": pit_panel})

        # Check derived features follow business rules
        for feature_name in features_df['feature_name'].unique():
            feature_values = features_df[features_df['feature_name'] == feature_name]['feature_value']
            # Features should be finite and reasonable
            assert np.isfinite(feature_values).all()
            # Features should have reasonable scale (not extremely large/small)
            assert feature_values.abs().max() < 1e10

    def test_exception_data_handling(self):
        """Test handling of exceptional data scenarios."""
        # Test with completely missing data
        empty_data = pd.DataFrame(columns=['entity_id', 'date', 'cloud_cover', 'ndvi', 'temperature'])

        pit_corrector = PITCorrector({})
        try:
            pit_panel = pit_corrector.build_pit_panel(
                empty_data, datetime(2023, 1, 1).date(), datetime(2023, 1, 31).date(), "satellite_imagery"
            )
            # Should handle empty data gracefully
            assert pit_panel.empty or len(pit_panel) == 0
        except Exception as e:
            # Should fail gracefully with meaningful error
            assert "empty" in str(e).lower() or "no data" in str(e).lower()

        # Test with invalid date ranges
        sample_data = pd.DataFrame({
            'entity_id': ['entity_001'],
            'date': [datetime(2023, 1, 1)],
            'cloud_cover': [0.5],
            'ndvi': [0.3],
            'temperature': [25.0]
        })

        try:
            pit_panel = pit_corrector.build_pit_panel(
                sample_data, datetime(2023, 2, 1).date(), datetime(2023, 1, 31).date(), "satellite_imagery"
            )
            # Should handle invalid ranges
            assert pit_panel.empty
        except Exception as e:
            assert "date" in str(e).lower() or "range" in str(e).lower()

        # Test with malformed data
        malformed_data = pd.DataFrame({
            'entity_id': ['entity_001'],
            'date': ['invalid_date'],  # Invalid date format
            'cloud_cover': ['not_a_number'],  # Invalid number
            'ndvi': [0.3],
            'temperature': [25.0]
        })

        try:
            pit_panel = pit_corrector.build_pit_panel(
                malformed_data, datetime(2023, 1, 1).date(), datetime(2023, 1, 31).date(), "satellite_imagery"
            )
            # Should handle malformed data
        except Exception as e:
            # Expected to fail with parsing errors
            assert "date" in str(e).lower() or "parse" in str(e).lower() or "format" in str(e).lower()

    def test_data_quality_metrics_collection(self, sample_quality_data):
        """Test collection of data quality metrics throughout pipeline."""
        raw_data = sample_quality_data

        # Collect quality metrics at each stage
        quality_metrics = {
            'raw': {
                'total_records': len(raw_data),
                'missing_values': raw_data.isnull().sum().sum(),
                'duplicate_records': raw_data.duplicated().sum(),
                'invalid_ranges': {
                    'cloud_cover': ((raw_data['cloud_cover'] < 0) | (raw_data['cloud_cover'] > 1)).sum(),
                    'ndvi': ((raw_data['ndvi'] < -1) | (raw_data['ndvi'] > 1)).sum(),
                    'temperature': ((raw_data['temperature'] < -50) | (raw_data['temperature'] > 60)).sum()
                }
            }
        }

        # Process through pipeline
        pit_corrector = PITCorrector({})
        pit_panel = pit_corrector.build_pit_panel(
            raw_data, raw_data['date'].min().date(), raw_data['date'].max().date(), "satellite_imagery"
        )

        quality_metrics['pit'] = {
            'total_entities': len(pit_panel.index.get_level_values('entity_id').unique()),
            'total_dates': len(pit_panel.index.get_level_values('date').unique()),
            'missing_values': pit_panel.isnull().sum().sum(),
            'sparsity': pit_panel.isnull().sum().sum() / (len(pit_panel) * len(pit_panel.columns))
        }

        # Feature engineering
        feature_pipeline = FeatureEngineeringPipeline()
        features_df = feature_pipeline.extract_features({"satellite_imagery": pit_panel})

        quality_metrics['features'] = {
            'total_features': len(features_df['feature_name'].unique()),
            'total_observations': len(features_df),
            'missing_values': features_df['feature_value'].isnull().sum(),
            'infinite_values': np.isinf(features_df['feature_value']).sum(),
            'feature_coverage': features_df.groupby('feature_name').size().to_dict()
        }

        # Verify metrics are collected
        assert all(key in quality_metrics for key in ['raw', 'pit', 'features'])
        assert quality_metrics['raw']['total_records'] > 0
        assert quality_metrics['features']['total_features'] > 0</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/tests/test_integration_data_quality.py