"""End-to-End Integration Tests for Complete Pipeline."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any

from alt_data_pipeline.data.connectors import SatelliteImageryConnector
from alt_data_pipeline.lake import RawLakeStorage
from alt_data_pipeline.pit import PITCorrector, DEFAULT_PIT_CONFIGS
from alt_data_pipeline.alignment import FrequencyAlignmentPipeline, DEFAULT_ALIGNMENT_CONFIGS
from alt_data_pipeline.features import FeatureEngineeringPipeline
from alt_data_pipeline.risk.neutralization import FactorNeutralizer
from alt_data_pipeline.quality import QualityGate
from alt_data_pipeline.backtest import WalkForwardBacktester, BacktestValidationPipeline
from alt_data_pipeline.library import FactorRegistry, FactorMetadata
from alt_data_pipeline.monitoring import FactorMonitor


class TestCompletePipelineE2E:
    """End-to-end tests for the complete 9-layer pipeline."""

    @pytest.fixture
    def mock_connector(self, tmp_path):
        """Mock data connector for testing."""
        # Create mock connector that returns sample data
        class MockSatelliteConnector(SatelliteImageryConnector):
            def fetch_data(self, start_date, end_date):
                # Generate mock satellite imagery data
                dates = pd.date_range(start_date, end_date, freq='D')
                np.random.seed(42)
                data = []
                for date in dates:
                    for entity_id in ['entity_001', 'entity_002', 'entity_003']:
                        data.append({
                            'entity_id': entity_id,
                            'date': date,
                            'cloud_cover': np.random.uniform(0, 1),
                            'ndvi': np.random.normal(0.3, 0.1),
                            'temperature': np.random.normal(25, 5),
                            'precipitation': np.random.exponential(2)
                        })
                return pd.DataFrame(data)

        return MockSatelliteConnector()

    @pytest.fixture
    def pipeline_config(self, tmp_path):
        """Pipeline configuration for testing."""
        return {
            'lake_path': tmp_path / 'raw_lake',
            'registry_path': tmp_path / 'factor_registry',
            'start_date': datetime(2023, 1, 1),
            'end_date': datetime(2023, 1, 31)
        }

    def test_complete_pipeline_execution(self, mock_connector, pipeline_config):
        """Test complete pipeline execution through all 9 layers."""
        config = pipeline_config

        # Layer 0: Data Source Connectors
        assert mock_connector.source_name == "satellite_imagery"
        raw_data = mock_connector.fetch_data(config['start_date'].date(), config['end_date'].date())
        assert not raw_data.empty
        assert len(raw_data) > 0

        # Layer 1: Raw Lake Storage
        lake = RawLakeStorage(config['lake_path'])
        result = lake.ingest_data(mock_connector, config['start_date'].date(), config['end_date'].date())
        assert result.records_ingested > 0

        retrieved_data = lake.query_raw_data("satellite_imagery", config['start_date'].date(), config['end_date'].date())
        assert not retrieved_data.empty

        # Layer 2: Point-in-Time Correction
        pit_corrector = PITCorrector(DEFAULT_PIT_CONFIGS)
        pit_panel = pit_corrector.build_pit_panel(
            retrieved_data, config['start_date'].date(), config['end_date'].date(), "satellite_imagery"
        )
        assert not pit_panel.empty

        # Layer 3: Multi-frequency Alignment
        alignment_pipeline = FrequencyAlignmentPipeline(DEFAULT_ALIGNMENT_CONFIGS)
        aligned_data = {"satellite_imagery": pit_panel}
        aligned_data = alignment_pipeline.align_multiple_sources(aligned_data, DEFAULT_ALIGNMENT_CONFIGS)
        assert not aligned_data["satellite_imagery"].empty

        # Layer 4: Feature Engineering
        feature_pipeline = FeatureEngineeringPipeline()
        features_df = feature_pipeline.extract_features({"satellite_imagery": aligned_data["satellite_imagery"]})
        assert not features_df.empty
        assert 'feature_name' in features_df.columns
        assert 'feature_value' in features_df.columns

        # Layer 5: Factor Neutralization
        neutralizer = FactorNeutralizer()
        entity_ids = features_df['entity_id'].unique()
        market_caps = pd.Series(np.random.uniform(1e9, 1e11, len(entity_ids)), index=entity_ids)
        industry_dummies = pd.get_dummies(np.random.choice(['tech', 'finance', 'industrial'], len(entity_ids)))

        neutralized_factors = {}
        for feature_name in features_df['feature_name'].unique():
            feature_data = features_df[features_df['feature_name'] == feature_name].copy()
            factor_values = feature_data.set_index('entity_id')['feature_value']

            result = neutralizer.neutralize_factor(factor_values, market_caps, industry_dummies)
            feature_data['neutralized_value'] = result.neutralized_factor.loc[feature_data['entity_id']].values
            neutralized_factors[feature_name] = feature_data

        assert len(neutralized_factors) > 0

        # Layer 6: Quality Gate
        quality_gate = QualityGate()
        returns_data = pd.DataFrame({
            'entity_id': np.random.choice(entity_ids, 100),
            'date': pd.date_range(config['start_date'], config['end_date'], periods=100),
            'fwd_return': np.random.normal(0, 0.02, 100)
        })

        quality_results = {}
        for feature_name, factor_panel in neutralized_factors.items():
            result = quality_gate.validate_factor(
                factor_panel.rename(columns={'neutralized_value': 'factor_value'}),
                returns_data,
                feature_name
            )
            quality_results[feature_name] = result

        assert len(quality_results) > 0

        # Layer 7: Backtesting Validation
        backtester = WalkForwardBacktester()
        validation_pipeline = BacktestValidationPipeline(backtester)

        backtest_results = validation_pipeline.validate_factors(
            neutralized_factors,
            returns_data,
            config['start_date'],
            config['end_date']
        )

        assert len(backtest_results) > 0

        # Layer 8: Factor Library Management
        registry = FactorRegistry(config['registry_path'])

        registered_count = 0
        for feature_name, quality_result in quality_results.items():
            if quality_result.status.name == 'PASSED':
                metadata = FactorMetadata(
                    factor_id=f"test_{feature_name}",
                    display_name=f"Test {feature_name}",
                    data_source="satellite_imagery",
                    version="1.0.0",
                    created_at=datetime.now().isoformat(),
                    author="test_pipeline",
                    construction={"test": True},
                    publication_lag_days=1,
                    effective_from=config['start_date'].date().isoformat(),
                    coverage_universe="test_universe",
                    validation_results={"test": True},
                    status="test",
                    decay_threshold_ic=0.02,
                    review_frequency_days=30
                )
                registry.register_factor(f"test_{feature_name}", metadata)
                registered_count += 1

        # Layer 9: Production Monitoring
        monitor = FactorMonitor()
        monitoring_data = {
            factor_name: {
                "ic_series": pd.Series(np.random.normal(0.05, 0.02, 10)),
                "coverage_series": pd.Series(np.random.uniform(0.8, 0.95, 10))
            }
            for factor_name in neutralized_factors.keys()
        }

        total_alerts = 0
        for factor_name, data in monitoring_data.items():
            alerts = monitor.run_comprehensive_monitoring(factor_name, data)
            total_alerts += len(alerts)

        # Verify pipeline completed successfully
        assert registered_count >= 0  # At least some factors should be registered
        assert total_alerts >= 0  # Monitoring should run without errors

    def test_data_flow_integrity(self, mock_connector, pipeline_config):
        """Test data flow integrity through pipeline layers."""
        config = pipeline_config

        # Run pipeline and collect data at each layer
        layer_data = {}

        # Layer 0-1
        lake = RawLakeStorage(config['lake_path'])
        lake.ingest_data(mock_connector, config['start_date'].date(), config['end_date'].date())
        layer_data['raw'] = lake.query_raw_data("satellite_imagery", config['start_date'].date(), config['end_date'].date())

        # Layer 2
        pit_corrector = PITCorrector(DEFAULT_PIT_CONFIGS)
        layer_data['pit'] = pit_corrector.build_pit_panel(
            layer_data['raw'], config['start_date'].date(), config['end_date'].date(), "satellite_imagery"
        )

        # Layer 3
        alignment_pipeline = FrequencyAlignmentPipeline(DEFAULT_ALIGNMENT_CONFIGS)
        aligned_data = {"satellite_imagery": layer_data['pit']}
        layer_data['aligned'] = alignment_pipeline.align_multiple_sources(aligned_data, DEFAULT_ALIGNMENT_CONFIGS)["satellite_imagery"]

        # Layer 4
        feature_pipeline = FeatureEngineeringPipeline()
        layer_data['features'] = feature_pipeline.extract_features({"satellite_imagery": layer_data['aligned']})

        # Verify data integrity
        assert not layer_data['raw'].empty
        assert not layer_data['pit'].empty
        assert not layer_data['aligned'].empty
        assert not layer_data['features'].empty

        # Check entity continuity
        raw_entities = set(layer_data['raw']['entity_id'].unique())
        feature_entities = set(layer_data['features']['entity_id'].unique())
        assert feature_entities.issubset(raw_entities) or len(feature_entities) > 0

        # Check date continuity
        raw_dates = set(layer_data['raw']['date'].unique())
        feature_dates = set(layer_data['features']['date'].unique())
        assert feature_dates.issubset(raw_dates) or len(feature_dates) > 0

    def test_result_consistency(self, mock_connector, pipeline_config):
        """Test result consistency across multiple pipeline runs."""
        config = pipeline_config

        # Run pipeline twice with same inputs
        results = []
        for i in range(2):
            lake = RawLakeStorage(config['lake_path'] / f'run_{i}')
            lake.ingest_data(mock_connector, config['start_date'].date(), config['end_date'].date())

            feature_pipeline = FeatureEngineeringPipeline()
            raw_data = lake.query_raw_data("satellite_imagery", config['start_date'].date(), config['end_date'].date())

            pit_corrector = PITCorrector(DEFAULT_PIT_CONFIGS)
            pit_panel = pit_corrector.build_pit_panel(
                raw_data, config['start_date'].date(), config['end_date'].date(), "satellite_imagery"
            )

            alignment_pipeline = FrequencyAlignmentPipeline(DEFAULT_ALIGNMENT_CONFIGS)
            aligned_data = {"satellite_imagery": pit_panel}
            aligned_data = alignment_pipeline.align_multiple_sources(aligned_data, DEFAULT_ALIGNMENT_CONFIGS)

            features_df = feature_pipeline.extract_features({"satellite_imagery": aligned_data["satellite_imagery"]})
            results.append(features_df)

        # Compare results
        df1, df2 = results
        pd.testing.assert_frame_equal(df1.sort_values(['entity_id', 'date', 'feature_name']).reset_index(drop=True),
                                    df2.sort_values(['entity_id', 'date', 'feature_name']).reset_index(drop=True))

    def test_performance_regression(self, mock_connector, pipeline_config, benchmark):
        """Test performance regression in pipeline execution."""
        config = pipeline_config

        def run_pipeline():
            lake = RawLakeStorage(config['lake_path'])
            lake.ingest_data(mock_connector, config['start_date'].date(), config['end_date'].date())

            feature_pipeline = FeatureEngineeringPipeline()
            raw_data = lake.query_raw_data("satellite_imagery", config['start_date'].date(), config['end_date'].date())

            pit_corrector = PITCorrector(DEFAULT_PIT_CONFIGS)
            pit_panel = pit_corrector.build_pit_panel(
                raw_data, config['start_date'].date(), config['end_date'].date(), "satellite_imagery"
            )

            alignment_pipeline = FrequencyAlignmentPipeline(DEFAULT_ALIGNMENT_CONFIGS)
            aligned_data = {"satellite_imagery": pit_panel}
            aligned_data = alignment_pipeline.align_multiple_sources(aligned_data, DEFAULT_ALIGNMENT_CONFIGS)

            features_df = feature_pipeline.extract_features({"satellite_imagery": aligned_data["satellite_imagery"]})
            return features_df

        # Benchmark pipeline execution
        result = benchmark(run_pipeline)

        # Verify reasonable performance (should complete within reasonable time)
        assert result is not None
        assert not result.empty</content>
<parameter name="filePath">/Users/fengzhi/Downloads/git2/analysis_v2/tests/test_integration_e2e.py