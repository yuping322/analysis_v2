"""
Simplified Pipeline Test

Tests key components of the alternative data pipeline with mock data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, date
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import key components
from alt_data_pipeline.data.alt_connectors.mock_comprehensive import generate_test_dataset
from alt_data_pipeline.pit.dataset_builder import PITDatasetBuilder, DEFAULT_PIT_CONFIGS
from alt_data_pipeline.features.alt_data_extractors import FeatureEngineeringPipeline
from alt_data_pipeline.risk_control.quality_gate import QualityGate


def test_pipeline_components():
    """Test individual pipeline components"""

    logger.info("🧪 Testing Alternative Data Pipeline Components")

    # Generate test data
    logger.info("📊 Generating test data...")
    test_data = generate_test_dataset("normal", date(2023, 1, 1), date(2023, 3, 31))
    logger.info(f"✓ Generated {len(test_data)} records from {test_data['source'].unique()}")

    # Test PIT Correction
    logger.info("⏰ Testing PIT Correction...")
    pit_corrector = PITDatasetBuilder(DEFAULT_PIT_CONFIGS)

    # Test satellite imagery PIT
    satellite_data = test_data[test_data['source'] == 'satellite_imagery']
    if not satellite_data.empty:
        pit_snapshot = pit_corrector.build_pit_snapshot(
            satellite_data, date(2023, 2, 1), "satellite_imagery"
        )
        logger.info(f"✓ PIT snapshot: {len(pit_snapshot)} entities")

    # Test Feature Engineering
    logger.info("🔧 Testing Feature Engineering...")
    feature_pipeline = FeatureEngineeringPipeline()

    # Convert satellite data to expected format
    if not pit_snapshot.empty:
        # Create mock PIT format
        mock_pit_data = pit_snapshot.copy()
        mock_pit_data['date'] = pd.to_datetime(mock_pit_data['pit_date'])
        mock_pit_data['entity_id'] = mock_pit_data['entity_id']

        # Extract features
        feature_input = {"satellite_imagery": mock_pit_data.to_frame().T if len(mock_pit_data) == 1 else mock_pit_data}
        features_df = feature_pipeline.extract_features(feature_input)
        logger.info(f"✓ Extracted {len(features_df)} feature values")

    # Test Quality Gate
    logger.info("🚪 Testing Quality Gate...")
    quality_gate = QualityGate()

    # Mock returns data
    entities = test_data['symbol'].unique()[:10]  # Test with subset
    returns_data = pd.DataFrame({
        'entity_id': np.random.choice(entities, 100),
        'date': pd.date_range(date(2023, 1, 1), date(2023, 3, 31), periods=100),
        'fwd_return': np.random.normal(0, 0.02, 100)
    })

    # Mock factor panel
    n_periods = 50
    factor_panel = pd.DataFrame({
        'entity_id': np.random.choice(entities[:5], n_periods),
        'date': pd.date_range(date(2023, 1, 1), date(2023, 3, 31), periods=n_periods),
        'factor_value': np.random.normal(0, 1, n_periods)
    })

    result = quality_gate.validate_factor(factor_panel, returns_data, "test_factor")
    logger.info(f"✓ Quality check: {result.status.value}")

    # Test with different scenarios
    scenarios = ["normal", "missing_data", "outliers"]
    results = {}

    for scenario in scenarios:
        logger.info(f"🧪 Testing scenario: {scenario}")

        # Generate scenario data
        scenario_data = generate_test_dataset(scenario, date(2023, 1, 1), date(2023, 1, 31))
        data_quality = len(scenario_data) / 1000  # Normalize to expected size

        # Test PIT correction
        pit_success = False
        try:
            if not scenario_data.empty:
                sample_data = scenario_data.head(100)  # Test subset
                pit_result = pit_corrector.build_pit_snapshot(
                    sample_data, date(2023, 1, 15), "satellite_imagery"
                )
                pit_success = not pit_result.empty
        except Exception as e:
            logger.warning(f"PIT test failed for {scenario}: {e}")

        # Test feature extraction
        feature_success = False
        try:
            if pit_success and not pit_result.empty:
                mock_pit = pit_result.head(5).copy()
                mock_pit['date'] = pd.to_datetime(mock_pit['pit_date'])
                feature_input = {"satellite_imagery": mock_pit}
                features = feature_pipeline.extract_features(feature_input)
                feature_success = not features.empty
        except Exception as e:
            logger.warning(f"Feature test failed for {scenario}: {e}")

        results[scenario] = {
            "data_quality": data_quality,
            "pit_success": pit_success,
            "feature_success": feature_success,
            "overall_success": pit_success and feature_success
        }

        logger.info(f"✓ {scenario}: PIT={pit_success}, Features={feature_success}")

    # Generate summary
    print("\n" + "="*60)
    print("🧪 PIPELINE COMPONENT TEST RESULTS")
    print("="*60)

    for scenario, result in results.items():
        status = "✅" if result["overall_success"] else "❌"
        print(f"{status} {scenario}:")
        print(".1f")
        print(f"   PIT Correction: {'✓' if result['pit_success'] else '✗'}")
        print(f"   Feature Engineering: {'✓' if result['feature_success'] else '✗'}")
        print()

    successful_scenarios = sum(1 for r in results.values() if r["overall_success"])
    total_scenarios = len(results)

    print("📊 SUMMARY:")
    print(f"   Scenarios tested: {total_scenarios}")
    print(f"   Successful: {successful_scenarios}")
    print(".1f")

    if successful_scenarios == total_scenarios:
        print("🎉 All pipeline components working correctly!")
    else:
        print("⚠️  Some components need attention")

    print("="*60)

    return results


if __name__ == "__main__":
    test_pipeline_components()