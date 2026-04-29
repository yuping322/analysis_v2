"""
Simplified Pipeline Test (Updated for alt_data_pipeline API)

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

    # Test satellite imagery PIT (build panel for time series)
    satellite_data = test_data[test_data['source'] == 'satellite_imagery']
    if not satellite_data.empty:
        pit_panel, _ = pit_corrector.build_pit_panel(
            satellite_data, date(2023, 1, 1), date(2023, 3, 31), "satellite_imagery"
        )
        logger.info(f"✓ PIT panel: {len(pit_panel)} rows, {pit_panel['entity_id'].nunique()} entities")

    # Test Feature Engineering
    logger.info("🔧 Testing Feature Engineering...")
    feature_pipeline = FeatureEngineeringPipeline()

    if not pit_panel.empty:
        pit_panel = pit_panel.copy()
        pit_panel['date'] = pd.to_datetime(pit_panel['pit_date'])
        feature_input = {"satellite_imagery": pit_panel}
        features_df = feature_pipeline.extract_features(feature_input)
        logger.info(f"✓ Extracted {len(features_df)} feature values")
    else:
        features_df = pd.DataFrame()
        logger.warning("No PIT data for feature extraction")

    # Test Quality Gate
    logger.info("🚪 Testing Quality Gate...")
    quality_gate = QualityGate()

    # Mock returns panel (wide format: date x entity)
    entities = test_data['symbol'].unique()[:10]
    dates = pd.date_range(date(2023, 1, 1), date(2023, 3, 31), freq='B')
    returns_panel = pd.DataFrame(
        np.random.normal(0, 0.02, (len(dates), len(entities))),
        index=dates, columns=entities
    )

    # Mock factor panel (wide format: date x entity)
    factor_panel = pd.DataFrame(
        np.random.normal(0, 1, (len(dates), len(entities))),
        index=dates, columns=entities
    )

    result = quality_gate.validate_factor(factor_panel, returns_panel, "test_factor")
    logger.info(f"✓ Quality check: {result.status}")

    # Test with different scenarios
    scenarios = ["normal", "missing_data", "outliers"]
    results = {}

    for scenario in scenarios:
        logger.info(f"🧪 Testing scenario: {scenario}")

        # Generate scenario data
        scenario_data = generate_test_dataset(scenario, date(2023, 1, 1), date(2023, 1, 31))
        data_quality = len(scenario_data) / 1000

        # Test PIT correction
        pit_success = False
        feature_success = False
        try:
            if not scenario_data.empty:
                sat_data = scenario_data[scenario_data['source'] == 'satellite_imagery']
                if not sat_data.empty:
                    pit_result, _ = pit_corrector.build_pit_panel(
                        sat_data, date(2023, 1, 1), date(2023, 1, 31), "satellite_imagery"
                    )
                    pit_success = not pit_result.empty

                    if pit_success:
                        pit_result = pit_result.copy()
                        pit_result['date'] = pd.to_datetime(pit_result['pit_date'])
                        features = feature_pipeline.extract_features({"satellite_imagery": pit_result})
                        feature_success = not features.empty
        except Exception as e:
            logger.warning(f"Test failed for {scenario}: {e}")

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
        print(f"   Data Quality: {result['data_quality']:.1f}")
        print(f"   PIT Correction: {'✓' if result['pit_success'] else '✗'}")
        print(f"   Feature Engineering: {'✓' if result['feature_success'] else '✗'}")
        print()

    successful_scenarios = sum(1 for r in results.values() if r["overall_success"])
    total_scenarios = len(results)

    print("📊 SUMMARY:")
    print(f"   Scenarios tested: {total_scenarios}")
    print(f"   Successful: {successful_scenarios}")
    print(f"   Pass Rate: {successful_scenarios/total_scenarios:.1%}")

    if successful_scenarios == total_scenarios:
        print("\n🎉 All pipeline components working correctly!")
    else:
        print("\n⚠️  Some components need attention")

    print("="*60)

    return results


if __name__ == "__main__":
    test_pipeline_components()
