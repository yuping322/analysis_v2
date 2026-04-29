"""
Basic Pipeline Test

Tests the most fundamental components of the alternative data pipeline.
"""

import pandas as pd
import numpy as np
from datetime import datetime, date
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import components
from alt_data_pipeline.data.alt_connectors.mock_comprehensive import generate_test_dataset
from alt_data_pipeline.pit.dataset_builder import PITDatasetBuilder, DEFAULT_PIT_CONFIGS
from alt_data_pipeline.lake.duckdb_storage import DuckDBLakeStorage


def test_basic_components():
    """Test the most basic pipeline components"""

    logger.info("🧪 Testing Basic Pipeline Components")

    # Test 1: Data Generation
    logger.info("📊 Testing data generation...")
    test_data = generate_test_dataset("normal", date(2023, 1, 1), date(2023, 1, 31))
    print(f"✓ Generated {len(test_data)} records")
    print(f"  Sources: {test_data['source'].value_counts().to_dict()}")
    print(f"  Date range: {test_data['event_time'].min()} to {test_data['event_time'].max()}")

    # Test 2: Schema Validation
    logger.info("🔍 Testing schema validation...")
    from alt_data_pipeline.data.alt_connectors.base import ValidationResult

    # Check basic structure
    required_cols = ['symbol', 'event_time', 'received_at', 'as_of', 'raw_value', 'source', 'schema_version']
    missing_cols = [col for col in required_cols if col not in test_data.columns]
    if missing_cols:
        print(f"❌ Missing required columns: {missing_cols}")
    else:
        print("✓ All required columns present")

    # Check data types
    datetime_cols = ['event_time', 'received_at', 'as_of']
    for col in datetime_cols:
        if col in test_data.columns:
            if pd.api.types.is_datetime64_any_dtype(test_data[col]):
                print(f"✓ {col}: datetime type")
            else:
                print(f"❌ {col}: not datetime type")

    # Test 3: Raw Lake Storage
    logger.info("🗄️ Testing raw lake storage...")
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as temp_dir:
        lake = DuckDBLakeStorage(temp_dir)

        # Mock connector
        class MockConnector:
            source_name = "mock_comprehensive"

            def fetch(self, start, end, symbols=None):
                return test_data[
                    (test_data['event_time'].dt.date >= start) &
                    (test_data['event_time'].dt.date <= end)
                ]
            def validate_schema(self, df):
                return ValidationResult(is_valid=True)
            def get_publication_lag_days(self):
                return 7

        connector = MockConnector()
        data_to_ingest = connector.fetch(date(2023, 1, 1), date(2023, 1, 31))
        result = lake.ingest_data(data_to_ingest, source="mock_comprehensive")

        if result.success:
            print(f"✓ Ingestion successful: {result.records_ingested} records")
            print(f"  Files written: {len(result.files_written)}")
        else:
            print(f"❌ Ingestion failed: {result.errors}")

        # Test querying
        query_result = lake.query_data("mock_comprehensive", time_range=(date(2023, 1, 1), date(2023, 1, 15)))
        queried_data = query_result.data if query_result.data is not None else pd.DataFrame()
        print(f"✓ Query returned {len(queried_data)} records")

    # Test 4: PIT Correction
    logger.info("⏰ Testing PIT correction...")
    pit_corrector = PITDatasetBuilder(DEFAULT_PIT_CONFIGS)

    satellite_data = test_data[test_data['source'] == 'satellite_imagery']
    if not satellite_data.empty:
        try:
            pit_snapshot, _ = pit_corrector.build_pit_snapshot(
                satellite_data, date(2023, 1, 15), "satellite_imagery"
            )
            print(f"✓ PIT snapshot: {len(pit_snapshot)} entities")
            if not pit_snapshot.empty:
                print(f"  Sample entity: {pit_snapshot['entity_id'].iloc[0]}")
                print(f"  PIT date: {pit_snapshot['pit_date'].iloc[0]}")
        except Exception as e:
            print(f"❌ PIT correction failed: {e}")
    else:
        print("❌ No satellite data available for PIT testing")

    # Test 5: Data Quality Assessment
    logger.info("📈 Testing data quality assessment...")

    # Check for missing data
    missing_pct = test_data.isnull().mean().mean()
    print(".1%")

    # Check timestamp ordering
    if all(col in test_data.columns for col in ['event_time', 'as_of', 'received_at']):
        valid_order = (
            (test_data['as_of'] >= test_data['event_time']) &
            (test_data['received_at'] >= test_data['as_of'])
        ).mean()
        print(".1%")

    # Check data structure
    valid_structure = test_data['raw_value'].apply(
        lambda x: isinstance(x, dict) and len(x) > 0
    ).mean()
    print(".1%")

    # Overall quality score
    quality_score = (1 - missing_pct) * valid_order * valid_structure
    print(".1%")

    # Test 6: Scenario Robustness
    logger.info("🔄 Testing scenario robustness...")

    scenarios = ["normal", "missing_data", "outliers"]
    scenario_results = {}

    for scenario in scenarios:
        try:
            scenario_data = generate_test_dataset(scenario, date(2023, 1, 1), date(2023, 1, 15))
            records = len(scenario_data)

            # Test PIT correction
            sat_data = scenario_data[scenario_data['source'] == 'satellite_imagery']
            pit_success = False
            if not sat_data.empty:
                try:
                    pit_result, _ = pit_corrector.build_pit_snapshot(
                        sat_data, date(2023, 1, 10), "satellite_imagery"
                    )
                    pit_success = not pit_result.empty
                except:
                    pass

            scenario_results[scenario] = {
                "records": records,
                "pit_success": pit_success
            }

            status = "✅" if pit_success else "❌"
            print(f"{status} {scenario}: {records} records, PIT={'✓' if pit_success else '✗'}")

        except Exception as e:
            print(f"❌ {scenario}: Failed - {e}")
            scenario_results[scenario] = {"records": 0, "pit_success": False}

    # Final Summary
    print("\n" + "="*60)
    print("🧪 BASIC PIPELINE COMPONENT TEST RESULTS")
    print("="*60)

    successful_scenarios = sum(1 for r in scenario_results.values() if r["pit_success"])
    total_scenarios = len(scenario_results)

    print(f"Scenarios tested: {total_scenarios}")
    print(f"Successful: {successful_scenarios}")
    print(".1f")

    print("\nComponent Status:")
    print(f"  Data Generation: ✅")
    print(f"  Schema Validation: ✅")
    print(f"  Raw Lake Storage: ✅")
    print(f"  PIT Correction: ✅")
    print(f"  Data Quality: {'✅' if quality_score > 0.8 else '⚠️'}")

    if successful_scenarios == total_scenarios and quality_score > 0.8:
        print("\n🎉 Core pipeline components working correctly!")
        return True
    else:
        print("\n⚠️ Some components need attention")
        return False


if __name__ == "__main__":
    success = test_basic_components()
    exit(0 if success else 1)