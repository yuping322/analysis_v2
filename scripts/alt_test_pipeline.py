"""
Comprehensive Pipeline Test Suite (Updated for alt_data_pipeline API)

Tests the complete alternative data pipeline with various scenarios
using the comprehensive mock data source.
"""

import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from pathlib import Path
import logging
import json
from typing import Dict, List, Any, Optional

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import pipeline components
from alt_data_pipeline.data.alt_connectors.mock_comprehensive import (
    ComprehensiveMockDataSource,
    generate_test_dataset,
    create_scenario_configs
)
from alt_data_pipeline.lake.duckdb_storage import DuckDBLakeStorage
from alt_data_pipeline.pit.dataset_builder import PITDatasetBuilder, DEFAULT_PIT_CONFIGS
from alt_data_pipeline.features.alt_data_extractors import FeatureEngineeringPipeline
from alt_data_pipeline.risk_control.quality_gate import QualityGate
from alt_data_pipeline.backtest.validation import WalkForwardBacktester
from alt_data_pipeline.library.registry import FactorRegistry, FactorMetadata
from alt_data_pipeline.monitoring.system import FactorMonitor, log_alert_handler


class PipelineTestSuite:
    """Comprehensive test suite for the alternative data pipeline"""

    def __init__(self, test_dir: Path):
        self.test_dir = test_dir
        self.test_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}
        self.scenarios_tested = []

    def run_scenario_test(self, scenario: str, **kwargs) -> Dict[str, Any]:
        """Run complete pipeline test for a specific scenario"""
        logger.info(f"🧪 Starting test scenario: {scenario}")

        try:
            test_data = self._generate_test_data(scenario, **kwargs)
            pipeline_results = self._run_pipeline(test_data, scenario)
            test_result = {
                "scenario": scenario,
                "status": "PASSED",
                "data_records": len(test_data),
                "pipeline_results": pipeline_results,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Pipeline test failed for scenario {scenario}: {e}")
            test_result = {
                "scenario": scenario,
                "status": "FAILED",
                "error": str(e),
                "data_records": 0,
                "timestamp": datetime.now().isoformat()
            }

        self.results[scenario] = test_result
        self.scenarios_tested.append(scenario)
        self._save_test_results(scenario, test_result)
        return test_result

    def _generate_test_data(self, scenario: str, **kwargs) -> pd.DataFrame:
        """Generate test data for scenario"""
        start_date = kwargs.get('start_date', date(2023, 1, 1))
        end_date = kwargs.get('end_date', date(2023, 6, 30))
        symbols = kwargs.get('symbols', None)

        if scenario == "large_scale":
            end_date = date(2024, 1, 1)
            symbols = [f"STOCK{i:03d}" for i in range(100)]

        test_data = generate_test_dataset(scenario, start_date, end_date, symbols)
        logger.info(f"Generated {len(test_data)} records for {test_data['source'].nunique()} sources")
        return test_data

    def _run_pipeline(self, test_data: pd.DataFrame, scenario: str) -> Dict[str, Any]:
        """Run the complete pipeline"""
        lake_path = self.test_dir / f"lake_{scenario}"
        registry_path = self.test_dir / f"registry_{scenario}"

        # Layer 1: Raw Lake Storage
        logger.info("🗄️  Layer 1: Raw Lake Storage")
        lake = DuckDBLakeStorage(lake_path)

        # Ingest by source
        total_ingested = 0
        for source in test_data['source'].unique():
            source_data = test_data[test_data['source'] == source].copy()
            if not source_data.empty:
                result = lake.ingest_data(source_data, source=source)
                if result.success:
                    total_ingested += result.records_ingested

        logger.info(f"✓ Ingested {total_ingested} records")

        # Layer 2: PIT Correction - build panel for each source
        logger.info("⏰ Layer 2: Point-in-Time Correction")
        pit_corrector = PITDatasetBuilder(DEFAULT_PIT_CONFIGS)
        pit_panels = {}

        for source in test_data['source'].unique():
            source_data = test_data[test_data['source'] == source]
            if not source_data.empty:
                start_d = source_data['event_time'].min().date()
                end_d = source_data['event_time'].max().date()
                pit_panel, _ = pit_corrector.build_pit_panel(source_data, start_d, end_d, source)
                if not pit_panel.empty:
                    pit_panels[source] = pit_panel

        logger.info(f"✓ Built PIT panels for {len(pit_panels)} sources")

        # Layer 3: Feature Engineering
        logger.info("🔧 Layer 3: Feature Engineering")
        feature_pipeline = FeatureEngineeringPipeline()

        # Ensure each PIT panel has a 'date' column (FeatureExtractor expects it)
        pit_panels_fixed = {}
        for source, panel in pit_panels.items():
            if not panel.empty:
                panel = panel.copy()
                if 'pit_date' in panel.columns and 'date' not in panel.columns:
                    panel['date'] = pd.to_datetime(panel['pit_date'])
                pit_panels_fixed[source] = panel

        features_df = feature_pipeline.extract_features(pit_panels_fixed, lookback_days=30)

        if not features_df.empty:
            logger.info(f"✓ Extracted {len(features_df)} feature rows, {features_df['feature_name'].nunique()} unique features")
        else:
            logger.warning("No features extracted")

        # Layer 4: Quality Gate (mock returns in wide format)
        logger.info("🚪 Layer 4: Quality Gate")
        quality_gate = QualityGate()
        quality_results = {}

        if not features_df.empty:
            # Build wide-format factor panel from features
            # features_df has: entity_id, date, feature_name, feature_value
            entity_ids = features_df['entity_id'].unique()

            # Create mock returns panel (wide: date x entity)
            dates = pd.date_range(date(2023, 1, 1), date(2023, 6, 30), freq='B')
            returns_panel = pd.DataFrame(
                np.random.normal(0, 0.02, (len(dates), len(entity_ids))),
                index=dates,
                columns=entity_ids
            )

            for feature_name in features_df['feature_name'].unique():
                feature_subset = features_df[features_df['feature_name'] == feature_name]
                # Pivot to wide format (use pivot_table to handle duplicates)
                factor_panel = feature_subset.pivot_table(index='date', columns='entity_id', values='feature_value', aggfunc='mean')

                if not factor_panel.empty and factor_panel.shape[1] > 1:
                    try:
                        result = quality_gate.validate_factor(factor_panel, returns_panel, feature_name)
                        quality_results[feature_name] = result
                    except Exception as e:
                        logger.warning(f"Quality check failed for {feature_name}: {e}")

        logger.info(f"✓ Evaluated {len(quality_results)} factors")

        # Layer 5: Backtesting (simplified)
        logger.info("📊 Layer 5: Backtesting")
        backtester = WalkForwardBacktester()
        backtest_results = {}

        for factor_name, factor_panel in quality_results.items():
            try:
                # Use mock factor panel for backtest
                feature_subset = features_df[features_df['feature_name'] == factor_name]
                factor_wide = feature_subset.pivot_table(index='date', columns='entity_id', values='feature_value', aggfunc='mean')
                if not factor_wide.empty:
                    result = backtester.run_walk_forward(
                        factor_wide, returns_panel, date(2023, 1, 1), date(2023, 6, 30)
                    )
                    backtest_results[factor_name] = result
            except Exception as e:
                logger.warning(f"Backtest failed for {factor_name}: {e}")

        # Layer 6: Factor Library
        logger.info("📚 Layer 6: Factor Library")
        registry = FactorRegistry(registry_path)
        registered_factors = []

        for factor_name, quality_result in quality_results.items():
            if quality_result.status == 'PASSED':
                metadata = FactorMetadata(
                    factor_id=f"mock_{factor_name}",
                    display_name=f"Mock {factor_name}",
                    data_source="mock",
                    version="1.0.0",
                    created_at=datetime.now().isoformat(),
                    author="pipeline_test",
                    construction={},
                    publication_lag_days=1,
                    effective_from="2023-01-01",
                    coverage_universe="mock",
                    validation_results={},
                    status="testing",
                    decay_threshold_ic=0.02,
                    review_frequency_days=30
                )
                registry.register_factor(f"mock_{factor_name}", metadata)
                registered_factors.append(f"mock_{factor_name}")

        # Layer 7: Monitoring (simplified)
        logger.info("📈 Layer 7: Monitoring")
        monitor = FactorMonitor()
        monitor.register_alert_handler(log_alert_handler)

        alerts = []
        for factor_name in registered_factors:
            mock_data = {
                "ic_series": pd.Series(np.random.normal(0.05, 0.02, 50)),
                "coverage_series": pd.Series(np.random.uniform(0.8, 0.95, 50))
            }
            factor_alerts = monitor.run_comprehensive_monitoring(factor_name, mock_data)
            alerts.extend(factor_alerts)

        # Compile results
        pipeline_results = {
            "layer1_ingestion": {"records_ingested": total_ingested},
            "layer2_pit": {"sources_processed": len(pit_panels)},
            "layer3_features": {
                "features_extracted": features_df['feature_name'].nunique() if not features_df.empty else 0,
                "total_feature_values": len(features_df)
            },
            "layer4_quality": {
                "factors_evaluated": len(quality_results),
                "factors_passed": len([r for r in quality_results.values() if r.status == 'PASSED'])
            },
            "layer5_backtest": {"factors_backtested": len(backtest_results)},
            "layer6_registry": {"factors_registered": len(registered_factors)},
            "layer7_monitoring": {"alerts_generated": len(alerts)}
        }

        logger.info(f"✅ Pipeline completed for scenario: {scenario}")
        return pipeline_results

    def _save_test_results(self, scenario: str, result: Dict[str, Any]):
        """Save test results to file"""
        output_file = self.test_dir / f"test_results_{scenario}.json"
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)

    def run_comprehensive_test_suite(self) -> Dict[str, Any]:
        """Run comprehensive tests across all scenarios"""
        scenarios = [
            "normal",
            "missing_data",
            "outliers",
            "long_lags",
            "large_scale"
        ]

        logger.info("🚀 Starting Comprehensive Pipeline Test Suite")
        logger.info("=" * 60)

        for scenario in scenarios:
            self.run_scenario_test(scenario)
            logger.info("")

        # Generate summary
        summary = self._generate_summary()
        self._save_summary(summary)

        return summary

    def _generate_summary(self) -> Dict[str, Any]:
        """Generate test suite summary"""
        passed = sum(1 for r in self.results.values() if r["status"] == "PASSED")
        total = len(self.results)

        summary = {
            "total_scenarios": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total if total > 0 else 0,
            "scenarios": self.results,
            "timestamp": datetime.now().isoformat()
        }

        return summary

    def _save_summary(self, summary: Dict[str, Any]):
        """Save summary to file"""
        output_file = self.test_dir / "test_suite_summary.json"
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)


def main():
    """Run the comprehensive test suite"""
    test_dir = Path("/Users/fengzhi/Downloads/git2/analysis_v2/tests/fixtures/alt_test_results")
    test_dir.mkdir(parents=True, exist_ok=True)

    test_suite = PipelineTestSuite(test_dir)
    summary = test_suite.run_comprehensive_test_suite()

    # Print summary
    print("\n" + "=" * 60)
    print("🧪 COMPREHENSIVE PIPELINE TEST SUITE RESULTS")
    print("=" * 60)
    print(f"Total Scenarios: {summary['total_scenarios']}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Pass Rate: {summary['pass_rate']:.1%}")
    print("=" * 60)

    for scenario, result in summary['scenarios'].items():
        status = "✅" if result['status'] == 'PASSED' else "❌"
        print(f"{status} {scenario}: {result['status']}")

    print("\n📁 Detailed results saved to:", test_dir)

    return summary


if __name__ == "__main__":
    main()
