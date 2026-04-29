"""
Comprehensive Pipeline Test Suite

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
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

# Direct imports to avoid relative import issues
from connectors.mock_comprehensive import (
    ComprehensiveMockDataSource,
    generate_test_dataset,
    create_scenario_configs
)
from lake.storage import RawLakeStorage, IngestionResult
from pit.corrector import PITCorrector, DEFAULT_PIT_CONFIGS
from alignment.frequency import FrequencyAlignmentPipeline, DEFAULT_ALIGNMENT_CONFIGS, TradingCalendar
from features.extractor import FeatureEngineeringPipeline
from neutralization.neutralizer import FactorNeutralizer
from quality.gate import QualityGate
from backtest.validation import WalkForwardBacktester, BacktestValidationPipeline
from library.registry import FactorRegistry, FactorMetadata
from monitoring.system import FactorMonitor, log_alert_handler


class PipelineTestSuite:
    """
    Comprehensive test suite for the alternative data pipeline
    """

    def __init__(self, test_dir: Path):
        self.test_dir = test_dir
        self.test_dir.mkdir(parents=True, exist_ok=True)

        # Test results storage
        self.results = {}
        self.scenarios_tested = []

    def run_scenario_test(self, scenario: str, **kwargs) -> Dict[str, Any]:
        """
        Run complete pipeline test for a specific scenario

        Args:
            scenario: Test scenario name
            **kwargs: Additional test parameters

        Returns:
            Test results dictionary
        """
        logger.info(f"🧪 Starting test scenario: {scenario}")

        # Generate test data
        test_data = self._generate_test_data(scenario, **kwargs)

        # Run pipeline
        try:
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
                "data_records": len(test_data),
                "timestamp": datetime.now().isoformat()
            }

        # Store results
        self.results[scenario] = test_result
        self.scenarios_tested.append(scenario)

        # Save intermediate results
        self._save_test_results(scenario, test_result)

        return test_result

    def _generate_test_data(self, scenario: str, **kwargs) -> pd.DataFrame:
        """Generate test data for scenario"""
        start_date = kwargs.get('start_date', date(2023, 1, 1))
        end_date = kwargs.get('end_date', date(2023, 6, 30))
        symbols = kwargs.get('symbols', None)

        logger.info(f"Generating test data for scenario: {scenario}")

        if scenario == "large_scale":
            # Generate larger dataset for performance testing
            end_date = date(2024, 1, 1)
            symbols = [f"STOCK{i:03d}" for i in range(100)]  # 100 entities

        test_data = generate_test_dataset(scenario, start_date, end_date, symbols)

        logger.info(f"Generated {len(test_data)} records for {test_data['source'].nunique()} sources")
        return test_data

    def _run_pipeline(self, test_data: pd.DataFrame, scenario: str) -> Dict[str, Any]:
        """Run the complete pipeline"""

        # Setup paths
        lake_path = self.test_dir / f"lake_{scenario}"
        registry_path = self.test_dir / f"registry_{scenario}"

        # Layer 0: Already have data from mock source
        logger.info("📡 Layer 0: Data source completed")

        # Layer 1: Raw Lake Storage
        logger.info("🗄️  Layer 1: Raw Lake Storage")
        lake = RawLakeStorage(lake_path)

        # Simulate connector for ingestion
        class MockConnector:
            def __init__(self, data):
                self.data = data
                self.source_name = "mock_comprehensive"

            def fetch(self, start, end, symbols=None):
                return self.data[
                    (self.data['event_time'].dt.date >= start) &
                    (self.data['event_time'].dt.date <= end)
                ]

            def validate_schema(self, df):
                from connectors.base import ValidationResult
                return ValidationResult(is_valid=True)

            def get_publication_lag_days(self):
                return 7

        connector = MockConnector(test_data)
        result = lake.ingest_data(
            connector,
            test_data['event_time'].min().date(),
            test_data['event_time'].max().date()
        )

        # Layer 2: PIT Correction
        logger.info("⏰ Layer 2: Point-in-Time Correction")
        pit_corrector = PITCorrector(DEFAULT_PIT_CONFIGS)

        # Get unique sources and build PIT panels
        pit_panels = {}
        sources = test_data['source'].unique()

        for source in sources:
            source_data = test_data[test_data['source'] == source]
            if not source_data.empty:
                pit_panel = pit_corrector.build_pit_panel(
                    source_data,
                    source_data['event_time'].min().date(),
                    source_data['event_time'].max().date(),
                    source
                )
                pit_panels[source] = pit_panel

        # Layer 3: Frequency Alignment
        logger.info("📅 Layer 3: Multi-frequency Alignment")
        calendar = TradingCalendar()
        alignment_pipeline = FrequencyAlignmentPipeline(calendar)

        # Prepare data for alignment (convert to expected format)
        alignment_data = {}
        for source, pit_df in pit_panels.items():
            if not pit_df.empty and 'raw_value' in pit_df.columns:
                # Convert raw_value to a simple format for alignment
                aligned_df = pit_df.copy()
                if source == "satellite_imagery":
                    aligned_df['factor_value'] = pit_df['raw_value'].apply(
                        lambda x: x.get('occupancy_rate', 0) if isinstance(x, dict) else 0
                    )
                elif source == "credit_card":
                    aligned_df['factor_value'] = pit_df['raw_value'].apply(
                        lambda x: x.get('total_spending', 0) if isinstance(x, dict) else 0
                    )
                elif source == "job_postings":
                    aligned_df['factor_value'] = pit_df['raw_value'].apply(
                        lambda x: x.get('new_postings', 0) if isinstance(x, dict) else 0
                    )

                aligned_df['entity_id'] = aligned_df['symbol']  # Map to entity_id
                aligned_df['date'] = pd.to_datetime(aligned_df['pit_date'])
                alignment_data[source] = aligned_df[['entity_id', 'date', 'factor_value']]

        aligned_data = alignment_pipeline.align_multiple_sources(
            alignment_data, DEFAULT_ALIGNMENT_CONFIGS
        )

        # Layer 4: Feature Engineering
        logger.info("🔧 Layer 4: Feature Engineering")
        feature_pipeline = FeatureEngineeringPipeline()

        # Convert aligned data to expected format for feature extraction
        feature_input = {}
        for source, df in aligned_data.items():
            if not df.empty:
                # Create mock PIT DataFrame format
                mock_pit_df = df.copy()
                mock_pit_df['date'] = pd.to_datetime(df['date'])
                feature_input[source] = mock_pit_df

        features_df = feature_pipeline.extract_features(feature_input)

        # Layer 5: Factor Neutralization (simplified)
        logger.info("⚖️  Layer 5: Factor Neutralization")
        neutralizer = FactorNeutralizer()

        # Mock market data
        entity_ids = features_df['entity_id'].unique() if not features_df.empty else []
        market_caps = pd.Series(
            np.random.uniform(1e9, 1e11, len(entity_ids)),
            index=entity_ids
        )
        industry_dummies = pd.get_dummies(
            np.random.choice(['tech', 'finance', 'industrial'], len(entity_ids))
        )

        neutralized_factors = {}
        if not features_df.empty:
            for feature_name in features_df['feature_name'].unique():
                feature_data = features_df[features_df['feature_name'] == feature_name].copy()
                factor_values = feature_data.set_index('entity_id')['feature_value']

                try:
                    result = neutralizer.neutralize_factor(factor_values, market_caps, industry_dummies)
                    feature_data['neutralized_value'] = result.neutralized_factor.loc[
                        feature_data['entity_id']
                    ].values
                    neutralized_factors[feature_name] = feature_data
                except Exception as e:
                    logger.warning(f"Neutralization failed for {feature_name}: {e}")
                    neutralized_factors[feature_name] = feature_data

        # Layer 6: Quality Gate
        logger.info("🚪 Layer 6: Quality Gate")
        quality_gate = QualityGate()

        # Mock returns data
        returns_data = pd.DataFrame({
            'entity_id': np.random.choice(entity_ids, min(1000, len(entity_ids) * 10)),
            'date': pd.date_range(date(2023, 1, 1), date(2023, 6, 30), periods=min(1000, len(entity_ids) * 10)),
            'fwd_return': np.random.normal(0, 0.02, min(1000, len(entity_ids) * 10))
        })

        quality_results = {}
        for factor_name, factor_panel in neutralized_factors.items():
            try:
                factor_panel_for_quality = factor_panel.rename(
                    columns={'neutralized_value': 'factor_value'}
                )
                result = quality_gate.validate_factor(
                    factor_panel_for_quality, returns_data, factor_name
                )
                quality_results[factor_name] = result
            except Exception as e:
                logger.warning(f"Quality check failed for {factor_name}: {e}")
                quality_results[factor_name] = None

        # Layer 7: Backtesting Validation (simplified)
        logger.info("📊 Layer 7: Backtesting Validation")
        backtester = WalkForwardBacktester()
        validation_pipeline = BacktestValidationPipeline(backtester)

        backtest_results = {}
        for factor_name, factor_panel in neutralized_factors.items():
            try:
                result = backtester.run_walk_forward(
                    factor_panel.rename(columns={'neutralized_value': 'factor_value'}),
                    returns_data,
                    date(2023, 1, 1),
                    date(2023, 6, 30)
                )
                backtest_results[factor_name] = result
            except Exception as e:
                logger.warning(f"Backtest failed for {factor_name}: {e}")
                backtest_results[factor_name] = {"error": str(e)}

        # Layer 8: Factor Library Management
        logger.info("📚 Layer 8: Factor Library Management")
        registry = FactorRegistry(registry_path)

        registered_factors = []
        for factor_name, quality_result in quality_results.items():
            if quality_result and quality_result.status.name == 'PASSED':
                metadata = FactorMetadata(
                    factor_id=f"mock_{factor_name}",
                    display_name=f"Mock {factor_name.replace('_', ' ').title()}",
                    data_source="mock_comprehensive",
                    version="1.0.0",
                    created_at=datetime.now().isoformat(),
                    author="pipeline_test",
                    construction={
                        "lookback_window": 90,
                        "neutralization": ["market_cap", "sector"],
                        "winsorization": "mad_3sigma"
                    },
                    publication_lag_days=7,
                    effective_from="2023-01-01",
                    coverage_universe="mock_universe",
                    validation_results={
                        "rank_ic_mean": quality_result.metrics.ic_mean if quality_result else 0,
                        "coverage_ratio": quality_result.metrics.coverage_ratio if quality_result else 0,
                        "oos_period": "2023-01-01 to 2023-06-30"
                    },
                    status="testing",
                    decay_threshold_ic=0.02,
                    review_frequency_days=30
                )

                registry.register_factor(f"mock_{factor_name}", metadata)
                registered_factors.append(f"mock_{factor_name}")

        # Layer 9: Production Monitoring (simplified setup)
        logger.info("📈 Layer 9: Production Monitoring")
        monitor = FactorMonitor()
        monitor.register_alert_handler(log_alert_handler)

        # Mock monitoring data for demonstration
        monitoring_data = {}
        for factor_name in registered_factors:
            monitoring_data[factor_name] = {
                "ic_series": pd.Series(np.random.normal(0.05, 0.02, 50)),
                "coverage_series": pd.Series(np.random.uniform(0.8, 0.95, 50))
            }

        alerts = []
        for factor_name, data in monitoring_data.items():
            factor_alerts = monitor.run_comprehensive_monitoring(factor_name, data)
            alerts.extend(factor_alerts)

        # Compile results
        pipeline_results = {
            "layer1_ingestion": {
                "records_ingested": result.records_ingested,
                "files_written": len(result.files_written)
            },
            "layer2_pit": {
                "sources_processed": len(pit_panels),
                "total_entities": len(entity_ids)
            },
            "layer3_alignment": {
                "sources_aligned": len(aligned_data)
            },
            "layer4_features": {
                "features_extracted": len(features_df['feature_name'].unique()) if not features_df.empty else 0,
                "total_feature_values": len(features_df)
            },
            "layer5_neutralization": {
                "factors_neutralized": len(neutralized_factors)
            },
            "layer6_quality": {
                "factors_evaluated": len(quality_results),
                "factors_passed": len([r for r in quality_results.values() if r and r.status.name == 'PASSED'])
            },
            "layer7_backtest": {
                "factors_backtested": len(backtest_results),
                "successful_backtests": len([r for r in backtest_results.values() if "error" not in r])
            },
            "layer8_registry": {
                "factors_registered": len(registered_factors)
            },
            "layer9_monitoring": {
                "alerts_generated": len(alerts)
            },
            "overall_stats": {
                "total_runtime_seconds": 0,  # Would measure actual runtime
                "data_quality_score": self._calculate_data_quality_score(test_data),
                "pipeline_completeness": self._calculate_pipeline_completeness(pipeline_results)
            }
        }

        logger.info(f"✅ Pipeline completed for scenario: {scenario}")
        return pipeline_results

    def _calculate_data_quality_score(self, df: pd.DataFrame) -> float:
        """Calculate overall data quality score"""
        if df.empty:
            return 0.0

        score = 1.0

        # Check for missing values
        missing_rate = df.isnull().mean().mean()
        score -= missing_rate * 0.3

        # Check for reasonable value ranges
        if 'raw_value' in df.columns:
            # Check if raw_value is properly structured
            valid_structure = df['raw_value'].apply(
                lambda x: isinstance(x, dict) and len(x) > 0
            ).mean()
            score -= (1 - valid_structure) * 0.2

        # Check timestamp ordering
        if all(col in df.columns for col in ['event_time', 'as_of', 'received_at']):
            valid_order = (
                (df['as_of'] >= df['event_time']) &
                (df['received_at'] >= df['as_of'])
            ).mean()
            score -= (1 - valid_order) * 0.1

        return max(0.0, score)

    def _calculate_pipeline_completeness(self, results: Dict[str, Any]) -> float:
        """Calculate pipeline completeness score"""
        total_layers = 9
        completed_layers = 0

        layer_keys = [f"layer{i}" for i in range(1, 10)]
        for key in layer_keys:
            if key in results and results[key]:
                # Check if layer produced meaningful output
                layer_data = results[key]
                if any(v for v in layer_data.values() if isinstance(v, (int, float)) and v > 0):
                    completed_layers += 1

        return completed_layers / total_layers

    def _save_test_results(self, scenario: str, results: Dict[str, Any]):
        """Save test results to file"""
        result_file = self.test_dir / f"test_results_{scenario}.json"
        with open(result_file, 'w', encoding='utf-8') as f:
            # Convert non-serializable objects
            serializable_results = self._make_serializable(results)
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)

    def _make_serializable(self, obj):
        """Make object JSON serializable"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        elif hasattr(obj, '__dict__'):
            return self._make_serializable(obj.__dict__)
        else:
            return str(obj)

    def run_comprehensive_test_suite(self) -> Dict[str, Any]:
        """Run comprehensive test suite across multiple scenarios"""

        scenarios = [
            "normal",
            "missing_data",
            "outliers",
            "long_lags",
            "schema_issues",
            "all_issues",
            "large_scale"
        ]

        logger.info(f"🚀 Starting comprehensive test suite with {len(scenarios)} scenarios")

        suite_results = {}
        for scenario in scenarios:
            try:
                result = self.run_scenario_test(scenario)
                suite_results[scenario] = result
                status = "✅" if result['status'] == 'PASSED' else "❌"
                logger.info(f"{status} Scenario {scenario}: {result['status']}")
            except Exception as e:
                logger.error(f"Scenario {scenario} failed: {e}")
                suite_results[scenario] = {"status": "ERROR", "error": str(e)}

        # Generate summary report
        summary = self._generate_test_summary(suite_results)
        summary_file = self.test_dir / "test_suite_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info("📋 Test suite completed. Summary saved to test_suite_summary.json")
        return summary

    def _generate_test_summary(self, suite_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive test summary"""

        total_scenarios = len(suite_results)
        passed_scenarios = len([r for r in suite_results.values() if r.get('status') == 'PASSED'])
        failed_scenarios = total_scenarios - passed_scenarios

        # Aggregate pipeline metrics
        pipeline_metrics = {}
        for scenario, result in suite_results.items():
            if result.get('status') == 'PASSED' and 'pipeline_results' in result:
                for layer, metrics in result['pipeline_results'].items():
                    if layer not in pipeline_metrics:
                        pipeline_metrics[layer] = []
                    pipeline_metrics[layer].append(metrics)

        # Calculate averages
        avg_metrics = {}
        for layer, metrics_list in pipeline_metrics.items():
            if metrics_list:
                avg_metrics[layer] = {}
                for key in metrics_list[0].keys():
                    values = [m.get(key, 0) for m in metrics_list if isinstance(m.get(key), (int, float))]
                    if values:
                        avg_metrics[layer][key] = sum(values) / len(values)

        return {
            "test_summary": {
                "total_scenarios": total_scenarios,
                "passed_scenarios": passed_scenarios,
                "failed_scenarios": failed_scenarios,
                "success_rate": passed_scenarios / total_scenarios if total_scenarios > 0 else 0
            },
            "average_pipeline_metrics": avg_metrics,
            "scenario_results": suite_results,
            "generated_at": datetime.now().isoformat(),
            "recommendations": self._generate_recommendations(suite_results)
        }

    def _generate_recommendations(self, suite_results: Dict[str, Any]) -> List[str]:
        """Generate test recommendations based on results"""
        recommendations = []

        failed_scenarios = [s for s, r in suite_results.items() if r.get('status') != 'PASSED']
        if failed_scenarios:
            recommendations.append(f"Fix pipeline issues in scenarios: {', '.join(failed_scenarios)}")

        # Check for performance issues in large scale test
        large_scale = suite_results.get('large_scale', {})
        if large_scale.get('status') == 'PASSED':
            recommendations.append("Pipeline handles large datasets successfully")

        # Check data quality robustness
        robust_scenarios = ['missing_data', 'outliers', 'schema_issues', 'all_issues']
        robust_results = [suite_results.get(s, {}).get('status') for s in robust_scenarios]
        if all(r == 'PASSED' for r in robust_results):
            recommendations.append("Pipeline demonstrates good robustness to data quality issues")
        else:
            recommendations.append("Improve pipeline robustness for data quality issues")

        return recommendations


def main():
    """Run the comprehensive test suite"""

    # Setup test directory
    test_dir = Path("/Users/fengzhi/Downloads/git2/analysis_v2/other/test_results")
    test_dir.mkdir(exist_ok=True)

    # Initialize test suite
    test_suite = PipelineTestSuite(test_dir)

    # Run comprehensive tests
    summary = test_suite.run_comprehensive_test_suite()

    # Print summary
    print("\n" + "="*60)
    print("🧪 COMPREHENSIVE PIPELINE TEST SUITE RESULTS")
    print("="*60)
    print(f"Total Scenarios: {summary['test_summary']['total_scenarios']}")
    print(f"Passed: {summary['test_summary']['passed_scenarios']}")
    print(f"Failed: {summary['test_summary']['failed_scenarios']}")
    print(".1f")

    print("\n📊 Average Pipeline Metrics:")
    for layer, metrics in summary['average_pipeline_metrics'].items():
        print(f"  {layer}: {metrics}")

    print("\n💡 Recommendations:")
    for rec in summary['recommendations']:
        print(f"  • {rec}")

    print(f"\n📁 Detailed results saved to: {test_dir}")
    print("="*60)


if __name__ == "__main__":
    main()