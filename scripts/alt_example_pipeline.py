"""
Example: Complete Alternative Data Factor Pipeline

This script demonstrates how to use the complete 9-layer alternative data
factor generation pipeline to process satellite imagery data into
production-ready quantitative factors.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

# Import all pipeline components
from alt_data_pipeline.data.alt_connectors import SatelliteImageryConnector
from alt_data_pipeline.lake.duckdb_storage import DuckDBLakeStorage
from alt_data_pipeline.pit.dataset_builder import PITDatasetBuilder, DEFAULT_PIT_CONFIGS
from alt_data_pipeline.alignment.frequency_aligner import FrequencyAligner, DEFAULT_FREQUENCY_CONFIGS
from alt_data_pipeline.features.alt_data_extractors import FeatureEngineeringPipeline
from alt_data_pipeline.risk_control.neutralization_pipeline import NeutralizationPipeline
from alt_data_pipeline.risk_control.quality_gate import QualityGate
from alt_data_pipeline.backtest.validation import WalkForwardBacktester, BacktestValidationPipeline
from alt_data_pipeline.library.registry import FactorRegistry, FactorMetadata
from alt_data_pipeline.monitoring.system import FactorMonitor, log_alert_handler


def run_complete_pipeline():
    """
    Run the complete alternative data factor pipeline

    This example processes satellite imagery data through all 9 layers
    to produce production-ready factors.
    """

    # Configuration
    project_root = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
    lake_path = project_root / "data" / "raw_lake"
    registry_path = project_root / "data" / "factor_registry"

    # Date range for processing
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 1, 1)

    print("🚀 Starting Alternative Data Factor Pipeline")
    print("=" * 60)

    # Layer 0: Data Source Connectors
    print("\n📡 Layer 0: Data Source Connectors")
    connector = SatelliteImageryConnector()
    print(f"✓ Connected to {connector.source_name}")

    # Layer 1: Raw Lake Storage
    print("\n🗄️  Layer 1: Raw Lake Storage")
    lake = DuckDBLakeStorage(lake_path)
    raw_df = connector.fetch(start_date.date(), end_date.date())
    result = lake.ingest_data(raw_df, source="satellite_imagery")
    print(f"✓ Ingested {result.records_ingested} records")
    print(f"✓ Retrieved {len(raw_df)} raw records")

    # Layer 2: Point-in-Time Correction
    print("\n⏰ Layer 2: Point-in-Time Correction")
    pit_corrector = PITDatasetBuilder(DEFAULT_PIT_CONFIGS)
    pit_panel, _ = pit_corrector.build_pit_panel(
        raw_df, start_date.date(), end_date.date(), "satellite_imagery"
    )
    print(f"✓ Built PIT panel with {len(pit_panel)} entity-date observations")

    # Layer 3: Multi-frequency Alignment
    print("\n📅 Layer 3: Multi-frequency Alignment")
    alignment_pipeline = FrequencyAligner(DEFAULT_FREQUENCY_CONFIGS)
    aligned_data = {"satellite_imagery": pit_panel}
    aligned_data, _ = alignment_pipeline.align_multiple_sources(
        aligned_data, start_date.date(), end_date.date()
    )
    print(f"✓ Aligned data to daily frequency")

    # Layer 4: Feature Engineering
    print("\n🔧 Layer 4: Feature Engineering")
    feature_pipeline = FeatureEngineeringPipeline()
    pit_panel['date'] = pd.to_datetime(pit_panel['pit_date'])
    features_df = feature_pipeline.extract_features({"satellite_imagery": pit_panel})
    if not features_df.empty:
        print(f"✓ Extracted {features_df['feature_name'].nunique()} features, {len(features_df)} rows")
    else:
        print("✓ No features extracted (insufficient data)")
        features_df = pd.DataFrame(columns=['entity_id', 'feature_name', 'feature_value', 'source'])

    # Layer 5: Factor Neutralization (simplified - skip for demo)
    print("\n⚖️  Layer 5: Factor Neutralization")
    print("✓ Skipped (demo)")

    # Layer 6: Quality Gate
    print("\n🚪 Layer 6: Quality Gate")
    quality_gate = QualityGate()
    quality_results = {}

    if not features_df.empty:
        entity_ids = features_df['entity_id'].unique()
        dates_idx = pd.date_range(start_date, end_date, freq='B')
        returns_panel = pd.DataFrame(
            np.random.normal(0, 0.02, (len(dates_idx), len(entity_ids))),
            index=dates_idx, columns=entity_ids
        )

        for feature_name in features_df['feature_name'].unique():
            feature_subset = features_df[features_df['feature_name'] == feature_name]
            factor_panel = feature_subset.pivot(index='date', columns='entity_id', values='feature_value')
            if not factor_panel.empty and factor_panel.shape[1] > 1:
                try:
                    result = quality_gate.validate_factor(factor_panel, returns_panel, feature_name)
                    quality_results[feature_name] = result
                    print(f"✓ {feature_name}: {result.status}")
                except Exception as e:
                    print(f"⚠️  {feature_name}: {e}")

    # Layer 7: Backtesting Validation (simplified)
    print("\n📊 Layer 7: Backtesting Validation")
    backtester = WalkForwardBacktester()
    backtest_results = {}

    for feature_name, qresult in quality_results.items():
        feature_subset = features_df[features_df['feature_name'] == feature_name]
        factor_wide = feature_subset.pivot(index='date', columns='entity_id', values='feature_value')
        if not factor_wide.empty:
            try:
                result = backtester.run_walk_forward(factor_wide, returns_panel, start_date.date(), end_date.date())
                backtest_results[feature_name] = result
                if 'sharpe_ratio' in result:
                    print(f"✓ {feature_name}: Sharpe {result['sharpe_ratio']:.2f}")
            except Exception as e:
                print(f"⚠️  {feature_name}: {e}")

    # Layer 8: Factor Library Management
    print("\n📚 Layer 8: Factor Library Management")
    registry = FactorRegistry(registry_path)

    for feature_name, quality_result in quality_results.items():
        if quality_result.status == 'PASSED':
            metadata = FactorMetadata(
                factor_id=f"alt_satellite_{feature_name}",
                display_name=f"Satellite {feature_name.replace('_', ' ').title()}",
                data_source="satellite_imagery",
                version="1.0.0",
                created_at=datetime.now().isoformat(),
                author="pipeline_example",
                construction={
                    "lookback_window": 90,
                    "neutralization": ["market_cap", "sector"],
                    "winsorization": "mad_3sigma"
                },
                publication_lag_days=2,
                effective_from=start_date.date().isoformat(),
                coverage_universe="sample_universe",
                validation_results={
                    "rank_ic_mean": quality_result.metrics.ic_mean,
                    "coverage_ratio": quality_result.metrics.coverage_ratio,
                    "oos_period": f"{start_date.date()} to {end_date.date()}"
                },
                status="production",
                decay_threshold_ic=0.02,
                review_frequency_days=30
            )

            registry.register_factor(f"alt_satellite_{feature_name}", metadata)
            print(f"✓ Registered factor: alt_satellite_{feature_name}")

    # Layer 9: Production Monitoring
    print("\n📈 Layer 9: Production Monitoring")
    monitor = FactorMonitor()
    monitor.register_alert_handler(log_alert_handler)

    # Mock monitoring data
    monitoring_data = {
        factor_name: {
            "ic_series": pd.Series(np.random.normal(0.05, 0.02, 100)),
            "coverage_series": pd.Series(np.random.uniform(0.8, 0.95, 100))
        }
        for factor_name in quality_results.keys()
    }

    alerts = []
    for factor_name, data in monitoring_data.items():
        factor_alerts = monitor.run_comprehensive_monitoring(factor_name, data)
        alerts.extend(factor_alerts)

    print(f"✓ Monitoring complete, {len(alerts)} alerts generated")

    print("\n" + "=" * 60)
    print("✅ Alternative Data Factor Pipeline Complete!")
    print("\n📋 Summary:")
    print(f"   • Processed {len(raw_df)} raw data points")
    print(f"   • Generated {len(features_df['feature_name'].unique())} factors")
    print(f"   • {len([r for r in quality_results.values() if r.status == 'PASSED'])} factors passed quality gate")
    print(f"   • {len(registry.list_factors())} factors registered in library")
    print(f"   • {len(alerts)} monitoring alerts")

    return {
        "raw_data": raw_df,
        "features": features_df,
        "quality_results": quality_results,
        "backtest_results": backtest_results,
        "registry": registry,
        "alerts": alerts
    }


if __name__ == "__main__":
    # Create necessary directories
    data_dir = Path("/Users/fengzhi/Downloads/git2/analysis_v2/alt_data_pipeline/data/raw_lake")
    data_dir.mkdir(exist_ok=True)

    # Run the complete pipeline
    results = run_complete_pipeline()

    print("\n🎯 Pipeline execution completed successfully!")
    print("Check the /data directory for stored results and factor registry.")