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
from .connectors import SatelliteImageryConnector
from .lake import RawLakeStorage
from .pit import PITCorrector, DEFAULT_PIT_CONFIGS
from .alignment import FrequencyAlignmentPipeline, DEFAULT_ALIGNMENT_CONFIGS
from .features import FeatureEngineeringPipeline
from .neutralization import FactorNeutralizer
from .quality import QualityGate
from .backtest import WalkForwardBacktester, BacktestValidationPipeline
from .library import FactorRegistry, FactorMetadata
from .monitoring import FactorMonitor, log_alert_handler


def run_complete_pipeline():
    """
    Run the complete alternative data factor pipeline

    This example processes satellite imagery data through all 9 layers
    to produce production-ready factors.
    """

    # Configuration
    project_root = Path("/Users/fengzhi/Downloads/git2/analysis_v2/other")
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
    lake = RawLakeStorage(lake_path)
    result = lake.ingest_data(connector, start_date.date(), end_date.date())
    print(f"✓ Ingested {result.records_ingested} records")

    # Retrieve raw data for processing
    raw_df = lake.query_raw_data("satellite_imagery", start_date.date(), end_date.date())
    print(f"✓ Retrieved {len(raw_df)} raw records")

    # Layer 2: Point-in-Time Correction
    print("\n⏰ Layer 2: Point-in-Time Correction")
    pit_corrector = PITCorrector(DEFAULT_PIT_CONFIGS)
    pit_panel = pit_corrector.build_pit_panel(
        raw_df, start_date.date(), end_date.date(), "satellite_imagery"
    )
    print(f"✓ Built PIT panel with {len(pit_panel)} entity-date observations")

    # Layer 3: Multi-frequency Alignment
    print("\n📅 Layer 3: Multi-frequency Alignment")
    alignment_pipeline = FrequencyAlignmentPipeline(DEFAULT_ALIGNMENT_CONFIGS)
    aligned_data = {"satellite_imagery": pit_panel}
    aligned_data = alignment_pipeline.align_multiple_sources(aligned_data, DEFAULT_ALIGNMENT_CONFIGS)
    print(f"✓ Aligned data to daily frequency")

    # Layer 4: Feature Engineering
    print("\n🔧 Layer 4: Feature Engineering")
    feature_pipeline = FeatureEngineeringPipeline()
    features_df = feature_pipeline.extract_features({"satellite_imagery": aligned_data["satellite_imagery"]})
    print(f"✓ Extracted {len(features_df['feature_name'].unique())} features")

    # Layer 5: Factor Neutralization
    print("\n⚖️  Layer 5: Factor Neutralization")
    neutralizer = FactorNeutralizer()

    # Mock market data for neutralization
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

    print("✓ Neutralized factors against market and industry factors")

    # Layer 6: Quality Gate
    print("\n🚪 Layer 6: Quality Gate")
    quality_gate = QualityGate()

    # Mock returns data for quality assessment
    returns_data = pd.DataFrame({
        'entity_id': np.random.choice(entity_ids, 1000),
        'date': pd.date_range(start_date, end_date, periods=1000),
        'fwd_return': np.random.normal(0, 0.02, 1000)
    })

    quality_results = {}
    for feature_name, factor_panel in neutralized_factors.items():
        result = quality_gate.validate_factor(
            factor_panel.rename(columns={'neutralized_value': 'factor_value'}),
            returns_data,
            feature_name
        )
        quality_results[feature_name] = result
        print(f"✓ {feature_name}: {result.status.value}")

    # Layer 7: Backtesting Validation
    print("\n📊 Layer 7: Backtesting Validation")
    backtester = WalkForwardBacktester()
    validation_pipeline = BacktestValidationPipeline(backtester)

    backtest_results = validation_pipeline.validate_factors(
        neutralized_factors,
        returns_data,
        start_date,
        end_date
    )

    for factor_name, result in backtest_results.items():
        backtest = result['backtest_result']
        if 'sharpe_ratio' in backtest:
            print(f"✓ {factor_name}: Sharpe {backtest['sharpe_ratio']:.2f}")

    # Layer 8: Factor Library Management
    print("\n📚 Layer 8: Factor Library Management")
    registry = FactorRegistry(registry_path)

    for feature_name, quality_result in quality_results.items():
        if quality_result.status.name == 'PASSED':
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
        for factor_name in neutralized_factors.keys()
    }

    alerts = []
    for factor_name, data in monitoring_data.items():
        factor_alerts = monitor.run_comprehensive_monitoring(factor_name, data)
        alerts.extend(factor_alerts)

    print(f"✓ Monitoring complete, {len(alerts)} alerts generated")

    print("\n" + "=" * 60)
    print("✅ Alternative Data Factor Pipeline Complete!")
    print("\n📋 Summary:")
    print(f"   • Processed {result.records_ingested} raw data points")
    print(f"   • Generated {len(features_df['feature_name'].unique())} factors")
    print(f"   • {len([r for r in quality_results.values() if r.status.name == 'PASSED'])} factors passed quality gate")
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
    data_dir = Path("/Users/fengzhi/Downloads/git2/analysis_v2/other/data")
    data_dir.mkdir(exist_ok=True)

    # Run the complete pipeline
    results = run_complete_pipeline()

    print("\n🎯 Pipeline execution completed successfully!")
    print("Check the /data directory for stored results and factor registry.")