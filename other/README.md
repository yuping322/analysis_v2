# Alternative Data Factor Generation Pipeline

A comprehensive 9-layer pipeline for processing alternative data sources into production-ready quantitative factors for systematic trading strategies.

## Architecture Overview

This pipeline implements the industrial-grade alternative data processing framework described in the design document. It consists of 9 layers that transform raw alternative data into validated, neutralized, and monitored quantitative factors.

```
┌─────────────────────────────────────────────────────────────────┐
│                    Alternative Data Factor Pipeline               │
├──────────┬──────────┬──────────┬──────────┬──────────┬──────────┤
│ Layer 0  │ Layer 1  │ Layer 2  │ Layer 3  │ Layer 4  │ Layer 5  │
│ Data     │ Raw Lake │ PIT      │ Frequency│ Feature  │ Factor   │
│ Sources  │ Storage  │ Correction│Alignment│Engineering│Neutralization│
├──────────┴──────────┴──────────┴──────────┴──────────┴──────────┤
│               ↓ Quality Gate (Layer 6)                          │
├──────────┬──────────┬──────────┬──────────┬──────────┬──────────┤
│ Layer 6  │ Layer 7  │ Layer 8  │ Layer 9  │          │          │
│ Quality  │ Backtest │ Factor   │ Production│          │          │
│ Gate     │ Validation│Library  │ Monitoring│          │          │
└──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘
```

## Key Design Principles

- **Immutability First**: Raw data is never modified, all transformations create new versions
- **PIT Strict**: Backtests use only historically available data
- **Schema-on-Write**: Strict validation at ingestion time
- **Lineage Tracking**: Every factor value traceable to original data
- **Idempotent Pipeline**: Re-running any stage produces identical results
- **Fail-Fast**: Quality issues block downstream processing

## Installation

```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2/other
pip install -r requirements.txt
```

## Quick Start

```python
from other.example_pipeline import run_complete_pipeline

# Run the complete pipeline with sample data
results = run_complete_pipeline()

# Access results
print(f"Generated {len(results['features']['feature_name'].unique())} factors")
print(f"Quality results: {results['quality_results']}")
```

## Layer-by-Layer Usage

### Layer 0: Data Source Connectors

```python
from other.connectors import SatelliteImageryConnector

# Create connector
connector = SatelliteImageryConnector()

# Fetch data
start_date = datetime(2023, 1, 1).date()
end_date = datetime(2024, 1, 1).date()
df = connector.fetch(start_date, end_date)

# Validate schema
validation = connector.validate_schema(df)
if validation.is_valid:
    print("Data validation passed")
```

### Layer 1: Raw Lake Storage

```python
from other.lake import RawLakeStorage

# Initialize storage
lake = RawLakeStorage("./data/raw_lake")

# Ingest data
result = lake.ingest_data(connector, start_date, end_date)
print(f"Ingested {result.records_ingested} records")

# Query data
raw_data = lake.query_raw_data("satellite_imagery", start_date, end_date)
```

### Layer 2: Point-in-Time Correction

```python
from other.pit import PITCorrector, DEFAULT_PIT_CONFIGS

# Initialize PIT corrector
pit_corrector = PITCorrector(DEFAULT_PIT_CONFIGS)

# Build PIT snapshot for a specific date
pit_snapshot = pit_corrector.build_pit_snapshot(
    raw_data, datetime(2023, 6, 1).date(), "satellite_imagery"
)
```

### Layer 3: Multi-frequency Alignment

```python
from other.alignment import FrequencyAlignmentPipeline, DEFAULT_ALIGNMENT_CONFIGS

# Initialize alignment pipeline
alignment_pipeline = FrequencyAlignmentPipeline()

# Align data to daily frequency
aligned_data = alignment_pipeline.align_multiple_sources(
    {"satellite_imagery": pit_panel},
    DEFAULT_ALIGNMENT_CONFIGS
)
```

### Layer 4: Feature Engineering

```python
from other.features import FeatureEngineeringPipeline

# Initialize feature engineering
feature_pipeline = FeatureEngineeringPipeline()

# Extract features
features_df = feature_pipeline.extract_features({
    "satellite_imagery": aligned_data["satellite_imagery"]
})
print(f"Extracted features: {features_df['feature_name'].unique()}")
```

### Layer 5: Factor Neutralization

```python
from other.neutralization import FactorNeutralizer

# Initialize neutralizer
neutralizer = FactorNeutralizer()

# Neutralize factors
factor_values = features_df.set_index('entity_id')['feature_value']
market_caps = pd.Series(...)  # Market cap data
industry_dummies = pd.DataFrame(...)  # Industry classifications

result = neutralizer.neutralize_factor(
    factor_values, market_caps, industry_dummies
)
print(f"Neutralization R²: {result.r_squared:.3f}")
```

### Layer 6: Quality Gate

```python
from other.quality import QualityGate

# Initialize quality gate
quality_gate = QualityGate()

# Validate factor
returns_data = pd.DataFrame(...)  # Forward returns data
result = quality_gate.validate_factor(
    factor_panel, returns_data, "my_factor"
)

if result.status.name == "PASSED":
    print("Factor passed quality gate!")
else:
    print("Failed checks:", result.failed_checks)
```

### Layer 7: Backtesting Validation

```python
from other.backtest import WalkForwardBacktester

# Initialize backtester
backtester = WalkForwardBacktester()

# Run walk-forward backtest
backtest_result = backtester.run_walk_forward(
    factor_panel, returns_data,
    start_date, end_date
)

print(f"Sharpe ratio: {backtest_result['sharpe_ratio']:.2f}")
print(f"Cost-adjusted Sharpe: {backtest_result['cost_adjusted_sharpe']:.2f}")
```

### Layer 8: Factor Library Management

```python
from other.library import FactorRegistry, FactorMetadata

# Initialize registry
registry = FactorRegistry("./data/factor_registry")

# Create factor metadata
metadata = FactorMetadata(
    factor_id="alt_satellite_occupancy_zscore",
    display_name="Satellite Parking Occupancy Z-Score",
    data_source="satellite_imagery",
    version="1.0.0",
    created_at=datetime.now().isoformat(),
    author="quant_team",
    construction={"neutralization": ["market_cap", "sector"]},
    publication_lag_days=2,
    effective_from="2023-01-01",
    coverage_universe="SP500",
    validation_results={"rank_ic_mean": 0.05, "coverage_ratio": 0.91},
    status="production",
    decay_threshold_ic=0.02,
    review_frequency_days=30
)

# Register factor
registry.register_factor("alt_satellite_occupancy_zscore", metadata)
```

### Layer 9: Production Monitoring

```python
from other.monitoring import FactorMonitor, log_alert_handler

# Initialize monitor
monitor = FactorMonitor()
monitor.register_alert_handler(log_alert_handler)

# Run monitoring
monitoring_data = {
    "ic_series": pd.Series([0.05, 0.04, 0.03, ...]),  # IC time series
    "coverage_series": pd.Series([0.9, 0.91, 0.89, ...])  # Coverage time series
}

alerts = monitor.run_comprehensive_monitoring("my_factor", monitoring_data)
print(f"Generated {len(alerts)} alerts")
```

## Supported Data Sources

- **Satellite Imagery**: Parking lot occupancy, economic activity indicators
- **Credit Card Transactions**: Consumer spending patterns, economic indicators
- **Job Postings**: Hiring activity, labor market conditions
- **News Sentiment**: News sentiment scores, information flow
- **Custom Sources**: Extensible framework for additional data types

## Configuration

Key configuration files and parameters:

- `DEFAULT_PIT_CONFIGS`: Publication lag configurations for different data sources
- `DEFAULT_ALIGNMENT_CONFIGS`: Frequency alignment strategies
- Quality gate thresholds in `QualityGate`
- Transaction cost models in `TransactionCostModel`

## Monitoring and Alerting

The pipeline includes comprehensive monitoring:

- **IC Decay Detection**: Automatic alerts when factor predictive power decays
- **Coverage Monitoring**: Alerts for significant drops in factor coverage
- **Distribution Drift**: Statistical tests for changes in factor distributions
- **Turnover Anomalies**: Detection of abnormal trading activity

## Best Practices

1. **Always use PIT correction** for backtesting to avoid future data leakage
2. **Apply FDR correction** when testing multiple factors simultaneously
3. **Monitor factors continuously** in production for decay and drift
4. **Maintain data lineage** for auditability and reproducibility
5. **Use walk-forward validation** instead of full-sample backtests

## Performance Considerations

- **Memory Usage**: Process data in chunks for large datasets
- **Parallel Processing**: Use multiple cores for batch factor computation
- **Storage Optimization**: Use Parquet/Delta format for efficient storage
- **Caching**: Cache intermediate results to speed up re-runs

## Troubleshooting

**Common Issues:**

1. **PIT leakage**: Ensure all data sources have proper lag configurations
2. **Low IC**: Check feature engineering and data quality
3. **Over-neutralization**: Balance between removing bias and preserving signal
4. **Data drift**: Monitor distributions and update models as needed

**Debug Mode:**

```python
import logging
logging.basicConfig(level=logging.DEBUG)
# Run pipeline with debug logging enabled
```

## Contributing

When adding new data sources or features:

1. Implement appropriate connector in `connectors/`
2. Add PIT configuration to `DEFAULT_PIT_CONFIGS`
3. Create feature extractor in `features/`
4. Update alignment configurations if needed
5. Add comprehensive tests
6. Update documentation

## License

This pipeline is designed for internal quantitative research use.