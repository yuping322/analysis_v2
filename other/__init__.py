"""
Alternative Data Factor Generation Pipeline

A comprehensive 9-layer pipeline for processing alternative data sources
into production-ready quantitative factors for systematic trading strategies.

Layers:
0. Data Source Connectors - Unified interface for various alt data providers
1. Raw Lake Storage - Immutable data lake with schema validation
2. Point-in-Time Correction - PIT snapshot building with publication lag handling
3. Multi-frequency Alignment - Forward-fill and trading calendar alignment
4. Feature Engineering - Signal extraction and transformation
5. Factor Neutralization - Market/industry/style factor orthogonalization
6. Quality Gate - IC analysis, FDR correction, and validation
7. Backtesting Validation - Walk-forward framework with transaction costs
8. Factor Library Management - Metadata, versioning, and registry
9. Production Monitoring - IC decay detection and alerting

Design Principles:
- Immutability First: Raw data is never modified, all transformations create new versions
- PIT Strict: Backtests use only data available at simulation time
- Schema-on-Write: Strict validation at ingestion time
- Lineage Tracking: Every factor value traceable to original data
- Idempotent Pipeline: Re-running any stage produces identical results
- Fail-Fast: Quality issues block downstream processing
"""

__version__ = "1.0.0"
__author__ = "Quant Research Team"