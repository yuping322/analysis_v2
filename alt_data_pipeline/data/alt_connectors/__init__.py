"""
Alternative Data Connectors

This module provides unified interfaces for ingesting data from various
alternative data sources including satellite imagery, credit card transactions,
job postings, news sentiment, and comprehensive mock data for testing.
"""

from .base import AltDataConnector, BaseConnector, ValidationResult
from .examples import (
    SatelliteImageryConnector,
    CreditCardConnector,
    JobPostingConnector,
    NewsSentimentConnector,
)
from .mock_comprehensive import (
    ComprehensiveMockDataSource,
    generate_test_dataset,
    create_scenario_configs
)
from .real_akshare import (
    NewsSentimentConnector,
    ConsumerSentimentConnector,
    ShippingIndexConnector,
    IndustryFlowConnector,
    RealDataPipelineTest
)

__all__ = [
    "AltDataConnector",
    "BaseConnector",
    "ValidationResult",
    "SatelliteImageryConnector",
    "CreditCardConnector",
    "JobPostingConnector",
    "NewsSentimentConnector",
    "ComprehensiveMockDataSource",
    "generate_test_dataset",
    "create_scenario_configs",
]