"""
Feature Engineering Layer

Transforms raw alternative data into alpha signals through
statistical transformations and signal extraction.
"""

from .extractor import (
    FeatureExtractor,
    SatelliteImageryExtractor,
    CreditCardExtractor,
    NewsSentimentExtractor,
    FeatureEngineeringPipeline,
    FeatureMetadata
)

__all__ = [
    "FeatureExtractor",
    "SatelliteImageryExtractor",
    "CreditCardExtractor",
    "NewsSentimentExtractor",
    "FeatureEngineeringPipeline",
    "FeatureMetadata",
]