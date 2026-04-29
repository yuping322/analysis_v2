"""
另类数据特征提取模块
"""

from .alt_data_extractors import (
    FeatureExtractor,
    SatelliteImageryExtractor,
    CreditCardExtractor,
    NewsSentimentExtractor,
    FeatureEngineeringPipeline,
)

__all__ = [
    "FeatureExtractor",
    "SatelliteImageryExtractor",
    "CreditCardExtractor",
    "NewsSentimentExtractor",
    "FeatureEngineeringPipeline",
]