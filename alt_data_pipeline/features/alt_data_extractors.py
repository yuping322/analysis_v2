"""
Layer 4: Feature Engineering

Transforms raw alternative data into alpha signals through
statistical transformations, normalization, and signal extraction.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union, Tuple
import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class FeatureMetadata:
    """Metadata for a feature"""
    name: str
    description: str
    data_type: str
    transformation: str
    parameters: Dict[str, Any]
    robustness_checks: List[str]


class FeatureExtractor(ABC):
    """
    Base class for feature extractors.

    Each alternative data source should have its own feature extractor
    that understands the raw data structure and extracts meaningful signals.
    """

    source_name: str
    feature_names: List[str]

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

    @abstractmethod
    def extract(
        self,
        pit_df: pd.DataFrame,
        lookback_days: int = 90,
    ) -> pd.DataFrame:
        """
        Extract features from PIT-corrected data.

        Args:
            pit_df: Point-in-Time corrected data panel
            lookback_days: Historical lookback window for feature calculation

        Returns:
            DataFrame with columns: entity_id, date, feature_value
            One row per entity per date per feature
        """
        pass

    def get_feature_metadata(self) -> Dict[str, FeatureMetadata]:
        """Get metadata for all features produced by this extractor"""
        return {}

    def transform_to_zscore(
        self,
        series: pd.Series,
        window: int = 252,
        min_periods: int = 60
    ) -> pd.Series:
        """Rolling Z-score normalization"""
        # Adjust min_periods if series is too short
        effective_min_periods = min(min_periods, len(series))
        effective_window = min(window, len(series))

        mean = series.rolling(window=effective_window, min_periods=effective_min_periods).mean()
        std = series.rolling(window=effective_window, min_periods=effective_min_periods).std()
        return (series - mean) / std.replace(0, np.nan)

    def robust_winsorize(
        self,
        series: pd.Series,
        method: str = "mad",
        n_mad: float = 3.0,
        pct_bounds: Tuple[float, float] = (0.01, 0.99),
    ) -> pd.Series:
        """
        Robust winsorization to handle outliers

        Args:
            series: Input series
            method: "mad" (Median Absolute Deviation) or "percentile"
            n_mad: Number of MADs for clipping (if method="mad")
            pct_bounds: Percentile bounds (if method="percentile")
        """
        if method == "mad":
            median = series.median()
            mad = (series - median).abs().median()
            lower = median - n_mad * 1.4826 * mad  # 1.4826 makes MAD consistent with std for normal data
            upper = median + n_mad * 1.4826 * mad
        else:
            lower = series.quantile(pct_bounds[0])
            upper = series.quantile(pct_bounds[1])

        return series.clip(lower=lower, upper=upper)

    def calculate_rolling_stats(
        self,
        series: pd.Series,
        windows: List[int],
        stats: List[str] = None
    ) -> pd.DataFrame:
        """
        Calculate rolling statistics

        Args:
            series: Input series
            windows: Rolling window sizes
            stats: Statistics to calculate ("mean", "std", "skew", "kurtosis")

        Returns:
            DataFrame with rolling statistics
        """
        if stats is None:
            stats = ["mean", "std"]

        results = {}
        for window in windows:
            for stat in stats:
                if stat == "mean":
                    results[f"rolling_{window}_mean"] = series.rolling(window).mean()
                elif stat == "std":
                    results[f"rolling_{window}_std"] = series.rolling(window).std()
                elif stat == "skew":
                    results[f"rolling_{window}_skew"] = series.rolling(window).skew()
                elif stat == "kurtosis":
                    results[f"rolling_{window}_kurtosis"] = series.rolling(window).kurt()

        return pd.DataFrame(results)


class SatelliteImageryExtractor(FeatureExtractor):
    """
    Feature extractor for satellite imagery data.

    Extracts signals from parking lot occupancy, economic activity indicators.
    """

    source_name = "satellite_imagery"
    feature_names = [
        "parking_occupancy_zscore",
        "parking_occupancy_momentum",
        "parking_occupancy_volatility"
    ]

    def extract(
        self,
        pit_df: pd.DataFrame,
        lookback_days: int = 90,
    ) -> pd.DataFrame:
        """Extract features from satellite imagery data"""
        if pit_df.empty:
            return pd.DataFrame()

        # Assume pit_df has columns: entity_id, date, raw_value
        # raw_value contains occupancy_rate and other metrics

        # Extract occupancy rate from raw_value
        features_list = []

        for entity in pit_df['entity_id'].unique():
            entity_data = pit_df[pit_df['entity_id'] == entity].copy()

            # Extract occupancy rate time series
            occupancy_series = entity_data.apply(
                lambda row: row['raw_value'].get('occupancy_rate', np.nan)
                if isinstance(row['raw_value'], dict) else np.nan,
                axis=1
            )

            if occupancy_series.isna().all():
                continue

            # Create time series with proper dates
            dates = pd.to_datetime(entity_data['date'])
            occupancy_ts = pd.Series(occupancy_series.values, index=dates)

            # Feature 1: Z-score normalized occupancy
            occupancy_zscore = self.transform_to_zscore(occupancy_ts, window=min(252, len(occupancy_ts)))

            # Feature 2: Momentum (YoY change)
            occupancy_momentum = occupancy_ts / occupancy_ts.shift(252) - 1

            # Feature 3: Rolling volatility
            occupancy_volatility = occupancy_ts.rolling(30).std() / occupancy_ts.rolling(252).mean()

            # Combine features
            feature_df = pd.DataFrame({
                'entity_id': entity,
                'date': dates,
                'parking_occupancy_zscore': occupancy_zscore,
                'parking_occupancy_momentum': occupancy_momentum,
                'parking_occupancy_volatility': occupancy_volatility
            })

            features_list.append(feature_df)

        if not features_list:
            return pd.DataFrame()

        # Concatenate all entities
        result = pd.concat(features_list, ignore_index=True)

        # Melt to long format (one row per entity-date-feature)
        result = result.melt(
            id_vars=['entity_id', 'date'],
            value_vars=self.feature_names,
            var_name='feature_name',
            value_name='feature_value'
        )

        return result.dropna(subset=['feature_value'])


class CreditCardExtractor(FeatureExtractor):
    """
    Feature extractor for credit card transaction data.

    Extracts spending pattern signals and economic activity indicators.
    """

    source_name = "credit_card"
    feature_names = [
        "spending_yoy_growth",
        "spending_volatility",
        "spending_category_diversity",
        "transaction_frequency_zscore"
    ]

    def extract(
        self,
        pit_df: pd.DataFrame,
        lookback_days: int = 90,
    ) -> pd.DataFrame:
        """Extract features from credit card data"""
        if pit_df.empty:
            return pd.DataFrame()

        features_list = []

        for entity in pit_df['entity_id'].unique():
            entity_data = pit_df[pit_df['entity_id'] == entity].copy()

            # Extract metrics from raw_value
            def extract_metric(row, key, default=np.nan):
                if isinstance(row['raw_value'], dict):
                    return row['raw_value'].get(key, default)
                return default

            # Total spending time series
            spending_series = entity_data.apply(
                lambda row: extract_metric(row, 'total_spending'), axis=1
            )

            # Transaction count
            transaction_series = entity_data.apply(
                lambda row: extract_metric(row, 'transaction_count'), axis=1
            )

            if spending_series.isna().all():
                continue

            dates = pd.to_datetime(entity_data['date'])
            spending_ts = pd.Series(spending_series.values, index=dates)
            transaction_ts = pd.Series(transaction_series.values, index=dates)

            # Feature 1: YoY spending growth
            spending_yoy = spending_ts / spending_ts.shift(252) - 1

            # Feature 2: Spending volatility (rolling std / mean)
            spending_volatility = (
                spending_ts.rolling(30).std() /
                spending_ts.rolling(252).mean().replace(0, np.nan)
            )

            # Feature 3: Transaction frequency z-score
            transaction_zscore = self.transform_to_zscore(transaction_ts, window=min(252, len(transaction_ts)))

            # Feature 4: Category diversity (simplified)
            # In practice, this would analyze spending across categories
            diversity_series = pd.Series(0.5, index=dates)  # Placeholder

            # Combine features
            feature_df = pd.DataFrame({
                'entity_id': entity,
                'date': dates,
                'spending_yoy_growth': spending_yoy,
                'spending_volatility': spending_volatility,
                'transaction_frequency_zscore': transaction_zscore,
                'spending_category_diversity': diversity_series
            })

            features_list.append(feature_df)

        if not features_list:
            return pd.DataFrame()

        result = pd.concat(features_list, ignore_index=True)

        # Melt to long format
        result = result.melt(
            id_vars=['entity_id', 'date'],
            value_vars=self.feature_names,
            var_name='feature_name',
            value_name='feature_value'
        )

        return result.dropna(subset=['feature_value'])


class NewsSentimentExtractor(FeatureExtractor):
    """
    Feature extractor for news sentiment data.

    Extracts sentiment signals and information flow indicators.
    """

    source_name = "news_sentiment"
    feature_names = [
        "sentiment_score_zscore",
        "sentiment_momentum",
        "news_volume_zscore",
        "buzz_intensity"
    ]

    def extract(
        self,
        pit_df: pd.DataFrame,
        lookback_days: int = 90,
    ) -> pd.DataFrame:
        """Extract features from news sentiment data"""
        if pit_df.empty:
            return pd.DataFrame()

        features_list = []

        for entity in pit_df['entity_id'].unique():
            entity_data = pit_df[pit_df['entity_id'] == entity].copy()

            def extract_metric(row, key, default=np.nan):
                if isinstance(row['raw_value'], dict):
                    return row['raw_value'].get(key, default)
                return default

            # Sentiment score
            sentiment_series = entity_data.apply(
                lambda row: extract_metric(row, 'sentiment_score'), axis=1
            )

            # News volume
            volume_series = entity_data.apply(
                lambda row: extract_metric(row, 'news_volume'), axis=1
            )

            # Buzz intensity
            buzz_series = entity_data.apply(
                lambda row: extract_metric(row, 'buzz_intensity'), axis=1
            )

            if sentiment_series.isna().all():
                continue

            dates = pd.to_datetime(entity_data['date'])
            sentiment_ts = pd.Series(sentiment_series.values, index=dates)
            volume_ts = pd.Series(volume_series.values, index=dates)
            buzz_ts = pd.Series(buzz_series.values, index=dates)

            # Feature 1: Sentiment z-score
            sentiment_zscore = self.transform_to_zscore(sentiment_ts, window=min(252, len(sentiment_ts)))

            # Feature 2: Sentiment momentum (short-term vs long-term)
            short_term = sentiment_ts.rolling(5).mean()
            long_term = sentiment_ts.rolling(20).mean()
            sentiment_momentum = short_term - long_term

            # Feature 3: News volume z-score
            volume_zscore = self.transform_to_zscore(volume_ts, window=min(252, len(volume_ts)))

            # Feature 4: Buzz intensity (pass through)
            buzz_intensity = buzz_ts

            # Combine features
            feature_df = pd.DataFrame({
                'entity_id': entity,
                'date': dates,
                'sentiment_score_zscore': sentiment_zscore,
                'sentiment_momentum': sentiment_momentum,
                'news_volume_zscore': volume_zscore,
                'buzz_intensity': buzz_intensity
            })

            features_list.append(feature_df)

        if not features_list:
            return pd.DataFrame()

        result = pd.concat(features_list, ignore_index=True)

        # Melt to long format
        result = result.melt(
            id_vars=['entity_id', 'date'],
            value_vars=self.feature_names,
            var_name='feature_name',
            value_name='feature_value'
        )

        return result.dropna(subset=['feature_value'])


class FeatureEngineeringPipeline:
    """
    Pipeline for orchestrating feature extraction across multiple sources
    """

    def __init__(self, extractors: Optional[Dict[str, FeatureExtractor]] = None):
        self.extractors = extractors or {}
        self._register_default_extractors()

    def _register_default_extractors(self):
        """Register default extractors for common data sources"""
        self.extractors.update({
            "satellite_imagery": SatelliteImageryExtractor(),
            "credit_card": CreditCardExtractor(),
            "news_sentiment": NewsSentimentExtractor(),
        })

    def register_extractor(self, source_name: str, extractor: FeatureExtractor):
        """Register a custom feature extractor"""
        self.extractors[source_name] = extractor

    def extract_features(
        self,
        pit_data: Dict[str, pd.DataFrame],
        lookback_days: int = 90
    ) -> pd.DataFrame:
        """
        Extract features from multiple PIT-corrected data sources

        Args:
            pit_data: Dictionary of source_name -> PIT DataFrame
            lookback_days: Historical lookback window

        Returns:
            Unified features DataFrame (entity_id, date, feature_name, feature_value)
        """
        all_features = []

        for source_name, pit_df in pit_data.items():
            if source_name in self.extractors:
                extractor = self.extractors[source_name]
                try:
                    features = extractor.extract(pit_df, lookback_days)
                    if not features.empty:
                        features['source'] = source_name
                        all_features.append(features)
                        logger.info(f"Extracted {len(features)} features from {source_name}")
                except Exception as e:
                    logger.error(f"Feature extraction failed for {source_name}: {e}")
            else:
                logger.warning(f"No extractor registered for {source_name}")

        if not all_features:
            return pd.DataFrame()

        # Concatenate all features
        result = pd.concat(all_features, ignore_index=True)

        # Winsorize and normalize across universe
        result = self._post_process_features(result)

        return result

    def _post_process_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Post-processing: winsorization and cross-sectional normalization"""
        if features_df.empty:
            return features_df

        # Group by feature and date for cross-sectional processing
        processed_features = []

        for feature_name in features_df['feature_name'].unique():
            feature_data = features_df[features_df['feature_name'] == feature_name].copy()

            # Winsorize within each date
            def winsorize_group(group):
                values = group['feature_value']
                if len(values) > 10:  # Only winsorize if enough data
                    winsorized = self.robust_winsorize(values, method="percentile")
                    group['feature_value'] = winsorized
                return group

            feature_data = feature_data.groupby('date').apply(winsorize_group)

            # Cross-sectional rank normalization (optional)
            # feature_data['feature_value'] = feature_data.groupby('date')['feature_value'].rank(pct=True)

            processed_features.append(feature_data)

        return pd.concat(processed_features, ignore_index=True)

    def get_feature_universe(self) -> Dict[str, List[str]]:
        """Get all available features by source"""
        return {
            source: extractor.feature_names
            for source, extractor in self.extractors.items()
        }