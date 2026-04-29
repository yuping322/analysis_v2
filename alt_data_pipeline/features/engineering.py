"""
Feature Engineering Module - Core Algorithm Layer

Advanced feature engineering with:
- Signal transformation patterns (YoY, momentum, zscore, etc.)
- Time-series features (rolling stats, lags, autocorrelation)
- Feature selection and dimensionality reduction (PCA/ICA)
- Domain-specific extractors (Financials, Macro, News)
- Feature registry and metadata tracking
"""

from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Any, Tuple, Union, Callable
import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import sklearn.decomposition as sk_decomp
import sklearn.preprocessing as sk_preproc
import sklearn.feature_selection as sk_select
from scipy import stats

logger = logging.getLogger(__name__)

@dataclass
class FeatureMetadata:
    """Metadata for feature tracking"""
    name: str
    source: str
    transformation: str
    parameters: Dict[str, Any]
    created_at: datetime = field(default_factory=datetime.now)
    version: str = "1.0"
    description: str = ""
    data_type: str = "numeric"

@dataclass
class FeatureRegistry:
    """Registry for feature metadata"""
    features: Dict[str, FeatureMetadata] = field(default_factory=dict)

    def register(self, metadata: FeatureMetadata):
        """Register a new feature"""
        self.features[metadata.name] = metadata

    def get(self, name: str) -> Optional[FeatureMetadata]:
        """Get feature metadata"""
        return self.features.get(name)

    def list_by_source(self, source: str) -> List[FeatureMetadata]:
        """List features by source"""
        return [meta for meta in self.features.values() if meta.source == source]

class SignalTransformer(ABC):
    """Abstract base class for signal transformations"""

    @abstractmethod
    def transform(self, series: pd.Series, **kwargs) -> pd.Series:
        """Transform input series"""
        pass

    @abstractmethod
    def get_metadata(self) -> FeatureMetadata:
        """Get transformation metadata"""
        pass

class YoYTransformer(SignalTransformer):
    """Year-over-Year growth transformation"""

    def transform(self, series: pd.Series, periods: int = 252, **kwargs) -> pd.Series:
        """Calculate YoY growth"""
        return series.pct_change(periods=periods)

    def get_metadata(self) -> FeatureMetadata:
        return FeatureMetadata(
            name="yoy_growth",
            source="generic",
            transformation="pct_change",
            parameters={"periods": 252},
            description="Year-over-year percentage change"
        )

class MomentumTransformer(SignalTransformer):
    """Momentum transformation"""

    def transform(self, series: pd.Series, window: int = 20, **kwargs) -> pd.Series:
        """Calculate momentum (recent return)"""
        return series.pct_change(window)

    def get_metadata(self) -> FeatureMetadata:
        return FeatureMetadata(
            name="momentum",
            source="generic",
            transformation="momentum",
            parameters={"window": 20},
            description="Short-term momentum (return over window)"
        )

class ZScoreTransformer(SignalTransformer):
    """Z-score normalization"""

    def transform(self, series: pd.Series, window: int = 252, **kwargs) -> pd.Series:
        """Calculate rolling z-score"""
        rolling_mean = series.rolling(window=window).mean()
        rolling_std = series.rolling(window=window).std()
        return (series - rolling_mean) / rolling_std

    def get_metadata(self) -> FeatureMetadata:
        return FeatureMetadata(
            name="zscore",
            source="generic",
            transformation="zscore",
            parameters={"window": 252},
            description="Rolling z-score normalization"
        )

class TimeSeriesFeatureExtractor:
    """Extract time-series based features"""

    def __init__(self, registry: FeatureRegistry):
        self.registry = registry

    def rolling_statistics(
        self,
        series: pd.Series,
        windows: List[int] = [20, 60, 252],
        stats: List[str] = ['mean', 'std', 'skew', 'kurtosis']
    ) -> pd.DataFrame:
        """Calculate rolling statistics"""
        features = {}

        for window in windows:
            for stat in stats:
                if stat == 'mean':
                    feature = series.rolling(window).mean()
                elif stat == 'std':
                    feature = series.rolling(window).std()
                elif stat == 'skew':
                    feature = series.rolling(window).skew()
                elif stat == 'kurtosis':
                    feature = series.rolling(window).kurt()
                elif stat == 'min':
                    feature = series.rolling(window).min()
                elif stat == 'max':
                    feature = series.rolling(window).max()
                else:
                    continue

                name = f"rolling_{stat}_{window}d"
                features[name] = feature

                # Register feature
                self.registry.register(FeatureMetadata(
                    name=name,
                    source=series.name or "unknown",
                    transformation=f"rolling_{stat}",
                    parameters={"window": window},
                    description=f"Rolling {stat} over {window} periods"
                ))

        return pd.DataFrame(features)

    def lag_features(
        self,
        series: pd.Series,
        lags: List[int] = [1, 5, 20, 60]
    ) -> pd.DataFrame:
        """Create lagged features"""
        features = {}

        for lag in lags:
            feature = series.shift(lag)
            name = f"lag_{lag}d"
            features[name] = feature

            self.registry.register(FeatureMetadata(
                name=name,
                source=series.name or "unknown",
                transformation="lag",
                parameters={"lag": lag},
                description=f"Value lagged by {lag} periods"
            ))

        return pd.DataFrame(features)

    def autocorrelation_features(
        self,
        series: pd.Series,
        max_lags: int = 20
    ) -> pd.DataFrame:
        """Calculate autocorrelation features"""
        features = {}

        # Autocorrelation at different lags
        for lag in range(1, min(max_lags + 1, len(series))):
            autocorr = series.autocorr(lag=lag)
            name = f"autocorr_lag_{lag}"
            features[name] = pd.Series([autocorr] * len(series), index=series.index)

            self.registry.register(FeatureMetadata(
                name=name,
                source=series.name or "unknown",
                transformation="autocorr",
                parameters={"lag": lag},
                description=f"Autocorrelation at lag {lag}"
            ))

        return pd.DataFrame(features)

class DimensionalityReducer:
    """Feature selection and dimensionality reduction"""

    def __init__(self, registry: FeatureRegistry):
        self.registry = registry

    def pca_reduction(
        self,
        df: pd.DataFrame,
        n_components: Optional[int] = None,
        variance_threshold: float = 0.95
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Apply PCA dimensionality reduction"""
        # Remove NaN values
        df_clean = df.dropna()

        if n_components is None:
            # Determine components by explained variance
            pca_temp = sk_decomp.PCA()
            pca_temp.fit(df_clean)
            cumulative_variance = np.cumsum(pca_temp.explained_variance_ratio_)
            n_components = np.argmax(cumulative_variance >= variance_threshold) + 1

        pca = sk_decomp.PCA(n_components=n_components)
        pca_features = pca.fit_transform(df_clean)

        # Create feature DataFrame
        pca_df = pd.DataFrame(
            pca_features,
            index=df_clean.index,
            columns=[f"pca_{i}" for i in range(n_components)]
        )

        # Register PCA features
        for i in range(n_components):
            self.registry.register(FeatureMetadata(
                name=f"pca_{i}",
                source="pca_reduction",
                transformation="pca",
                parameters={"component": i, "explained_variance": pca.explained_variance_ratio_[i]},
                description=f"PCA component {i}"
            ))

        return pca_df, pca.explained_variance_ratio_

    def ica_reduction(
        self,
        df: pd.DataFrame,
        n_components: int = 10
    ) -> pd.DataFrame:
        """Apply ICA dimensionality reduction"""
        df_clean = df.dropna()

        ica = sk_decomp.FastICA(n_components=n_components, random_state=42)
        ica_features = ica.fit_transform(df_clean)

        ica_df = pd.DataFrame(
            ica_features,
            index=df_clean.index,
            columns=[f"ica_{i}" for i in range(n_components)]
        )

        # Register ICA features
        for i in range(n_components):
            self.registry.register(FeatureMetadata(
                name=f"ica_{i}",
                source="ica_reduction",
                transformation="ica",
                parameters={"component": i},
                description=f"ICA component {i}"
            ))

        return ica_df

    def feature_selection(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        method: str = 'mutual_info',
        k: int = 20
    ) -> pd.DataFrame:
        """Select top k features based on target relationship"""
        X_clean = X.dropna()
        y_clean = y.loc[X_clean.index].dropna()
        X_clean = X_clean.loc[y_clean.index]

        if method == 'mutual_info':
            selector = sk_select.SelectKBest(
                score_func=sk_select.mutual_info_regression,
                k=min(k, X_clean.shape[1])
            )
        elif method == 'f_regression':
            selector = sk_select.SelectKBest(
                score_func=sk_select.f_regression,
                k=min(k, X_clean.shape[1])
            )
        else:
            raise ValueError(f"Unknown selection method: {method}")

        X_selected = selector.fit_transform(X_clean, y_clean)

        # Get selected feature names
        selected_mask = selector.get_support()
        selected_features = X_clean.columns[selected_mask]

        selected_df = pd.DataFrame(
            X_selected,
            index=X_clean.index,
            columns=selected_features
        )

        # Register selected features
        for feature in selected_features:
            self.registry.register(FeatureMetadata(
                name=f"selected_{feature}",
                source="feature_selection",
                transformation=f"{method}_selection",
                parameters={"method": method, "k": k},
                description=f"Selected feature: {feature}"
            ))

        return selected_df

class DomainFeatureExtractor(ABC):
    """Abstract base class for domain-specific feature extractors"""

    def __init__(self, registry: FeatureRegistry):
        self.registry = registry

    @abstractmethod
    def extract_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract domain-specific features"""
        pass

class FinancialFeatureExtractor(DomainFeatureExtractor):
    """Feature extractor for financial data"""

    def extract_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract financial-specific features"""
        features = {}

        # Valuation ratios
        if 'price' in data.columns and 'earnings' in data.columns:
            features['pe_ratio'] = data['price'] / data['earnings']
            self._register_feature('pe_ratio', 'valuation', 'price/earnings')

        if 'price' in data.columns and 'book_value' in data.columns:
            features['pb_ratio'] = data['price'] / data['book_value']
            self._register_feature('pb_ratio', 'valuation', 'price/book')

        # Growth rates
        for col in ['revenue', 'earnings', 'assets']:
            if col in data.columns:
                features[f'{col}_growth'] = data[col].pct_change(4)  # Quarterly
                self._register_feature(f'{col}_growth', 'growth', f'quarterly {col} growth')

        # Profitability
        if 'net_income' in data.columns and 'revenue' in data.columns:
            features['profit_margin'] = data['net_income'] / data['revenue']
            self._register_feature('profit_margin', 'profitability', 'net profit margin')

        return pd.DataFrame(features, index=data.index)

    def _register_feature(self, name: str, category: str, description: str):
        """Register financial feature"""
        self.registry.register(FeatureMetadata(
            name=name,
            source="financial_extractor",
            transformation=category,
            parameters={},
            description=description
        ))

class MacroFeatureExtractor(DomainFeatureExtractor):
    """Feature extractor for macroeconomic data"""

    def extract_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract macro-specific features"""
        features = {}

        # Economic indicators
        if 'gdp' in data.columns:
            features['gdp_yoy'] = data['gdp'].pct_change(12)
            self._register_feature('gdp_yoy', 'economic', 'GDP year-over-year growth')

        if 'unemployment' in data.columns:
            features['unemployment_change'] = data['unemployment'].diff()
            self._register_feature('unemployment_change', 'labor', 'unemployment rate change')

        # Interest rates
        if 'fed_funds_rate' in data.columns:
            features['rate_change'] = data['fed_funds_rate'].diff()
            self._register_feature('rate_change', 'monetary', 'fed funds rate change')

        # Inflation
        if 'cpi' in data.columns:
            features['inflation_yoy'] = data['cpi'].pct_change(12)
            self._register_feature('inflation_yoy', 'inflation', 'CPI year-over-year')

        return pd.DataFrame(features, index=data.index)

    def _register_feature(self, name: str, category: str, description: str):
        """Register macro feature"""
        self.registry.register(FeatureMetadata(
            name=name,
            source="macro_extractor",
            transformation=category,
            parameters={},
            description=description
        ))

class NewsFeatureExtractor(DomainFeatureExtractor):
    """Feature extractor for news sentiment data"""

    def extract_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract news-specific features"""
        features = {}

        # Sentiment aggregation
        if 'sentiment_score' in data.columns:
            features['sentiment_ma_7d'] = data['sentiment_score'].rolling(7).mean()
            features['sentiment_ma_30d'] = data['sentiment_score'].rolling(30).mean()
            features['sentiment_volatility'] = data['sentiment_score'].rolling(30).std()

            for name in ['sentiment_ma_7d', 'sentiment_ma_30d', 'sentiment_volatility']:
                self._register_feature(name, 'sentiment', f'{name} calculation')

        # Volume features
        if 'article_count' in data.columns:
            features['news_volume_ma'] = data['article_count'].rolling(7).mean()
            self._register_feature('news_volume_ma', 'volume', 'news volume moving average')

        return pd.DataFrame(features, index=data.index)

    def _register_feature(self, name: str, category: str, description: str):
        """Register news feature"""
        self.registry.register(FeatureMetadata(
            name=name,
            source="news_extractor",
            transformation=category,
            parameters={},
            description=description
        ))

class FeatureEngineeringPipeline:
    """Complete feature engineering pipeline"""

    def __init__(self):
        self.registry = FeatureRegistry()
        self.transformers = {
            'yoy': YoYTransformer(),
            'momentum': MomentumTransformer(),
            'zscore': ZScoreTransformer()
        }
        self.ts_extractor = TimeSeriesFeatureExtractor(self.registry)
        self.reducer = DimensionalityReducer(self.registry)
        self.domain_extractors = {
            'financial': FinancialFeatureExtractor(self.registry),
            'macro': MacroFeatureExtractor(self.registry),
            'news': NewsFeatureExtractor(self.registry)
        }

    def apply_signal_transforms(
        self,
        series: pd.Series,
        transforms: List[str] = ['yoy', 'momentum', 'zscore']
    ) -> pd.DataFrame:
        """Apply multiple signal transformations"""
        features = {}

        for transform_name in transforms:
            if transform_name in self.transformers:
                transformer = self.transformers[transform_name]
                transformed = transformer.transform(series)
                feature_name = f"{series.name}_{transform_name}"
                features[feature_name] = transformed

                # Register with modified metadata
                meta = transformer.get_metadata()
                meta.name = feature_name
                meta.source = series.name or "unknown"
                self.registry.register(meta)

        return pd.DataFrame(features)

    def extract_all_features(
        self,
        data: pd.DataFrame,
        domain: str = 'generic',
        include_ts: bool = True,
        include_transforms: bool = True
    ) -> pd.DataFrame:
        """Extract comprehensive feature set"""
        all_features = []

        # Time-series features
        if include_ts:
            for col in data.select_dtypes(include=[np.number]).columns:
                ts_features = self.ts_extractor.rolling_statistics(data[col])
                ts_features = self.ts_extractor.lag_features(data[col])
                all_features.append(ts_features)

        # Signal transforms
        if include_transforms:
            for col in data.select_dtypes(include=[np.number]).columns:
                signal_features = self.apply_signal_transforms(data[col])
                all_features.append(signal_features)

        # Domain-specific features
        if domain in self.domain_extractors:
            domain_features = self.domain_extractors[domain].extract_features(data)
            all_features.append(domain_features)

        # Combine all features
        if all_features:
            combined = pd.concat(all_features, axis=1)
            # Remove duplicate columns
            combined = combined.loc[:, ~combined.columns.duplicated()]
            return combined
        else:
            return pd.DataFrame()

    def reduce_dimensionality(
        self,
        features: pd.DataFrame,
        method: str = 'pca',
        n_components: Optional[int] = None,
        target: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """Apply dimensionality reduction"""
        if method == 'pca':
            reduced, _ = self.reducer.pca_reduction(features, n_components)
        elif method == 'ica':
            reduced = self.reducer.ica_reduction(features, n_components or 10)
        elif method == 'select' and target is not None:
            reduced = self.reducer.feature_selection(features, target, k=n_components or 20)
        else:
            raise ValueError(f"Unknown reduction method: {method}")

        return reduced

    def get_feature_report(self) -> pd.DataFrame:
        """Generate feature metadata report"""
        records = []
        for meta in self.registry.features.values():
            records.append({
                'name': meta.name,
                'source': meta.source,
                'transformation': meta.transformation,
                'description': meta.description,
                'created_at': meta.created_at,
                'version': meta.version
            })

        return pd.DataFrame(records)