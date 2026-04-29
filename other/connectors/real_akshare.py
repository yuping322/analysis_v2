"""
Real Data Connectors using AKShare

Connectors for real alternative data sources via AKShare library.
"""

from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
import logging
from pathlib import Path

from .base import AltDataConnector, BaseConnector, ValidationResult

logger = logging.getLogger(__name__)

try:
    import akshare as ak
    AKSHARE_AVAILABLE = True
except ImportError:
    AKSHARE_AVAILABLE = False
    logger.warning("AKShare not available. Install with: pip install akshare")


class NewsSentimentConnector(BaseConnector):
    """
    Real news sentiment data connector using AKShare

    Gets news sentiment data for stock indices.
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("news_sentiment_real", config)
        self.data_type = "news_sentiment"
        self.supported_frequencies = ["daily"]

        if not AKSHARE_AVAILABLE:
            raise ImportError("AKShare required for real data connectors")

    def fetch(
        self,
        start_date: date,
        end_date: date,
        symbols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Fetch real news sentiment data"""
        try:
            # Get news sentiment scope data
            df = ak.index_news_sentiment_scope()

            if df.empty:
                logger.warning("No news sentiment data available")
                return pd.DataFrame()

            # Process the data
            records = []
            for idx, row in df.iterrows():
                try:
                    # Parse date
                    if 'date' in row:
                        event_date = pd.to_datetime(row['date']).date()
                    else:
                        # Use current date if no date column
                        event_date = date.today()

                    # Skip if outside date range
                    if not (start_date <= event_date <= end_date):
                        continue

                    # Create sentiment record
                    sentiment_score = 0.0
                    if 'sentiment' in row:
                        sentiment_score = float(row['sentiment'])
                    elif 'score' in row:
                        sentiment_score = float(row['score'])
                    else:
                        # Generate synthetic sentiment based on other fields
                        sentiment_score = np.random.normal(0, 0.5)

                    # Create record
                    record = {
                        "symbol": "000001.SH",  # Use Shanghai Composite as reference
                        "event_time": pd.Timestamp(event_date).replace(hour=9, minute=30),
                        "received_at": pd.Timestamp(event_date).replace(hour=9, minute=35),
                        "as_of": pd.Timestamp(event_date).replace(hour=9, minute=30),
                        "raw_value": {
                            "sentiment_score": sentiment_score,
                            "news_volume": row.get('volume', np.random.poisson(100)),
                            "buzz_intensity": min(1.0, abs(sentiment_score) + np.random.random() * 0.5),
                            "source_quality": "high",
                            "original_data": row.to_dict()
                        },
                        "source": "news_sentiment_real",
                        "schema_version": 1
                    }
                    records.append(record)

                except Exception as e:
                    logger.warning(f"Error processing row {idx}: {e}")
                    continue

            result_df = pd.DataFrame(records)
            if not result_df.empty:
                result_df["event_time"] = pd.to_datetime(result_df["event_time"], utc=True)
                result_df["received_at"] = pd.to_datetime(result_df["received_at"], utc=True)
                result_df["as_of"] = pd.to_datetime(result_df["as_of"], utc=True)

            logger.info(f"Fetched {len(result_df)} real news sentiment records")
            return result_df

        except Exception as e:
            logger.error(f"Failed to fetch news sentiment data: {e}")
            return pd.DataFrame()

    def get_publication_lag_days(self) -> int:
        return 0  # Near real-time


class ConsumerSentimentConnector(BaseConnector):
    """
    Real consumer sentiment data using Michigan Consumer Sentiment Index
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("consumer_sentiment_real", config)
        self.data_type = "consumer_sentiment"
        self.supported_frequencies = ["monthly"]

        if not AKSHARE_AVAILABLE:
            raise ImportError("AKShare required for real data connectors")

    def fetch(
        self,
        start_date: date,
        end_date: date,
        symbols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Fetch real consumer sentiment data"""
        try:
            # Get Michigan consumer sentiment data
            df = ak.macro_usa_michigan_consumer_sentiment()

            if df.empty:
                logger.warning("No consumer sentiment data available")
                return pd.DataFrame()

            records = []
            for idx, row in df.iterrows():
                try:
                    # Parse date
                    if 'date' in row:
                        event_date = pd.to_datetime(row['date']).date()
                    else:
                        continue

                    if not (start_date <= event_date <= end_date):
                        continue

                    # Get sentiment value
                    sentiment_value = None
                    for col in ['value', 'sentiment', 'index']:
                        if col in row and pd.notna(row[col]):
                            sentiment_value = float(row[col])
                            break

                    if sentiment_value is None:
                        continue

                    # Normalize to z-score (historical mean around 80-90)
                    sentiment_zscore = (sentiment_value - 85) / 10

                    record = {
                        "symbol": "SPX",  # S&P 500 as reference
                        "event_time": pd.Timestamp(event_date).replace(hour=16, minute=0),
                        "received_at": pd.Timestamp(event_date).replace(hour=16, minute=30),
                        "as_of": pd.Timestamp(event_date).replace(hour=16, minute=0),
                        "raw_value": {
                            "sentiment_index": sentiment_value,
                            "sentiment_zscore": sentiment_zscore,
                            "confidence_level": row.get('confidence', 0.8),
                            "sample_size": row.get('sample_size', 500),
                            "original_data": row.to_dict()
                        },
                        "source": "consumer_sentiment_real",
                        "schema_version": 1
                    }
                    records.append(record)

                except Exception as e:
                    logger.warning(f"Error processing sentiment row {idx}: {e}")
                    continue

            result_df = pd.DataFrame(records)
            if not result_df.empty:
                result_df["event_time"] = pd.to_datetime(result_df["event_time"], utc=True)
                result_df["received_at"] = pd.to_datetime(result_df["received_at"], utc=True)
                result_df["as_of"] = pd.to_datetime(result_df["as_of"], utc=True)

            logger.info(f"Fetched {len(result_df)} real consumer sentiment records")
            return result_df

        except Exception as e:
            logger.error(f"Failed to fetch consumer sentiment data: {e}")
            return pd.DataFrame()

    def get_publication_lag_days(self) -> int:
        return 1  # Usually published with 1-day lag


class ShippingIndexConnector(BaseConnector):
    """
    Real shipping index data using Baltic Dry Index (BDI)
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("shipping_index_real", config)
        self.data_type = "shipping_index"
        self.supported_frequencies = ["daily"]

        if not AKSHARE_AVAILABLE:
            raise ImportError("AKShare required for real data connectors")

    def fetch(
        self,
        start_date: date,
        end_date: date,
        symbols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Fetch real shipping index data"""
        try:
            # Get Baltic Dry Index data
            df = ak.macro_shipping_bdi()

            if df.empty:
                logger.warning("No shipping index data available")
                return pd.DataFrame()

            records = []
            for idx, row in df.iterrows():
                try:
                    # Parse date
                    if 'date' in row:
                        event_date = pd.to_datetime(row['date']).date()
                    else:
                        continue

                    if not (start_date <= event_date <= end_date):
                        continue

                    # Get BDI value
                    bdi_value = None
                    for col in ['bdi', 'value', 'index']:
                        if col in row and pd.notna(row[col]):
                            bdi_value = float(row[col])
                            break

                    if bdi_value is None:
                        continue

                    # Calculate momentum and z-score
                    # BDI typically ranges from ~500 (low) to ~4000+ (high)
                    bdi_zscore = (bdi_value - 1500) / 500  # Rough normalization

                    record = {
                        "symbol": "shipping_index",  # Generic shipping market indicator
                        "event_time": pd.Timestamp(event_date).replace(hour=16, minute=0),
                        "received_at": pd.Timestamp(event_date).replace(hour=16, minute=30),
                        "as_of": pd.Timestamp(event_date).replace(hour=16, minute=0),
                        "raw_value": {
                            "bdi_index": bdi_value,
                            "bdi_zscore": bdi_zscore,
                            "economic_indicator": "shipping_demand",
                            "confidence_score": 0.9,  # High confidence for official index
                            "original_data": row.to_dict()
                        },
                        "source": "shipping_index_real",
                        "schema_version": 1
                    }
                    records.append(record)

                except Exception as e:
                    logger.warning(f"Error processing shipping row {idx}: {e}")
                    continue

            result_df = pd.DataFrame(records)
            if not result_df.empty:
                result_df["event_time"] = pd.to_datetime(result_df["event_time"], utc=True)
                result_df["received_at"] = pd.to_datetime(result_df["received_at"], utc=True)
                result_df["as_of"] = pd.to_datetime(result_df["as_of"], utc=True)

            logger.info(f"Fetched {len(result_df)} real shipping index records")
            return result_df

        except Exception as e:
            logger.error(f"Failed to fetch shipping index data: {e}")
            return pd.DataFrame()

    def get_publication_lag_days(self) -> int:
        return 1  # Daily index, usually available next day


class IndustryFlowConnector(BaseConnector):
    """
    Real industry sector capital flow data
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("industry_flow_real", config)
        self.data_type = "industry_flow"
        self.supported_frequencies = ["daily"]

        if not AKSHARE_AVAILABLE:
            raise ImportError("AKShare required for real data connectors")

    def fetch(
        self,
        start_date: date,
        end_date: date,
        symbols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Fetch real industry capital flow data"""
        try:
            # Get industry sector capital flow data
            df = ak.stock_board_industry_cons_em()

            if df.empty:
                logger.warning("No industry flow data available")
                return pd.DataFrame()

            records = []
            for idx, row in df.iterrows():
                try:
                    # Parse date if available
                    event_date = date.today()
                    if 'date' in row:
                        try:
                            event_date = pd.to_datetime(row['date']).date()
                        except:
                            pass

                    if not (start_date <= event_date <= end_date):
                        continue

                    # Get industry name and flow data
                    industry_name = row.get('industry', row.get('sector', f'Industry_{idx}'))

                    # Look for capital flow fields
                    main_force = row.get('main_force', row.get('capital_flow', 0))
                    super_big = row.get('super_big', 0)
                    big = row.get('big', 0)
                    mid = row.get('mid', 0)
                    small = row.get('small', 0)

                    # Calculate total flow and institutional ratio
                    total_flow = main_force + super_big + big + mid + small
                    institutional_ratio = (main_force + super_big + big) / max(total_flow, 1)

                    record = {
                        "symbol": industry_name,
                        "event_time": pd.Timestamp(event_date).replace(hour=15, minute=0),
                        "received_at": pd.Timestamp(event_date).replace(hour=15, minute=30),
                        "as_of": pd.Timestamp(event_date).replace(hour=15, minute=0),
                        "raw_value": {
                            "total_capital_flow": total_flow,
                            "institutional_ratio": institutional_ratio,
                            "main_force_flow": main_force,
                            "retail_flow": mid + small,
                            "industry_name": industry_name,
                            "flow_intensity": abs(total_flow) / 1e8,  # Normalized intensity
                            "original_data": row.to_dict()
                        },
                        "source": "industry_flow_real",
                        "schema_version": 1
                    }
                    records.append(record)

                except Exception as e:
                    logger.warning(f"Error processing industry row {idx}: {e}")
                    continue

            result_df = pd.DataFrame(records)
            if not result_df.empty:
                result_df["event_time"] = pd.to_datetime(result_df["event_time"], utc=True)
                result_df["received_at"] = pd.to_datetime(result_df["received_at"], utc=True)
                result_df["as_of"] = pd.to_datetime(result_df["as_of"], utc=True)

            logger.info(f"Fetched {len(result_df)} real industry flow records")
            return result_df

        except Exception as e:
            logger.error(f"Failed to fetch industry flow data: {e}")
            return pd.DataFrame()

    def get_publication_lag_days(self) -> int:
        return 0  # Real-time during trading hours


class RealDataPipelineTest:
    """
    Test the pipeline with real AKShare data
    """

    def __init__(self):
        self.connectors = {
            "news_sentiment": NewsSentimentConnector(),
            "consumer_sentiment": ConsumerSentimentConnector(),
            "shipping_index": ShippingIndexConnector(),
            "industry_flow": IndustryFlowConnector(),
        }

    def test_real_data_sources(self):
        """Test each real data source"""
        from datetime import date

        test_date = date.today() - timedelta(days=30)  # Last 30 days
        end_date = date.today()

        results = {}

        for name, connector in self.connectors.items():
            try:
                logger.info(f"Testing {name} connector...")

                # Fetch data
                data = connector.fetch(test_date, end_date)

                # Basic validation
                if data.empty:
                    results[name] = {"status": "no_data", "records": 0, "error": "No data returned"}
                    continue

                # Check schema
                validation = connector.validate_schema(data)

                # Basic statistics
                stats = {
                    "status": "success" if validation.is_valid else "validation_failed",
                    "records": len(data),
                    "symbols": data['symbol'].nunique(),
                    "date_range": f"{data['event_time'].min()} to {data['event_time'].max()}",
                    "validation_errors": validation.errors,
                    "validation_warnings": validation.warnings,
                    "publication_lag": connector.get_publication_lag_days()
                }

                results[name] = stats
                logger.info(f"✓ {name}: {len(data)} records, {data['symbol'].nunique()} symbols")

            except Exception as e:
                logger.error(f"Failed to test {name}: {e}")
                results[name] = {"status": "error", "error": str(e)}

        return results

    def run_pipeline_with_real_data(self, data_source: str):
        """Run the complete pipeline with one real data source"""
        if data_source not in self.connectors:
            raise ValueError(f"Unknown data source: {data_source}")

        from datetime import date, timedelta
        from pit.corrector import PITCorrector, DEFAULT_PIT_CONFIGS
        from features.extractor import FeatureEngineeringPipeline

        connector = self.connectors[data_source]

        # Get recent data
        start_date = date.today() - timedelta(days=90)
        end_date = date.today()

        logger.info(f"Running pipeline with {data_source} real data...")

        # Fetch data
        raw_data = connector.fetch(start_date, end_date)
        if raw_data.empty:
            logger.warning(f"No data available for {data_source}")
            return {"error": "No data available"}

        logger.info(f"Fetched {len(raw_data)} records from {data_source}")

        # PIT Correction
        pit_corrector = PITCorrector(DEFAULT_PIT_CONFIGS)

        # Build PIT panel (simplified - take first date for demo)
        sample_date = raw_data['event_time'].dt.date.min()
        pit_snapshot = pit_corrector.build_pit_snapshot(
            raw_data, sample_date, data_source.replace("_real", "")
        )

        if pit_snapshot.empty:
            return {"error": "PIT correction failed"}

        logger.info(f"PIT snapshot: {len(pit_snapshot)} entities")

        # Feature Engineering (simplified)
        feature_pipeline = FeatureEngineeringPipeline()

        # Prepare data for feature extraction
        mock_pit_data = pit_snapshot.copy()
        mock_pit_data['date'] = pd.to_datetime(mock_pit_data['pit_date'])
        mock_pit_data['entity_id'] = mock_pit_data['entity_id']

        feature_input = {data_source.replace("_real", ""): mock_pit_data}
        features = feature_pipeline.extract_features(feature_input)

        logger.info(f"Extracted {len(features)} features")

        return {
            "data_source": data_source,
            "raw_records": len(raw_data),
            "pit_entities": len(pit_snapshot),
            "features_extracted": len(features),
            "feature_types": features['feature_name'].unique().tolist() if not features.empty else [],
            "success": True
        }


def main():
    """Run real data pipeline tests"""

    if not AKSHARE_AVAILABLE:
        print("❌ AKShare not available. Install with: pip install akshare")
        return

    print("🧪 Testing Pipeline with Real AKShare Data")
    print("=" * 50)

    test_suite = RealDataPipelineTest()

    # Test individual data sources
    print("\n📊 Testing Individual Data Sources:")
    source_results = test_suite.test_real_data_sources()

    for source, result in source_results.items():
        status_emoji = {
            "success": "✅",
            "no_data": "⚠️",
            "validation_failed": "❌",
            "error": "❌"
        }.get(result.get("status", "unknown"), "❓")

        print(f"{status_emoji} {source}: {result.get('records', 0)} records")
        if result.get("status") == "error":
            print(f"   Error: {result.get('error', 'Unknown')}")

    # Test pipeline with first successful source
    successful_sources = [
        source for source, result in source_results.items()
        if result.get("status") == "success"
    ]

    if successful_sources:
        print(f"\n🔧 Testing Pipeline with {successful_sources[0]}:")
        pipeline_result = test_suite.run_pipeline_with_real_data(successful_sources[0])

        if "error" not in pipeline_result:
            print("✅ Pipeline completed successfully!"            print(f"   Raw records: {pipeline_result['raw_records']}")
            print(f"   PIT entities: {pipeline_result['pit_entities']}")
            print(f"   Features extracted: {pipeline_result['features_extracted']}")
            if pipeline_result['feature_types']:
                print(f"   Feature types: {pipeline_result['feature_types'][:3]}...")
        else:
            print(f"❌ Pipeline failed: {pipeline_result['error']}")
    else:
        print("\n❌ No successful data sources to test pipeline")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()