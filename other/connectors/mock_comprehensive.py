"""
Mock Data Source with Comprehensive Scenarios

Creates realistic mock data for testing the alternative data pipeline
with various edge cases, data quality issues, and real-world scenarios.
"""

from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
import logging
from pathlib import Path

from .base import AltDataConnector, BaseConnector, ValidationResult

logger = logging.getLogger(__name__)


class ComprehensiveMockDataSource(AltDataConnector):
    """
    Comprehensive mock data source that generates realistic alternative data
    with various scenarios for testing the pipeline robustness.

    Scenarios covered:
    - Normal data with seasonal patterns
    - Missing data periods
    - Outlier values
    - Publication lag variations
    - Schema inconsistencies
    - Data quality degradation over time
    - Entity entry/exit events
    - Market regime changes
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("comprehensive_mock", config)
        self.supported_frequencies = ["daily", "weekly"]
        self.data_type = "mixed_alternative"

        # Configure scenarios
        self.scenarios = config.get("scenarios", {}) if config else {}

        # Entity universe (stocks that exist at different times)
        self.entity_universe = self._create_entity_universe()

        # Market regimes for realistic factor behavior
        self.market_regimes = self._create_market_regimes()

    def _create_entity_universe(self) -> Dict[str, Tuple[date, date]]:
        """Create entity universe with entry/exit dates"""
        base_entities = {
            "AAPL": (date(2020, 1, 1), date(2025, 12, 31)),
            "MSFT": (date(2020, 1, 1), date(2025, 12, 31)),
            "GOOGL": (date(2020, 1, 1), date(2025, 12, 31)),
            "AMZN": (date(2020, 1, 1), date(2025, 12, 31)),
            "TSLA": (date(2020, 1, 1), date(2025, 12, 31)),
            "NVDA": (date(2020, 1, 1), date(2025, 12, 31)),
            "META": (date(2020, 1, 1), date(2025, 12, 31)),
            "NFLX": (date(2020, 1, 1), date(2025, 12, 31)),
            # New listings
            "SNOW": (date(2020, 9, 16), date(2025, 12, 31)),  # Snowflake IPO
            "COIN": (date(2021, 4, 14), date(2025, 12, 31)),  # Coinbase IPO
            # Delisted companies
            "GE": (date(2020, 1, 1), date(2023, 6, 30)),      # GE delisted
        }

        # Add more entities for better testing
        for i in range(20):
            symbol = f"STOCK{i:02d}"
            start_date = date(2020, 1, 1) + timedelta(days=np.random.randint(0, 365))
            end_date = start_date + timedelta(days=np.random.randint(365, 1825))  # 1-5 years
            base_entities[symbol] = (start_date, min(end_date, date(2025, 12, 31)))

        return base_entities

    def _create_market_regimes(self) -> List[Tuple[date, date, str]]:
        """Create market regime periods"""
        return [
            (date(2020, 1, 1), date(2020, 3, 23), "covid_crash"),
            (date(2020, 3, 24), date(2021, 2, 28), "covid_recovery"),
            (date(2021, 3, 1), date(2021, 11, 30), "bull_market"),
            (date(2021, 12, 1), date(2022, 6, 30), "correction"),
            (date(2022, 7, 1), date(2022, 10, 31), "bear_market"),
            (date(2022, 11, 1), date(2023, 12, 31), "volatile_recovery"),
            (date(2024, 1, 1), date(2025, 12, 31), "steady_growth"),
        ]

    def _get_market_regime(self, dt: date) -> str:
        """Get market regime for a given date"""
        for start, end, regime in self.market_regimes:
            if start <= dt <= end:
                return regime
        return "normal"

    def _generate_satellite_data(self, dt: date, entity: str) -> Optional[Dict[str, Any]]:
        """Generate satellite imagery data for an entity on a date"""
        regime = self._get_market_regime(dt)

        # Base occupancy rate varies by entity and season
        entity_base = hash(entity) % 100 / 100  # Deterministic entity-specific base
        seasonal_factor = 0.65 + 0.15 * np.sin(2 * np.pi * dt.timetuple().tm_yday / 365)

        # Regime effects
        regime_multipliers = {
            "covid_crash": 0.3,      # Low occupancy during crash
            "covid_recovery": 1.2,   # High occupancy during recovery
            "bull_market": 1.1,      # Above normal in bull market
            "bear_market": 0.8,      # Below normal in bear market
            "volatile_recovery": 1.0,
            "steady_growth": 1.05,
            "normal": 1.0
        }

        base_occupancy = entity_base * seasonal_factor * regime_multipliers.get(regime, 1.0)

        # Add noise and bound
        noise = np.random.normal(0, 0.08)
        occupancy_rate = np.clip(base_occupancy + noise, 0.05, 0.98)

        # Simulate data availability issues
        if self.scenarios.get("missing_data", False):
            # 10% chance of missing data
            if np.random.random() < 0.1:
                return None

        # Simulate publication lag (1-4 days, occasionally longer)
        lag_days = np.random.choice([1, 2, 3, 4], p=[0.4, 0.4, 0.15, 0.05])
        if self.scenarios.get("long_lag", False) and np.random.random() < 0.05:
            lag_days = np.random.randint(7, 14)  # Occasionally very long lag

        event_time = pd.Timestamp(dt).replace(hour=12)
        as_of = event_time + pd.Timedelta(days=lag_days)
        received_at = as_of + pd.Timedelta(hours=np.random.randint(1, 13))

        # Simulate outliers
        if self.scenarios.get("outliers", False) and np.random.random() < 0.02:
            occupancy_rate = np.random.choice([0.01, 0.99])  # Extreme outliers

        return {
            "symbol": entity,
            "event_time": event_time,
            "received_at": received_at,
            "as_of": as_of,
            "raw_value": {
                "occupancy_rate": occupancy_rate,
                "confidence_score": np.random.uniform(0.7, 0.95),
                "weather_conditions": np.random.choice(
                    ["clear", "cloudy", "rainy", "snow"],
                    p=[0.6, 0.25, 0.1, 0.05]
                ),
                "data_quality": np.random.choice(["high", "medium", "low"], p=[0.7, 0.25, 0.05])
            },
            "source": "satellite_imagery",
            "schema_version": 1
        }

    def _generate_credit_card_data(self, dt: date, entity: str) -> Optional[Dict[str, Any]]:
        """Generate credit card transaction data"""
        regime = self._get_market_regime(dt)

        # Base spending varies by entity and economic conditions
        entity_base = 1000 + (hash(entity) % 5000)  # Entity-specific base spending
        seasonal_factor = 1.0 + 0.3 * np.sin(2 * np.pi * dt.timetuple().tm_yday / 365)

        # Regime effects on consumer spending
        regime_multipliers = {
            "covid_crash": 0.6,      # Reduced spending during crash
            "covid_recovery": 1.3,   # Increased spending post-crash
            "bull_market": 1.1,      # Higher spending in bull market
            "bear_market": 0.85,     # Reduced spending in bear market
            "volatile_recovery": 1.05,
            "steady_growth": 1.08,
            "normal": 1.0
        }

        base_spending = entity_base * seasonal_factor * regime_multipliers.get(regime, 1.0)

        # Add noise
        noise = np.random.normal(0, base_spending * 0.2)
        total_spending = max(100, base_spending + noise)

        # Category breakdown
        categories = ["retail", "restaurants", "travel", "entertainment", "groceries"]
        category_spending = {}
        remaining = total_spending

        for i, category in enumerate(categories[:-1]):
            pct = np.random.beta(2, 2)  # Concentrated around 50%
            amount = remaining * pct
            category_spending[category] = amount
            remaining -= amount

        category_spending[categories[-1]] = remaining

        # Simulate publication lag (3-8 days)
        lag_days = np.random.randint(3, 9)
        event_time = pd.Timestamp(dt).replace(hour=18)
        as_of = event_time + pd.Timedelta(days=lag_days)
        received_at = as_of + pd.Timedelta(hours=np.random.randint(1, 13))

        # Simulate data issues
        if self.scenarios.get("missing_data", False) and np.random.random() < 0.08:
            return None

        return {
            "symbol": entity,
            "event_time": event_time,
            "received_at": received_at,
            "as_of": as_of,
            "raw_value": {
                "total_spending": total_spending,
                "category_breakdown": category_spending,
                "transaction_count": np.random.poisson(total_spending / 50),  # ~$50 avg transaction
                "avg_transaction_size": total_spending / max(1, category_spending.get("transaction_count", 10)),
                "merchant_diversity": np.random.uniform(0.2, 0.9)
            },
            "source": "credit_card",
            "schema_version": 1
        }

    def _generate_job_posting_data(self, dt: date, entity: str) -> Optional[Dict[str, Any]]:
        """Generate job posting data"""
        # Job postings are typically weekly, so only generate on certain days
        if dt.weekday() >= 5:  # Weekend
            return None

        regime = self._get_market_regime(dt)

        # Base hiring activity
        entity_base = 5 + (hash(entity) % 50)  # Entity-specific base postings
        seasonal_factor = 1.0 + 0.2 * np.sin(2 * np.pi * (dt.timetuple().tm_yday - 45) / 365)  # Peak in Q2

        # Regime effects on hiring
        regime_multipliers = {
            "covid_crash": 0.3,      # Reduced hiring during crash
            "covid_recovery": 1.8,   # Increased hiring post-crash
            "bull_market": 1.4,      # High hiring in bull market
            "bear_market": 0.6,      # Reduced hiring in bear market
            "volatile_recovery": 1.1,
            "steady_growth": 1.2,
            "normal": 1.0
        }

        base_postings = entity_base * seasonal_factor * regime_multipliers.get(regime, 1.0)

        # Add noise and bound
        noise = np.random.normal(0, base_postings * 0.5)
        new_postings = max(0, int(base_postings + noise))

        # Job categories
        categories = ["engineering", "sales", "marketing", "finance", "operations", "executive"]
        category_counts = {}
        for category in categories:
            category_counts[category] = np.random.poisson(new_postings / len(categories))

        # Simulate publication lag (1-3 days)
        lag_days = np.random.randint(1, 4)
        event_time = pd.Timestamp(dt).replace(hour=16)
        as_of = event_time + pd.Timedelta(days=lag_days)
        received_at = as_of + pd.Timedelta(hours=np.random.randint(1, 13))

        # Simulate data issues
        if self.scenarios.get("missing_data", False) and np.random.random() < 0.12:
            return None

        return {
            "symbol": entity,
            "event_time": event_time,
            "received_at": received_at,
            "as_of": as_of,
            "raw_value": {
                "new_postings": new_postings,
                "category_breakdown": category_counts,
                "avg_salary": np.random.uniform(80000, 200000),
                "seniority_levels": {
                    "entry": np.random.uniform(0.25, 0.45),
                    "mid": np.random.uniform(0.3, 0.5),
                    "senior": np.random.uniform(0.15, 0.35),
                    "executive": np.random.uniform(0.02, 0.12)
                },
                "remote_work_percentage": np.random.uniform(0.1, 0.6)
            },
            "source": "job_postings",
            "schema_version": 1
        }

    def fetch(
        self,
        start_date: date,
        end_date: date,
        symbols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Fetch comprehensive mock data"""

        # Use specified symbols or default universe
        if symbols:
            entities = {s: self.entity_universe.get(s, (start_date, end_date)) for s in symbols}
        else:
            entities = self.entity_universe

        records = []
        date_range = pd.date_range(start_date, end_date, freq='D')

        for dt in date_range:
            dt_date = dt.date()

            for entity, (entry_date, exit_date) in entities.items():
                # Skip if entity doesn't exist on this date
                if not (entry_date <= dt_date <= exit_date):
                    continue

                # Generate data for different sources
                data_sources = [
                    self._generate_satellite_data,
                    self._generate_credit_card_data,
                    self._generate_job_posting_data
                ]

                for generator in data_sources:
                    record = generator(dt_date, entity)
                    if record:
                        records.append(record)

        df = pd.DataFrame(records)

        if df.empty:
            return df

        # Convert timestamps
        df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
        df["received_at"] = pd.to_datetime(df["received_at"], utc=True)
        df["as_of"] = pd.to_datetime(df["as_of"], utc=True)

                # Simulate schema inconsistencies (but keep data types valid)
        if self.scenarios.get("schema_issues", False):
            # Randomly corrupt some records (but maintain data types)
            corrupt_idx = np.random.choice(len(df), size=int(len(df) * 0.05), replace=False)
            for idx in corrupt_idx:
                corruption_type = np.random.choice(["missing_field", "wrong_type"])
                if corruption_type == "missing_field":
                    # Replace with empty dict but keep the row
                    df.loc[idx, "raw_value"] = {}
                elif corruption_type == "wrong_type":
                    # Change schema_version to string (normally it's int)
                    df.loc[idx, "schema_version"] = "corrupted"

        logger.info(f"Generated {len(df)} mock records across {df['source'].nunique()} sources")
        return df

    def validate_schema(self, df: pd.DataFrame) -> ValidationResult:
        """Enhanced validation for mock data scenarios"""
        errors = []
        warnings = []

        # Basic validation
        basic_validation = super().validate_schema(df)
        errors.extend(basic_validation.errors)
        warnings.extend(basic_validation.warnings)

        # Additional scenario-specific validation
        if self.scenarios.get("schema_issues", False):
            # Check for corrupted records
            corrupted = df[df["raw_value"].apply(lambda x: isinstance(x, str) or x == {})]
            if not corrupted.empty:
                warnings.append(f"Found {len(corrupted)} potentially corrupted records")

        # Check for expected missing data patterns
        if self.scenarios.get("missing_data", False):
            missing_by_source = df.groupby("source").apply(
                lambda x: x["raw_value"].isna().mean()
            )
            for source, missing_rate in missing_by_source.items():
                if missing_rate > 0.15:  # More than 15% missing
                    warnings.append(f"High missing rate ({missing_rate:.1%}) for {source}")

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )

    def get_publication_lag_days(self) -> int:
        """Return conservative lag estimate"""
        return 7  # Conservative estimate for mixed sources

    def get_expected_coverage(self) -> Dict[str, float]:
        """Get expected coverage rates for testing"""
        base_coverage = {
            "satellite_imagery": 0.85,  # Daily coverage
            "credit_card": 0.78,        # Good coverage
            "job_postings": 0.65        # Weekly pattern affects coverage
        }

        # Adjust for scenarios
        if self.scenarios.get("missing_data", False):
            for source in base_coverage:
                base_coverage[source] *= 0.85  # Reduce coverage by 15%

        return base_coverage


def create_scenario_configs() -> Dict[str, Dict[str, Any]]:
    """
    Create different scenario configurations for comprehensive testing
    """
    return {
        "normal": {},
        "missing_data": {"scenarios": {"missing_data": True}},
        "outliers": {"scenarios": {"outliers": True}},
        "long_lags": {"scenarios": {"long_lag": True}},
        "schema_issues": {"scenarios": {"schema_issues": True}},
        "all_issues": {
            "scenarios": {
                "missing_data": True,
                "outliers": True,
                "long_lag": True,
                "schema_issues": True
            }
        }
    }


def generate_test_dataset(
    scenario: str = "normal",
    start_date: date = date(2023, 1, 1),
    end_date: date = date(2024, 1, 1),
    symbols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Generate test dataset for a specific scenario

    Args:
        scenario: Test scenario ("normal", "missing_data", "outliers", etc.)
        start_date: Start date for data generation
        end_date: End date for data generation
        symbols: Specific symbols to generate data for

    Returns:
        DataFrame with mock data for the scenario
    """
    configs = create_scenario_configs()
    config = configs.get(scenario, {})

    connector = ComprehensiveMockDataSource(config)
    df = connector.fetch(start_date, end_date, symbols)

    # Add metadata about the scenario
    df.attrs["scenario"] = scenario
    df.attrs["expected_coverage"] = connector.get_expected_coverage()

    return df


if __name__ == "__main__":
    # Generate sample data for testing
    df = generate_test_dataset("normal", date(2023, 1, 1), date(2023, 3, 31))
    print(f"Generated {len(df)} records")
    print(f"Sources: {df['source'].value_counts()}")
    print(f"Entities: {df['symbol'].nunique()}")
    print(f"Date range: {df['event_time'].min()} to {df['event_time'].max()}")