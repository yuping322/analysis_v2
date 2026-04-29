"""
Layer 2: Point-in-Time Correction

Ensures backtests use only data that was actually available at the time.
Handles publication lags and data availability windows.
"""

from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PITConfig:
    """Configuration for Point-in-Time correction"""
    source: str
    typical_lag_days: int
    conservative_lag_days: int
    comment: str = ""


class PITCorrector:
    """
    Point-in-Time data correction engine.

    Ensures that backtesting only uses data that would have been available
    at the time of the simulated decision.

    Key concept: For a simulation date D, we can only use data whose
    'received_at' timestamp is on or before D.
    """

    def __init__(self, config: Dict[str, PITConfig]):
        """
        Initialize PIT corrector with lag configurations

        Args:
            config: Dictionary mapping source names to PITConfig objects
        """
        self.config = config

    @classmethod
    def from_yaml_config(cls, config_path: str) -> 'PITCorrector':
        """Create PIT corrector from YAML configuration file"""
        import yaml

        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)

        configs = {}
        for source, settings in config_data.get('data_source_lags', {}).items():
            configs[source] = PITConfig(
                source=source,
                typical_lag_days=settings['typical_lag_days'],
                conservative_lag_days=settings['conservative_lag_days'],
                comment=settings.get('comment', '')
            )

        return cls(configs)

    def build_pit_snapshot(
        self,
        raw_df: pd.DataFrame,
        as_of_date: date,
        source: str,
        use_conservative_lag: bool = True
    ) -> pd.DataFrame:
        """
        Build a Point-in-Time snapshot for a given date.

        For simulation date 'as_of_date', returns only data that would have
        been available by the end of that trading day.

        Args:
            raw_df: Raw data DataFrame from lake
            as_of_date: Simulation date (what day are we pretending it is?)
            source: Data source name
            use_conservative_lag: Use conservative lag estimate (recommended for backtesting)

        Returns:
            PIT-corrected DataFrame with latest available data per entity
        """
        if source not in self.config:
            logger.warning(f"No PIT config for source {source}, using default 1-day lag")
            lag_days = 1
        else:
            config = self.config[source]
            lag_days = config.conservative_lag_days if use_conservative_lag else config.typical_lag_days

        # Determine cutoff time: data must be received by end of as_of_date
        cutoff_datetime = pd.Timestamp(as_of_date, tz='UTC').replace(hour=23, minute=59, second=59)

        # Filter data available by cutoff time
        # Method 1: Use actual received_at if available (most accurate)
        available_data = raw_df.copy()

        if "received_at" in raw_df.columns:
            available_data = available_data[
                available_data["received_at"] <= cutoff_datetime
            ]
        else:
            # Method 2: Use as_of + lag estimate (fallback when received_at missing)
            available_data = available_data[
                available_data["as_of"] + pd.Timedelta(days=lag_days) <= cutoff_datetime
            ]

        if available_data.empty:
            logger.debug(f"No {source} data available for {as_of_date} (lag={lag_days} days)")
            return pd.DataFrame()

        # For each (entity_id, data_field), take the most recent available value
        # Group by entity and any field identifiers, sort by recency
        sort_cols = []
        if "received_at" in available_data.columns:
            sort_cols.append("received_at")
        sort_cols.extend(["as_of", "event_time"])  # Fallback sort keys

        # Assume data has entity_id column (mapped from symbol)
        if "entity_id" not in available_data.columns:
            # For demo purposes, use symbol as entity_id
            available_data = available_data.copy()
            available_data["entity_id"] = available_data["symbol"]

        # Get latest record per entity per data field
        # This is simplified - in practice you'd group by relevant keys
        pit_snapshot = (
            available_data
            .sort_values(sort_cols, ascending=False)
            .groupby(["entity_id"])
            .first()  # Take most recent record per entity
            .reset_index()
        )

        pit_snapshot["pit_date"] = as_of_date
        pit_snapshot["pit_lag_days_used"] = lag_days

        logger.debug(f"PIT snapshot for {as_of_date}: {len(pit_snapshot)} entities from {source}")

        return pit_snapshot

    def build_pit_panel(
        self,
        raw_df: pd.DataFrame,
        start_date: date,
        end_date: date,
        source: str,
        trading_calendar: Optional[Any] = None,
        use_conservative_lag: bool = True
    ) -> pd.DataFrame:
        """
        Build a PIT data panel for a date range.

        Creates a time series where each date contains the PIT snapshot
        available at the end of that trading day.

        Args:
            raw_df: Raw data DataFrame
            start_date: Start date for panel
            end_date: End date for panel
            source: Data source name
            trading_calendar: Trading calendar for filtering trading days
            use_conservative_lag: Use conservative lag estimates

        Returns:
            Panel DataFrame (entity_id × date) with PIT values
        """
        date_range = pd.date_range(start_date, end_date, freq='D')

        if trading_calendar:
            # Filter to trading days only
            trading_days = []
            for dt in date_range:
                if trading_calendar.is_trading_day(dt.date()):
                    trading_days.append(dt.date())
        else:
            trading_days = [dt.date() for dt in date_range]

        pit_snapshots = []
        for sim_date in trading_days:
            snapshot = self.build_pit_snapshot(raw_df, sim_date, source, use_conservative_lag)
            if not snapshot.empty:
                pit_snapshots.append(snapshot)

        if not pit_snapshots:
            return pd.DataFrame()

        # Concatenate all snapshots
        panel_df = pd.concat(pit_snapshots, ignore_index=True)

        # Pivot to (entity_id × date) format
        # This assumes we have a single value column - in practice more complex
        if "raw_value" in panel_df.columns:
            # For demo, extract a scalar value from raw_value
            # In practice, you'd flatten the raw_value structure
            panel_df["factor_value"] = panel_df["raw_value"].apply(
                lambda x: x if isinstance(x, (int, float)) else (
                    x.get("sentiment_score") if isinstance(x, dict) and "sentiment_score" in x
                    else x.get("occupancy_rate") if isinstance(x, dict) and "occupancy_rate" in x
                    else 0.0
                )
            )

        return panel_df

    def validate_pit_correctness(
        self,
        pit_panel: pd.DataFrame,
        future_returns: pd.DataFrame,
        source: str
    ) -> Dict[str, Any]:
        """
        Validate that PIT correction is working correctly.

        Checks for any future data leakage in the PIT panel.

        Args:
            pit_panel: PIT-corrected data panel
            future_returns: Future returns data for comparison
            source: Data source name

        Returns:
            Validation results dictionary
        """
        results = {
            "future_data_leakage_detected": False,
            "leaked_records": 0,
            "total_records": len(pit_panel),
            "validation_warnings": []
        }

        if pit_panel.empty:
            results["validation_warnings"].append("PIT panel is empty")
            return results

        # Check that no data is from future dates
        # This is a simplified check - in practice you'd do more thorough validation
        merged = pit_panel.merge(
            future_returns,
            left_on=["entity_id", "pit_date"],
            right_on=["entity_id", "date"],
            how="left"
        )

        # Look for suspicious patterns that might indicate future data usage
        if "factor_value" in merged.columns and "future_return" in merged.columns:
            # Check for unrealistically high correlations that might indicate leakage
            correlation = merged["factor_value"].corr(merged["future_return"])
            if abs(correlation) > 0.8:  # Arbitrary threshold
                results["validation_warnings"].append(
                    f"Suspiciously high correlation ({correlation:.3f}) between factor and future returns"
                )

        return results

    def get_pit_statistics(self, source: str) -> Dict[str, Any]:
        """Get PIT correction statistics for a data source"""
        if source not in self.config:
            return {"error": f"No config for source {source}"}

        config = self.config[source]
        return {
            "source": source,
            "typical_lag_days": config.typical_lag_days,
            "conservative_lag_days": config.conservative_lag_days,
            "comment": config.comment
        }


# Default PIT configurations as mentioned in the design document
DEFAULT_PIT_CONFIGS = {
    "satellite_imagery": PITConfig(
        source="satellite_imagery",
        typical_lag_days=2,
        conservative_lag_days=5,
        comment="图像处理 + 特征提取需要额外时间"
    ),
    "credit_card": PITConfig(
        source="credit_card",
        typical_lag_days=5,
        conservative_lag_days=7,
        comment="交易结算 + 匿名化处理"
    ),
    "web_scraping": PITConfig(
        source="web_scraping",
        typical_lag_days=0,
        conservative_lag_days=1,
        comment="实时爬取，但存在服务器时差"
    ),
    "job_postings": PITConfig(
        source="job_postings",
        typical_lag_days=1,
        conservative_lag_days=2,
        comment="职位发布到索引的延迟"
    ),
    "news_sentiment": PITConfig(
        source="news_sentiment",
        typical_lag_days=0,
        conservative_lag_days=1,
        comment="实时或近实时新闻处理"
    )
}