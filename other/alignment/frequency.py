"""
Layer 3: Multi-frequency Alignment

Aligns data from different frequencies (daily, weekly, monthly, quarterly)
to a common daily frequency for factor computation.
"""

from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
import pandas as pd
import numpy as np
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class TradingCalendar:
    """
    Simple trading calendar for determining trading days
    """

    def __init__(self, holidays: Optional[List[date]] = None):
        self.holidays = set(holidays or [])

    def is_trading_day(self, check_date: date) -> bool:
        """Check if a date is a trading day (weekday and not holiday)"""
        return (check_date.weekday() < 5 and  # Monday-Friday
                check_date not in self.holidays)

    def trading_days(self, start_date: date, end_date: date) -> List[date]:
        """Get list of trading days between start and end dates"""
        current = start_date
        trading_days = []

        while current <= end_date:
            if self.is_trading_day(current):
                trading_days.append(current)
            current += timedelta(days=1)

        return trading_days

    def next_trading_day(self, from_date: date) -> date:
        """Get the next trading day after from_date"""
        current = from_date + timedelta(days=1)
        while not self.is_trading_day(current):
            current += timedelta(days=1)
        return current


class FrequencyAligner(ABC):
    """
    Base class for frequency alignment strategies
    """

    def __init__(self, trading_calendar: TradingCalendar):
        self.calendar = trading_calendar

    @abstractmethod
    def align_to_daily(
        self,
        data: pd.DataFrame,
        value_column: str,
        date_column: str = "date",
        max_fill_days: int = 63
    ) -> pd.DataFrame:
        """
        Align data to daily frequency

        Args:
            data: Input data with dates and values
            value_column: Column containing the values to align
            date_column: Column containing the dates
            max_fill_days: Maximum days to forward-fill

        Returns:
            Daily-aligned DataFrame
        """
        pass


class ForwardFillAligner(FrequencyAligner):
    """
    Forward-fill aligner for low-frequency data (weekly, monthly, quarterly)

    Maintains the last known value until new data arrives or max_fill_days is reached.
    """

    def align_to_daily(
        self,
        data: pd.DataFrame,
        value_column: str,
        date_column: str = "date",
        max_fill_days: int = 63
    ) -> pd.DataFrame:
        """
        Forward-fill values to daily frequency with expiration

        Args:
            data: DataFrame with date and value columns
            value_column: Column to forward-fill
            date_column: Date column name
            max_fill_days: Maximum days to fill before setting NaN

        Returns:
            DataFrame with daily dates and forward-filled values
        """
        if data.empty:
            return pd.DataFrame()

        # Ensure date column is datetime
        data = data.copy()
        data[date_column] = pd.to_datetime(data[date_column])

        # Sort by date
        data = data.sort_values(date_column)

        # Get all trading days in the range
        start_date = data[date_column].min().date()
        end_date = data[date_column].max().date()
        all_trading_days = self.calendar.trading_days(start_date, end_date)

        # Create target DataFrame with all trading days
        target_df = pd.DataFrame({
            date_column: pd.to_datetime(all_trading_days)
        })

        # Merge with source data
        merged = target_df.merge(
            data[[date_column, value_column]],
            on=date_column,
            how='left'
        )

        # Forward fill with limit
        merged[value_column] = merged[value_column].fillna(method='ffill', limit=max_fill_days)

        return merged


class VWAPAligner(FrequencyAligner):
    """
    VWAP (Volume Weighted Average Price) aligner for intraday data

    Aggregates high-frequency data to daily VWAP values.
    """

    def align_to_daily(
        self,
        data: pd.DataFrame,
        value_column: str,
        date_column: str = "date",
        volume_column: str = "volume"
    ) -> pd.DataFrame:
        """
        Calculate daily VWAP from intraday data

        Args:
            data: Intraday data with timestamps, prices, and volumes
            value_column: Price column
            date_column: Timestamp column
            volume_column: Volume column

        Returns:
            Daily VWAP DataFrame
        """
        if data.empty:
            return pd.DataFrame()

        # Ensure timestamp column is datetime
        data = data.copy()
        data[date_column] = pd.to_datetime(data[date_column])

        # Extract date for grouping
        data['date'] = data[date_column].dt.date

        # Calculate VWAP per day
        def calculate_vwap(group):
            price_volume = (group[value_column] * group[volume_column]).sum()
            total_volume = group[volume_column].sum()
            return price_volume / total_volume if total_volume > 0 else np.nan

        daily_vwap = data.groupby('date').apply(calculate_vwap).reset_index()
        daily_vwap.columns = ['date', value_column]
        daily_vwap['date'] = pd.to_datetime(daily_vwap['date'])

        return daily_vwap


class LastValueAligner(FrequencyAligner):
    """
    Last value aligner for hourly/daily data

    Takes the last value of each trading day.
    """

    def align_to_daily(
        self,
        data: pd.DataFrame,
        value_column: str,
        date_column: str = "date",
        max_fill_days: int = 1
    ) -> pd.DataFrame:
        """
        Take last value per trading day

        Args:
            data: Time series data
            value_column: Value column
            date_column: Date/timestamp column
            max_fill_days: Not used for this aligner

        Returns:
            Daily data with last values
        """
        if data.empty:
            return pd.DataFrame()

        data = data.copy()
        data[date_column] = pd.to_datetime(data[date_column])
        data['date'] = data[date_column].dt.date

        # Get last value per date
        daily_data = data.groupby('date').last().reset_index()
        daily_data['date'] = pd.to_datetime(daily_data['date'])
        daily_data = daily_data[['date', value_column]]

        return daily_data


class FrequencyAlignmentPipeline:
    """
    Pipeline for aligning multiple data sources to common daily frequency
    """

    def __init__(self, trading_calendar: TradingCalendar):
        self.calendar = trading_calendar
        self.aligners = {
            "forward_fill": ForwardFillAligner(trading_calendar),
            "vwap": VWAPAligner(trading_calendar),
            "last_value": LastValueAligner(trading_calendar)
        }

    def align_data_source(
        self,
        data: pd.DataFrame,
        source_config: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Align a data source to daily frequency

        Args:
            data: Raw data to align
            source_config: Configuration for this source
                {
                    "value_column": "column_name",
                    "date_column": "date",
                    "alignment_method": "forward_fill|vwap|last_value",
                    "max_fill_days": 63,
                    "volume_column": "volume"  # for VWAP
                }

        Returns:
            Daily-aligned data
        """
        method = source_config.get("alignment_method", "forward_fill")
        value_column = source_config.get("value_column", "value")
        date_column = source_config.get("date_column", "date")
        max_fill_days = source_config.get("max_fill_days", 63)

        if method not in self.aligners:
            raise ValueError(f"Unknown alignment method: {method}")

        aligner = self.aligners[method]

        if method == "vwap":
            volume_column = source_config.get("volume_column", "volume")
            return aligner.align_to_daily(data, value_column, date_column, volume_column)
        else:
            return aligner.align_to_daily(data, value_column, date_column, max_fill_days)

    def align_multiple_sources(
        self,
        data_sources: Dict[str, pd.DataFrame],
        alignment_configs: Dict[str, Dict[str, Any]]
    ) -> Dict[str, pd.DataFrame]:
        """
        Align multiple data sources to daily frequency

        Args:
            data_sources: Dictionary of source_name -> DataFrame
            alignment_configs: Dictionary of source_name -> config

        Returns:
            Dictionary of aligned DataFrames
        """
        aligned_data = {}

        for source_name, data in data_sources.items():
            if source_name in alignment_configs:
                config = alignment_configs[source_name]
                try:
                    aligned = self.align_data_source(data, config)
                    aligned_data[source_name] = aligned
                    logger.info(f"Aligned {source_name}: {len(aligned)} daily records")
                except Exception as e:
                    logger.error(f"Failed to align {source_name}: {e}")
            else:
                logger.warning(f"No alignment config for {source_name}, skipping")

        return aligned_data

    def create_unified_panel(
        self,
        aligned_data: Dict[str, pd.DataFrame],
        entity_column: str = "entity_id",
        date_column: str = "date"
    ) -> pd.DataFrame:
        """
        Create a unified panel from aligned data sources

        Args:
            aligned_data: Dictionary of aligned DataFrames
            entity_column: Column name for entity identifier
            date_column: Column name for date

        Returns:
            Unified panel (entity × date × sources)
        """
        if not aligned_data:
            return pd.DataFrame()

        # Get all unique entities and dates
        all_entities = set()
        all_dates = set()

        for df in aligned_data.values():
            if entity_column in df.columns:
                all_entities.update(df[entity_column].unique())
            if date_column in df.columns:
                all_dates.update(df[date_column].unique())

        all_entities = sorted(list(all_entities))
        all_dates = sorted(list(all_dates))

        # Create multi-index for the panel
        index = pd.MultiIndex.from_product(
            [all_entities, all_dates],
            names=[entity_column, date_column]
        )

        panel = pd.DataFrame(index=index)

        # Add each data source as a column
        for source_name, df in aligned_data.items():
            if entity_column in df.columns and date_column in df.columns:
                # Pivot to entity × date format
                source_panel = df.pivot(
                    index=entity_column,
                    columns=date_column,
                    values=df.columns.difference([entity_column, date_column])[0]  # First value column
                )

                # Add to main panel
                panel[source_name] = source_panel.stack()

        return panel.reset_index()


# Default alignment configurations for different data types
DEFAULT_ALIGNMENT_CONFIGS = {
    "satellite_imagery": {
        "alignment_method": "forward_fill",
        "value_column": "occupancy_rate",
        "max_fill_days": 30
    },
    "credit_card": {
        "alignment_method": "forward_fill",
        "value_column": "total_spending",
        "max_fill_days": 30
    },
    "job_postings": {
        "alignment_method": "forward_fill",
        "value_column": "new_postings",
        "max_fill_days": 7
    },
    "news_sentiment": {
        "alignment_method": "last_value",
        "value_column": "sentiment_score",
        "max_fill_days": 1
    }
}