"""
Frequency Aligner - Core Algorithm Layer

Handles frequency alignment for multi-source temporal data:
- Real trading calendar integration (exchange_calendars)
- Adaptive forward-fill strategies
- Cross-sectional date unification
- Cross-market timezone handling
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import exchange_calendars as xcals
import pandas as pd
import pytz

logger = logging.getLogger(__name__)


@dataclass
class FrequencyConfig:
    """Configuration for frequency alignment"""

    source: str
    base_frequency: str  # 'D', 'H', 'T' (minutes), etc.
    calendar: str  # Exchange calendar name
    timezone: str
    forward_fill_limit: int | None = None  # Max periods to forward fill
    adaptive_fill: bool = True
    cross_market_alignment: bool = False
    comment: str = ""


@dataclass
class AlignmentResult:
    """Result of frequency alignment operation"""

    aligned_df: pd.DataFrame
    fill_statistics: dict[str, Any]
    gaps_filled: int
    total_gaps: int
    success: bool


class FrequencyAligner:
    """
    Aligns data to consistent frequencies across multiple timezones and calendars.

    Handles:
    - Trading day alignment
    - Cross-market timezone conversion
    - Adaptive forward/backward filling
    - Missing data gap detection and filling
    """

    def __init__(self, configs: dict[str, FrequencyConfig]):
        """
        Initialize Frequency Aligner

        Args:
            configs: Dictionary mapping source names to FrequencyConfig
        """
        self.configs = configs
        self.calendars = {}
        self.utc = pytz.UTC

        # Load calendars
        for config in configs.values():
            if config.calendar not in self.calendars:
                try:
                    self.calendars[config.calendar] = xcals.get_calendar(
                        config.calendar
                    )
                except Exception as e:
                    logger.warning(f"Failed to load calendar {config.calendar}: {e}")
                    # Fallback to NYSE calendar
                    self.calendars[config.calendar] = xcals.get_calendar("XNYS")

    @classmethod
    def from_yaml_config(cls, config_path: str) -> FrequencyAligner:
        """Create aligner from YAML configuration"""
        import yaml

        with open(config_path, encoding="utf-8") as f:
            config_data = yaml.safe_load(f)

        configs = {}
        for source, settings in config_data.get("frequency_configs", {}).items():
            configs[source] = FrequencyConfig(
                source=source,
                base_frequency=settings["base_frequency"],
                calendar=settings["calendar"],
                timezone=settings["timezone"],
                forward_fill_limit=settings.get("forward_fill_limit"),
                adaptive_fill=settings.get("adaptive_fill", True),
                cross_market_alignment=settings.get("cross_market_alignment", False),
                comment=settings.get("comment", ""),
            )

        return cls(configs)

    def align_to_trading_calendar(
        self, df: pd.DataFrame, source: str, start_date: date, end_date: date
    ) -> pd.DataFrame:
        """
        Align data to trading calendar dates

        Args:
            df: DataFrame with datetime index or date column
            source: Data source name
            start_date: Start date for alignment
            end_date: End date for alignment

        Returns:
            DataFrame aligned to trading calendar
        """
        config = self.configs.get(source)
        if not config:
            logger.warning(f"No config for {source}, using defaults")
            config = FrequencyConfig(
                source=source, base_frequency="D", calendar="XSHG", timezone="Asia/Shanghai"
            )

        calendar = self.calendars[config.calendar]

        # Get trading days in range
        trading_days = calendar.sessions_in_range(
            pd.Timestamp(start_date), pd.Timestamp(end_date)
        )

        # Convert to target timezone
        target_tz = pytz.timezone(config.timezone)
        trading_days = (
            trading_days.tz_convert(target_tz)
            if trading_days.tz
            else trading_days.tz_localize(target_tz)
        )

        # Ensure df has datetime index
        df = df.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            date_col = None
            for col in ["date", "as_of_date", "timestamp"]:
                if col in df.columns:
                    date_col = col
                    break
            if date_col:
                df.index = pd.to_datetime(df[date_col])
                df = df.drop(columns=[date_col])

        # Localize to UTC if naive
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        # Convert to trading day starts (market open)
        trading_day_starts = (
            trading_days.normalize()
        )  # Set to midnight in target timezone

        # Reindex to trading days
        aligned_df = df.reindex(trading_day_starts, method=None)  # No fill yet

        return aligned_df

    def adaptive_forward_fill(
        self, df: pd.DataFrame, source: str, max_gap_days: int | None = None
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Apply adaptive forward fill based on data characteristics

        Args:
            df: DataFrame to fill
            source: Data source name
            max_gap_days: Maximum gap to fill (overrides config)

        Returns:
            Tuple of (filled DataFrame, fill statistics)
        """
        config = self.configs.get(source)
        fill_limit = max_gap_days or (config.forward_fill_limit if config else 7)

        df_filled = df.copy()
        fill_stats = {
            "total_na_before": df.isna().sum().sum(),
            "gaps_filled": 0,
            "max_gap_filled": 0,
            "fill_method": "adaptive_ffill",
        }

        # Detect gaps
        if isinstance(df.index, pd.DatetimeIndex):
            gaps = df.index.to_series().diff().dt.days > 1
            gap_sizes = df.index.to_series().diff().dt.days[gaps]
            fill_stats["total_gaps"] = gaps.sum()
            fill_stats["avg_gap_size"] = gap_sizes.mean() if not gap_sizes.empty else 0

        # Adaptive fill strategy
        if config and config.adaptive_fill:
            # For financial data, be more conservative on weekends/holidays
            for col in df.columns:
                if df[col].dtype in ["float64", "int64"]:
                    # Forward fill within limits
                    df_filled[col] = df[col].ffill(limit=fill_limit)

                    # Track fills
                    fills_made = df[col].isna() & df_filled[col].notna()
                    fill_stats["gaps_filled"] += fills_made.sum()
        else:
            # Simple forward fill
            df_filled = df.ffill(limit=fill_limit)

        fill_stats["total_na_after"] = df_filled.isna().sum().sum()

        return df_filled, fill_stats

    def unify_cross_sectional_dates(
        self,
        dataframes: dict[str, pd.DataFrame],
        target_date: date,
        tolerance_hours: int = 24,
    ) -> pd.DataFrame:
        """
        Unify dates across multiple data sources for cross-sectional analysis

        Args:
            dataframes: Dict of source_name -> DataFrame
            target_date: Target date to align to
            tolerance_hours: Hours tolerance for date matching

        Returns:
            Unified DataFrame with aligned dates
        """
        unified_data = {}

        target_datetime = self.utc.localize(
            datetime.combine(target_date, datetime.min.time())
        )

        for source, df in dataframes.items():
            # Find closest date within tolerance
            if isinstance(df.index, pd.DatetimeIndex):
                time_diffs = abs(df.index - target_datetime)
                closest_idx = time_diffs.idxmin()

                if time_diffs[closest_idx] <= timedelta(hours=tolerance_hours):
                    unified_data[source] = df.loc[closest_idx]
                else:
                    logger.warning(
                        f"No {source} data within {tolerance_hours}h of {target_date}"
                    )

        # Combine into single row
        if unified_data:
            combined = pd.DataFrame(unified_data).T
            combined.index.name = "source"
            return combined
        return pd.DataFrame()

    def handle_cross_market_timezones(
        self, df: pd.DataFrame, source: str, target_timezone: str = "UTC"
    ) -> pd.DataFrame:
        """
        Handle timezone conversion for cross-market data

        Args:
            df: DataFrame with datetime index
            source: Data source name
            target_timezone: Target timezone for alignment

        Returns:
            DataFrame with converted timezones
        """
        config = self.configs.get(source)
        if not config:
            return df

        df = df.copy()

        # Ensure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            return df

        # Convert from source timezone to target
        source_tz = pytz.timezone(config.timezone)
        target_tz = pytz.timezone(target_timezone)

        if df.index.tz is None:
            # Assume source timezone if naive
            df.index = df.index.tz_localize(source_tz)

        df.index = df.index.tz_convert(target_tz)

        return df

    def align_multiple_sources(
        self,
        dataframes: dict[str, pd.DataFrame],
        start_date: date,
        end_date: date,
        target_frequency: str = "D",
    ) -> tuple[pd.DataFrame, dict[str, AlignmentResult]]:
        """
        Align multiple data sources to common frequency and calendar

        Args:
            dataframes: Dict of source_name -> DataFrame
            start_date: Start date
            end_date: End date
            target_frequency: Target frequency ('D', 'H', etc.)

        Returns:
            Tuple of (aligned panel DataFrame, alignment results per source)
        """
        results = {}

        # Align each source individually
        aligned_sources = {}
        for source, df in dataframes.items():
            try:
                # Align to trading calendar
                calendar_aligned = self.align_to_trading_calendar(
                    df, source, start_date, end_date
                )

                # Apply forward fill
                filled_df, fill_stats = self.adaptive_forward_fill(
                    calendar_aligned, source
                )

                # Handle cross-market timezones
                if self.configs[source].cross_market_alignment:
                    filled_df = self.handle_cross_market_timezones(filled_df, source)

                aligned_sources[source] = filled_df

                results[source] = AlignmentResult(
                    aligned_df=filled_df,
                    fill_statistics=fill_stats,
                    gaps_filled=fill_stats["gaps_filled"],
                    total_gaps=fill_stats.get("total_gaps", 0),
                    success=True,
                )

            except Exception as e:
                logger.error(f"Failed to align {source}: {e}")
                results[source] = AlignmentResult(
                    aligned_df=pd.DataFrame(),
                    fill_statistics={},
                    gaps_filled=0,
                    total_gaps=0,
                    success=False,
                )

        # Create unified panel
        if aligned_sources:
            # Get union of all dates
            all_dates = set()
            for df in aligned_sources.values():
                if isinstance(df.index, pd.DatetimeIndex):
                    all_dates.update(df.index)

            all_dates = sorted(all_dates)

            # Reindex all to common date range
            panel_data = {}
            for source, df in aligned_sources.items():
                reindexed = df.reindex(all_dates)
                # Flatten to single level if needed
                if isinstance(reindexed.columns, pd.MultiIndex):
                    reindexed.columns = [
                        f"{source}_{col[1]}" for col in reindexed.columns
                    ]
                else:
                    reindexed.columns = [f"{source}_{col}" for col in reindexed.columns]
                panel_data.update(reindexed.to_dict("series"))

            panel_df = pd.DataFrame(panel_data)
            panel_df.index = all_dates
        else:
            panel_df = pd.DataFrame()

        return panel_df, results


class VWAPAligner:
    """
    VWAP (Volume Weighted Average Price) 对齐器

    将日内高频数据按成交量加权聚合为日频 VWAP，
    作为 FrequencyAligner 的上游预处理步骤。
    """

    @staticmethod
    def align_to_daily(
        data: pd.DataFrame,
        value_column: str = "price",
        timestamp_column: str = "timestamp",
        volume_column: str = "volume",
    ) -> pd.DataFrame:
        if data.empty:
            return pd.DataFrame()

        df = data.copy()
        df[timestamp_column] = pd.to_datetime(df[timestamp_column])
        df["date"] = df[timestamp_column].dt.date

        def _vwap(group):
            pv = (group[value_column] * group[volume_column]).sum()
            tv = group[volume_column].sum()
            return pv / tv if tv > 0 else float("nan")

        daily = df.groupby("date").apply(_vwap).reset_index()
        daily.columns = ["date", value_column]
        daily["date"] = pd.to_datetime(daily["date"])
        return daily


class LastValueAligner:
    """
    最后值对齐器

    取每个交易日最后一条观测值作为日频代表值，
    适用于 news_sentiment 等高频信号数据。
    """

    @staticmethod
    def align_to_daily(
        data: pd.DataFrame,
        value_column: str = "value",
        timestamp_column: str = "timestamp",
    ) -> pd.DataFrame:
        if data.empty:
            return pd.DataFrame()

        df = data.copy()
        df[timestamp_column] = pd.to_datetime(df[timestamp_column])
        df["date"] = df[timestamp_column].dt.date

        daily: pd.DataFrame = (
            df.groupby("date").last().reset_index()[["date", value_column]]
        )
        daily["date"] = pd.to_datetime(daily["date"])
        return daily


# Default frequency configurations
DEFAULT_FREQUENCY_CONFIGS = {
    "equity_prices": FrequencyConfig(
        source="equity_prices",
        base_frequency="D",
        calendar="XNYS",
        timezone="America/New_York",
        forward_fill_limit=5,
        adaptive_fill=True,
        cross_market_alignment=True,
        comment="US equity daily prices",
    ),
    "futures_prices": FrequencyConfig(
        source="futures_prices",
        base_frequency="H",
        calendar="CME",
        timezone="America/Chicago",
        forward_fill_limit=24,
        adaptive_fill=True,
        cross_market_alignment=True,
        comment="Futures hourly data",
    ),
    "macro_indicators": FrequencyConfig(
        source="macro_indicators",
        base_frequency="D",
        calendar="XNYS",
        timezone="UTC",
        forward_fill_limit=30,
        adaptive_fill=False,
        cross_market_alignment=False,
        comment="Macro data with longer lags",
    ),
    "news_sentiment": FrequencyConfig(
        source="news_sentiment",
        base_frequency="H",
        calendar="XNYS",
        timezone="UTC",
        forward_fill_limit=1,
        adaptive_fill=True,
        cross_market_alignment=False,
        comment="High-frequency news data",
    ),
}
