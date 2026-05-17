"""
PIT Dataset Builder - Core Algorithm Layer

Handles Point-in-Time data correction with three temporal dimensions:
- as_of_date: When the data was known/available
- received_at: When the data was ingested into the system
- event_time: When the event actually occurred

Features:
- Timezone-aware processing (UTC normalization)
- Data revision handling (version history)
- Correctness validation suite
- Automatic trap detection (financial reporting dates, etc.)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import exchange_calendars as xcals
import pandas as pd
import pytz

logger = logging.getLogger(__name__)


@dataclass
class PITConfig:
    """Configuration for PIT correction"""

    source: str
    typical_lag_days: int
    conservative_lag_days: int
    timezone: str = "UTC"  # Default to UTC
    revision_enabled: bool = False
    trap_detection: bool = True
    comment: str = ""


@dataclass
class PITValidationResult:
    """Result of PIT correctness validation"""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    leakage_detected: bool = False
    leaked_records: int = 0
    total_records: int = 0


class PITDatasetBuilder:
    """
    Builder for Point-in-Time datasets with enhanced temporal handling.

    Handles three time dimensions:
    1. event_time: When the event occurred
    2. as_of_date: When the data was known/available
    3. received_at: When data was ingested into the system
    """

    def __init__(self, config: dict[str, PITConfig], calendar: str = "XNYS"):
        """
        Initialize PIT Dataset Builder

        Args:
            config: Dictionary mapping source names to PITConfig
            calendar: Exchange calendar name (e.g., 'XNYS', 'SSE')
        """
        self.config = config
        self.calendar = xcals.get_calendar(calendar)
        self.utc = pytz.UTC

    @classmethod
    def from_yaml_config(
        cls, config_path: str, calendar: str = "XNYS"
    ) -> PITDatasetBuilder:
        """Create builder from YAML configuration"""
        import yaml

        with open(config_path, encoding="utf-8") as f:
            config_data = yaml.safe_load(f)

        configs = {}
        for source, settings in config_data.get("pit_configs", {}).items():
            configs[source] = PITConfig(
                source=source,
                typical_lag_days=settings["typical_lag_days"],
                conservative_lag_days=settings["conservative_lag_days"],
                timezone=settings.get("timezone", "UTC"),
                revision_enabled=settings.get("revision_enabled", False),
                trap_detection=settings.get("trap_detection", True),
                comment=settings.get("comment", ""),
            )

        return cls(configs, calendar)

    def _normalize_timezone(
        self, df: pd.DataFrame, time_columns: list[str]
    ) -> pd.DataFrame:
        """Normalize time columns to UTC timezone"""
        df = df.copy()

        for col in time_columns:
            if col in df.columns:
                # Convert to datetime if not already
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    df[col] = pd.to_datetime(df[col], errors="coerce")

                # Handle timezone
                if df[col].dt.tz is None:
                    # Assume Asia/Shanghai local time
                    df[col] = df[col].dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC")
                else:
                    df[col] = df[col].dt.tz_convert("UTC")

        return df

    def _detect_temporal_traps(self, df: pd.DataFrame, source: str) -> list[str]:
        """Detect common temporal traps in financial data"""
        warnings = []

        if source in ["financials", "earnings", "reports"]:
            # Financial reporting trap: earnings announced after period end
            if "fiscal_period_end" in df.columns and "announced_date" in df.columns:
                late_announcements = df[
                    (df["announced_date"] - df["fiscal_period_end"]).dt.days > 60
                ]
                if not late_announcements.empty:
                    warnings.append(
                        f"Detected {len(late_announcements)} potentially late financial announcements"
                    )

        # General trap: event_time after received_at
        if "event_time" in df.columns and "received_at" in df.columns:
            future_events = df[df["event_time"] > df["received_at"]]
            if not future_events.empty:
                warnings.append(
                    f"Detected {len(future_events)} events with event_time after received_at"
                )

        # Trading calendar trap: data on non-trading days
        if "as_of_date" in df.columns:
            dates = pd.to_datetime(df["as_of_date"]).dt.date.unique()
            non_trading = []
            for d in dates:
                if not self.calendar.is_session(d):
                    non_trading.append(d)
            if non_trading:
                warnings.append(f"Data found on non-trading days: {non_trading[:5]}...")

        return warnings

    def build_pit_snapshot(
        self,
        raw_df: pd.DataFrame,
        as_of_date: date,
        source: str,
        use_conservative_lag: bool = True,
        include_revisions: bool = False,
    ) -> tuple[pd.DataFrame, PITValidationResult]:
        """
        Build PIT snapshot for a specific date with validation

        Args:
            raw_df: Raw data with temporal columns
            as_of_date: Target date for PIT snapshot
            source: Data source name
            use_conservative_lag: Use conservative lag estimates
            include_revisions: Include revision history

        Returns:
            Tuple of (PIT snapshot DataFrame, validation result)
        """
        validation = PITValidationResult(is_valid=True, total_records=len(raw_df))

        if source not in self.config:
            logger.warning(f"No PIT config for {source}, using defaults")
            config = PITConfig(
                source=source, typical_lag_days=1, conservative_lag_days=2
            )
        else:
            config = self.config[source]

        # Normalize timezones
        time_cols = ["event_time", "received_at", "as_of_date"]
        raw_df = self._normalize_timezone(raw_df, time_cols)

        # Detect temporal traps
        if config.trap_detection:
            trap_warnings = self._detect_temporal_traps(raw_df, source)
            validation.warnings.extend(trap_warnings)

        # Determine cutoff time (end of trading day)
        cutoff_datetime = self.utc.localize(
            datetime.combine(as_of_date, datetime.max.time())
        )

        # Apply lag adjustment
        lag_days = (
            config.conservative_lag_days
            if use_conservative_lag
            else config.typical_lag_days
        )
        cutoff_datetime -= timedelta(days=lag_days)

        # Filter available data based on received_at
        if "received_at" in raw_df.columns:
            available_data = raw_df[raw_df["received_at"] <= cutoff_datetime].copy()
        else:
            # Fallback to as_of_date + lag
            available_data = raw_df[
                pd.to_datetime(raw_df["as_of_date"]) + timedelta(days=lag_days)
                <= cutoff_datetime
            ].copy()

        if available_data.empty:
            validation.warnings.append(
                f"No data available for {as_of_date} after lag adjustment"
            )
            return pd.DataFrame(), validation

        # Handle revisions if enabled
        if config.revision_enabled and include_revisions:
            available_data: pd.DataFrame = self._resolve_revisions(
                available_data, source
            )

        # Group by entity and take latest available
        if "entity_id" not in available_data.columns:
            available_data = available_data.copy()
            available_data["entity_id"] = available_data.get(
                "symbol", available_data.index
            )

        # Sort by temporal priority: received_at desc, then as_of_date desc, then event_time desc
        sort_cols: list[str] = []
        for col in ["received_at", "as_of_date", "event_time"]:
            if col in available_data.columns:
                sort_cols.append(col)

        available_data = available_data.sort_values(sort_cols, ascending=False)

        # Take most recent per entity
        pit_snapshot = available_data.groupby("entity_id").first().reset_index()

        # Add PIT metadata
        pit_snapshot["pit_date"] = as_of_date
        pit_snapshot["pit_lag_days_used"] = lag_days
        pit_snapshot["pit_cutoff_datetime"] = cutoff_datetime

        # Validate for future data leakage
        validation = self._validate_no_leakage(pit_snapshot, raw_df, cutoff_datetime)

        logger.info(
            f"PIT snapshot for {as_of_date}: {len(pit_snapshot)} entities from {source}"
        )

        return pit_snapshot, validation

    def _resolve_revisions(self, df: pd.DataFrame, source: str) -> pd.DataFrame:
        """Handle data revisions by keeping latest version per entity-period"""
        if "revision_id" not in df.columns and "version" not in df.columns:
            return df

        # Group by entity and period, take latest revision
        group_cols = ["entity_id"]
        if "fiscal_period" in df.columns:
            group_cols.append("fiscal_period")
        elif "period_end" in df.columns:
            group_cols.append("period_end")

        df = df.sort_values(["revision_id", "version"], ascending=False)
        return df.groupby(group_cols).first().reset_index()

    def _validate_no_leakage(
        self,
        pit_snapshot: pd.DataFrame,
        raw_df: pd.DataFrame,
        cutoff_datetime: datetime,
    ) -> PITValidationResult:
        """Validate that no future data leaked into PIT snapshot"""
        validation = PITValidationResult(total_records=len(pit_snapshot), is_valid=True)

        # Check received_at is before cutoff
        if "received_at" in pit_snapshot.columns:
            future_data = pit_snapshot[pit_snapshot["received_at"] > cutoff_datetime]
            if not future_data.empty:
                validation.is_valid = False
                validation.leakage_detected = True
                validation.leaked_records = len(future_data)
                validation.errors.append(
                    f"Found {len(future_data)} records with received_at after cutoff"
                )

        # Check for suspiciously predictive patterns
        # (This is a simplified check - in practice would use statistical tests)

        return validation

    def build_pit_panel(
        self,
        raw_df: pd.DataFrame,
        start_date: date,
        end_date: date,
        source: str,
        use_conservative_lag: bool = True,
    ) -> tuple[pd.DataFrame, list[PITValidationResult]]:
        """
        Build PIT panel for date range

        Returns:
            Tuple of (panel DataFrame, list of validation results per date)
        """
        # Get trading days in range
        trading_days = self.calendar.sessions_in_range(
            pd.Timestamp(start_date), pd.Timestamp(end_date)
        ).date.tolist()

        pit_snapshots = []
        validations = []

        for sim_date in trading_days:
            snapshot, validation = self.build_pit_snapshot(
                raw_df, sim_date, source, use_conservative_lag
            )
            if not snapshot.empty:
                pit_snapshots.append(snapshot)
            validations.append(validation)

        if not pit_snapshots:
            return pd.DataFrame(), validations

        # Concatenate snapshots
        panel_df = pd.concat(pit_snapshots, ignore_index=True)

        return panel_df, validations

    def validate_pit_correctness(
        self, pit_panel: pd.DataFrame, future_returns: pd.DataFrame, source: str
    ) -> PITValidationResult:
        """
        Comprehensive PIT correctness validation
        """
        validation = PITValidationResult(is_valid=True, total_records=len(pit_panel))

        if pit_panel.empty:
            validation.warnings.append("PIT panel is empty")
            return validation

        # Merge with future returns
        merged = pit_panel.merge(
            future_returns,
            left_on=["entity_id", "pit_date"],
            right_on=["entity_id", "date"],
            how="left",
        )

        # Statistical tests for leakage
        if "factor_value" in merged.columns and "future_return" in merged.columns:
            # Remove NaN values
            clean_data = merged.dropna(subset=["factor_value", "future_return"])

            if len(clean_data) > 10:  # Minimum sample for correlation
                fv = clean_data["factor_value"]
                fr = clean_data["future_return"]
                correlation = fv.corr(fr)
                if abs(correlation) > 0.9:  # Very high correlation suggests leakage
                    validation.leakage_detected = True
                    validation.errors.append(
                        f"Suspiciously high correlation ({correlation:.3f}) suggests future leakage"
                    )

        # Check temporal ordering
        if "received_at" in pit_panel.columns and "pit_date" in pit_panel.columns:
            invalid_order = pit_panel[
                pit_panel["received_at"]
                > pd.to_datetime(pit_panel["pit_date"]) + timedelta(days=1)
            ]
            if not invalid_order.empty:
                validation.errors.append(
                    f"Found {len(invalid_order)} records where received_at is after pit_date + 1 day"
                )

        validation.is_valid = len(validation.errors) == 0

        return validation


# Default configurations for common data sources
DEFAULT_PIT_CONFIGS = {
    "financials": PITConfig(
        source="financials",
        typical_lag_days=2,
        conservative_lag_days=5,
        timezone="America/New_York",  # US market reporting
        revision_enabled=True,
        trap_detection=True,
        comment="Financial statements with revision history",
    ),
    "satellite_imagery": PITConfig(
        source="satellite_imagery",
        typical_lag_days=2,
        conservative_lag_days=5,
        timezone="UTC",
        revision_enabled=False,
        trap_detection=False,
        comment="Satellite data processing lag",
    ),
    "credit_card": PITConfig(
        source="credit_card",
        typical_lag_days=5,
        conservative_lag_days=7,
        timezone="UTC",
        revision_enabled=False,
        trap_detection=True,
        comment="Transaction settlement delays",
    ),
    "news_sentiment": PITConfig(
        source="news_sentiment",
        typical_lag_days=0,
        conservative_lag_days=1,
        timezone="UTC",
        revision_enabled=False,
        trap_detection=True,
        comment="Real-time news processing",
    ),
}
