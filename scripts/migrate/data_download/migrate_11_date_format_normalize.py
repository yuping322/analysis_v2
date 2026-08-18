#!/usr/bin/env python3
"""Migration 11: Normalize date column format across all partitions.

FINDING (2026-07-07 scan):
  Some partitions have date columns stored as object (string) or
  datetime.date instead of canonical datetime64[ns] tz-naive.

Fix: use core.date_utils.normalize_dates_in_df() to convert all
date-like columns to datetime64[ns] tz-naive.
"""

from __future__ import annotations

import logging

import pandas as pd
from migrate_base import BaseMigration

logger = logging.getLogger("migrate.11")

try:
    from analysis_v2.core.date_utils import normalize_dates_in_df
except ImportError:
    normalize_dates_in_df = None


class DateFormatNormalize(BaseMigration):
    MIGRATION_ID = "11_date_format_normalize"
    DESCRIPTION = "Normalize all date columns to datetime64[ns] tz-naive"
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return [
            "daily/*/date=*/data_*.parquet",
            "quarterly/*/date=*/data_*.parquet",
            "snapshot/*/date=*/data_*.parquet",
            "event/*/date=*/data_*.parquet",
            "meta/*/data_*.parquet",
        ]

    def detect(self, df: pd.DataFrame) -> list[str]:
        if normalize_dates_in_df is None:
            return ["date_utils not available, install analysis_v2"]

        issues: list[str] = []
        for col in df.columns:
            if col in (
                "date",
                "trade_date",
                "end_date",
                "ann_date",
                "report_date",
                "pub_date",
            ):
                if df[col].dtype.name == "object":
                    issues.append(f"{col} is object type")
                elif str(df[col].dtype) == "datetime64[ns, UTC]":
                    issues.append(f"{col} is tz-aware")
                elif (
                    hasattr(df[col].dtype, "name")
                    and "date" in df[col].dtype.name.lower()
                ):
                    issues.append(f"{col} is non-standard datetime type")
        return issues

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        if normalize_dates_in_df is not None:
            df = normalize_dates_in_df(df)
        else:
            for col in df.columns:
                if df[col].dtype.name == "object":
                    try:
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                    except Exception:
                        pass
        return df
