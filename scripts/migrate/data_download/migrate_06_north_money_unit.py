#!/usr/bin/env python3
"""Migration 06: Normalize north_money unit to 元.

FINDING (2026-07-07 scan):
  north_money partitions contain net inflow fields. tushare source
  already reports in 元, so this is likely a no-op for existing data.
  If new sources report in other units, detect() will flag.

Fields: net_inflow, north_net_inflow, south_net_inflow,
        sh_north_net_inflow, sz_north_net_inflow

Detect logic:
  - If _source='tushare' → already 元 (no-op)
  - Heuristic: median > 1e8 → 亿元 (×1e8 → 元)
  - Heuristic: median in [1e4, 1e8) → 万元 (×1e4 → 元)
  - Otherwise → likely already 元, skip
"""

from __future__ import annotations

import logging

import pandas as pd

from migrate_base import BaseMigration

logger = logging.getLogger("migrate.06")

INFLOW_FIELDS = [
    "net_inflow",
    "north_net_inflow",
    "south_net_inflow",
    "sh_north_net_inflow",
    "sz_north_net_inflow",
]


class NorthMoneyUnit(BaseMigration):
    MIGRATION_ID = "06_north_money_unit"
    DESCRIPTION = "Normalize north money flow fields to 元"
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return ["daily/north_money/date=*/data_*.parquet"]

    def detect(self, df: pd.DataFrame) -> list[str]:
        has_source = "_source" in df.columns
        if has_source and (df["_source"] == "tushare").any():
            return []

        changed: list[str] = []
        for col in INFLOW_FIELDS:
            if col not in df.columns:
                continue
            vals = df[col].dropna()
            if len(vals) < 10:
                continue
            median = vals.abs().median()
            if median > 1e8:
                changed.append(f"{col} (亿元 median={median:.2e})")
            elif median >= 1e4:
                changed.append(f"{col} (万元 median={median:.2e})")
        return changed

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        has_source = "_source" in df.columns
        if has_source and (df["_source"] == "tushare").any():
            return df

        for col in INFLOW_FIELDS:
            if col not in df.columns:
                continue
            vals = df[col].dropna()
            if len(vals) < 10:
                continue
            median = vals.abs().median()
            if median > 1e8:
                df[col] = df[col] * 1e8
                logger.debug("  %s ×1e8 (亿元→元)", col)
            elif median >= 1e4:
                df[col] = df[col] * 1e4
                logger.debug("  %s ×1e4 (万元→元)", col)
        return df
