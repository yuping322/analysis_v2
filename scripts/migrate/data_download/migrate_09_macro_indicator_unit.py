#!/usr/bin/env python3
"""Migration 09: Add unit column to macro_indicator.

FINDING (2026-07-07 scan):
  macro_indicator partitions lack a `unit` column to describe
  measurement units per indicator.

Canonical units:
  - cpi_yoy, cpi_core_yoy, ppi_yoy → "pct"
  - gdp, gdp_yoy, m2, m2_yoy → "亿元"
  - pmi_manufacturing, pmi_non_manufacturing → "point"
  - others → infer from name suffix

Detection: `unit` column exists and has any non-null value.
"""

from __future__ import annotations

import logging

import pandas as pd
from migrate_base import BaseMigration

logger = logging.getLogger("migrate.09")

UNIT_MAP: dict[str, str] = {
    "cpi_yoy": "pct",
    "cpi_core_yoy": "pct",
    "ppi_yoy": "pct",
    "gdp": "亿元",
    "gdp_yoy": "亿元",
    "m2": "亿元",
    "m2_yoy": "亿元",
    "m1": "亿元",
    "m0": "亿元",
    "pmi_manufacturing": "point",
    "pmi_non_manufacturing": "point",
    "industrial_production_yoy": "pct",
    "retail_sales_yoy": "pct",
    "fixed_asset_investment_yoy": "pct",
    "export_yoy": "pct",
    "import_yoy": "pct",
    "lpr_1y": "pct",
    "lpr_5y": "pct",
    "mlf_rate": "pct",
    "slo_rate": "pct",
    "reserve_requirement_ratio": "pct",
    "fx_reserve": "亿美元",
}


def _infer_unit(col: str) -> str:
    if col in UNIT_MAP:
        return UNIT_MAP[col]
    if col.endswith("_yoy") or col.endswith("_rate") or col.endswith("_ratio"):
        return "pct"
    if col.endswith("_value") or col in ("gdp", "m2", "m1", "m0"):
        return "亿元"
    return "unknown"


class MacroIndicatorUnit(BaseMigration):
    MIGRATION_ID = "09_macro_indicator_unit"
    DESCRIPTION = (
        "Add `unit` column to macro_indicator with per-indicator canonical unit"
    )
    DEPENDS_ON = ["00_verify_state"]

    UNIT_COL = "unit"

    @property
    def partition_globs(self) -> list[str]:
        return ["daily/macro_indicator/date=*/data_*.parquet"]

    def detect(self, df: pd.DataFrame) -> list[str]:
        if self.UNIT_COL in df.columns and df[self.UNIT_COL].notna().any():
            return []
        return ["unit column missing or all null"]

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        indicator_cols = [
            c for c in df.columns if c not in ("date", "symbol", self.UNIT_COL)
        ]
        unit_data: dict[str, str] = {}

        for col in indicator_cols:
            vals = df[col].dropna()
            if len(vals) > 0:
                unit_data[col] = _infer_unit(col)

        if self.UNIT_COL not in df.columns:
            df[self.UNIT_COL] = ""
        for col, unit in unit_data.items():
            df.loc[df[col].notna(), self.UNIT_COL] = unit

        logger.debug("  assigned units for %d indicators", len(unit_data))
        return df
