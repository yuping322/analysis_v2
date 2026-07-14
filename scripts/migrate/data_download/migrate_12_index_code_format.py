#!/usr/bin/env python3
"""Migration 12: Normalize index_code format to XXxxxx.SH/.SZ.

FINDING (2026-07-07 scan):
  Some index tables may have bare codes (e.g. "000001") or
  lowercase suffixes ("000001.sh") instead of canonical "000001.SH".

Tables: index_daily, index_valuation, index_daily_basic,
        index_components, index_weight, index_spot

Fix: ensure format is `XXXXXX.SH` or `XXXXXX.SZ`.
Detection: no rows with uppercase .SH/.SZ suffix in index_code column.
"""

from __future__ import annotations

import logging
import re

import pandas as pd

from migrate_base import BaseMigration

logger = logging.getLogger("migrate.12")

INDEX_GLOBS = [
    "daily/index_daily/date=*/data_*.parquet",
    "daily/index_valuation/date=*/data_*.parquet",
    "daily/index_daily_basic/date=*/data_*.parquet",
    "daily/index_components/*/data_*.parquet",
    "daily/index_weight/*/data_*.parquet",
    "daily/index_spot/date=*/data_*.parquet",
]

# Matches bare 6-digit codes or codes with lowercase suffix
BARE_CODE = re.compile(r"^\d{6}$")
LOWERCASE_SUFFIX = re.compile(r"^\d{6}\.[a-z]+$")


def _normalize_index_code(code: str) -> str:
    code = code.strip().upper()
    if re.match(r"^\d{6}$", code):
        # SH vs SZ inference: SSE indices start with 000/001/880/950, SZSE with 399/980
        if code.startswith(("000", "001", "880", "950")):
            return f"{code}.SH"
        elif code.startswith(("399", "980")):
            return f"{code}.SZ"
        else:
            return f"{code}.SH"
    if re.match(r"^\d{6}\.SH$|^\d{6}\.SZ$", code):
        return code
    # lowercase or wrong suffix → strip and re-append
    base = code.split(".")[0]
    if base.startswith(("000", "001", "880", "950")):
        return f"{base}.SH"
    elif base.startswith(("399", "980")):
        return f"{base}.SZ"
    return f"{base}.SH"


class IndexCodeFormat(BaseMigration):
    MIGRATION_ID = "12_index_code_format"
    DESCRIPTION = "Normalize index_code to XXXXXX.SH/.SZ format"
    DEPENDS_ON = ["00_verify_state"]

    @property
    def partition_globs(self) -> list[str]:
        return INDEX_GLOBS

    def detect(self, df: pd.DataFrame) -> list[str]:
        for col in ("index_code", "ts_code", "symbol"):
            if col not in df.columns:
                continue
            raw = df[col].astype(str).dropna()
            if len(raw) == 0:
                continue
            bare = raw.str.match(r"^\d{6}$")
            lower = raw.str.match(r"^\d{6}\.[a-z]+$")
            if bare.any() or lower.any():
                count = bare.sum() + lower.sum()
                return [f"{col}: {count} non-canonical codes"]
        return []

    def migrate_partition(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in ("index_code", "ts_code", "symbol"):
            if col not in df.columns:
                continue
            mask = df[col].astype(str).str.match(r"^\d{6}(\.|$)")
            mask_lower = df[col].astype(str).str.match(r"^\d{6}\.[a-z]+$")
            mask_bare = df[col].astype(str).str.match(r"^\d{6}$")
            if mask.any():
                df[col] = df[col].astype(str).apply(_normalize_index_code)
                fixed = mask.sum()
                logger.debug("  normalized %d index codes in column %s", fixed, col)
        return df
