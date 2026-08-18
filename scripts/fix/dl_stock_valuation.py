#!/usr/bin/env python3
"""下载 stock_valuation 数据到 data_cache（适配 compute_derived_columns 后 schema）

用法:
    uv run python3 scripts/fix/dl_stock_valuation.py 2026-07-20 [2026-07-21 ...]
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE = PROJECT_ROOT / "data_cache"

# Expected schema after compute_derived_columns (14 cols)
EXPECTED_COLS = [
    "symbol",
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "pcf_ratio",
    "peg_ratio",
    "market_cap",
    "circulating_market_cap",
    "total_shares",
    "circulating_shares",
    "dv_ratio",
    "dv_ttm",
    "turnover_ratio",
    "_source",
]

# Tushare daily_basic -> expected schema
TUSHARE_MAP = {
    "ts_code": "symbol",
    "pe": "pe_ratio",
    "pb": "pb_ratio",
    "ps": "ps_ratio",
    "pcf": "pcf_ratio",
    "dv_ratio": "dv_ratio",
    "dv_ttm": "dv_ttm",
    "total_share": "total_shares",
    "free_share": "circulating_shares",
    "total_mv": "market_cap",
    "circ_mv": "circulating_market_cap",
}


def get_tushare():
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN", "")
    if not token:
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("ANALYSIS_TUSHARE_TOKEN="):
                    token = line.split("=", 1)[1].strip()
                    break
    if not token:
        msg = "TUSHARE_TOKEN not found"
        raise RuntimeError(msg)
    import tushare as ts

    ts.set_token(token)
    return ts.pro_api()


def download_date(pro, date_str: str) -> bool:
    dest_dir = (
        DATA_CACHE / "market_data" / "daily" / "stock_valuation" / f"date={date_str}"
    )
    dest_file = dest_dir / "data.parquet"

    # Check if already exists with correct schema
    if dest_file.exists():
        try:
            existing = pd.read_parquet(dest_file)
            if (
                len(existing.columns) == 14
                and existing.columns.tolist() == EXPECTED_COLS
            ):
                logger.info(
                    f"  {date_str}: already exists ({len(existing)} rows), skipping"
                )
                return True
        except Exception:
            pass

    # Remove directory if exists (incomplete/wrong schema)
    if dest_dir.exists():
        import shutil

        shutil.rmtree(dest_dir)

    logger.info(f"  {date_str}: downloading...")
    try:
        df = pro.daily_basic(trade_date=date_str.replace("-", ""))
    except Exception as e:
        logger.error(f"  {date_str}: error: {e}")
        return False

    if df is None or df.empty:
        logger.warning(f"  {date_str}: no data")
        return False

    logger.info(f"  {date_str}: {len(df)} rows from tushare")

    # Map columns
    avail = {k: v for k, v in TUSHARE_MAP.items() if k in df.columns}
    df = df.rename(columns=avail)

    # Build expected schema: keep what we have, fill NaN for missing
    result = pd.DataFrame()
    for col in EXPECTED_COLS:
        if col in df.columns:
            result[col] = df[col].values
        else:
            result[col] = None

    result["peg_ratio"] = None
    result["turnover_ratio"] = None
    if "turnover_rate" in df.columns:
        result["turnover_ratio"] = df["turnover_rate"].values
    result["_source"] = "tushare_direct"

    logger.info(
        f"  {date_str}: writing {len(result)} rows x {len(result.columns)} cols"
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    result.to_parquet(dest_dir / "data.parquet", index=False)
    logger.info(f"  {date_str}: OK")
    return True


def main():
    dates = sys.argv[1:] if len(sys.argv) > 1 else ["2026-07-20", "2026-07-21"]
    pro = get_tushare()
    for d in dates:
        download_date(pro, d)
    for d in dates:
        f = (
            DATA_CACHE
            / "market_data"
            / "daily"
            / "stock_valuation"
            / f"date={d}"
            / "data.parquet"
        )
        if f.exists():
            df = pd.read_parquet(f)
            logger.info(f"  Verify {d}: {len(df)} rows, {len(df.columns)} cols")


if __name__ == "__main__":
    main()
