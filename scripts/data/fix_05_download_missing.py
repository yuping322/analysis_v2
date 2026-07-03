#!/usr/bin/env python3
"""
Fix #5: Download missing tables.

Missing tables identified:
  - balance_detailed, cashflow_detailed, income_detailed (detailed financials)
  - concept_member (concept membership)
  - convert_bond_hist (convertible bond history)
  - index_minute (index minute data)
  - macro_series (macro series)
  - news_sources (news sources)

Strategy: Use the CLI command if available, otherwise direct API.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

# Tables that can be downloaded via CLI command
CLI_TABLES = {
    "convert_bond_hist": ("daily", "get_convert_bond_hist"),
    "balance_detailed": ("quarterly", "get_financial"),
    "cashflow_detailed": ("quarterly", "get_financial"),
    "income_detailed": ("quarterly", "get_financial"),
}

# Tables that need special handling
MISSING_TABLES = [
    "balance_detailed",
    "cashflow_detailed",
    "income_detailed",
    "concept_member",
    "convert_bond_hist",
    "index_minute",
    "macro_series",
    "news_sources",
]


def try_cli_download():
    """Try using analysis-v2 CLI to download data."""
    try:
        result = subprocess.run(
            ["analysis-v2", "data", "sync", "daily", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def try_direct_api(table_name: str):
    """Try using the Python API directly to download table data."""
    script = f"""
import asyncio
import sys
sys.path.insert(0, ".")

from analysis_v2.data import DataSourceContext
from analysis_v2.core.schemas import TABLES

async def fetch():
    ds = DataSourceContext.get_data_source()
    if ds is None:
        print("ERROR: No data source initialized")
        return 1
    
    table = TABLES.get_or_none("{table_name}")
    if table is None:
        print(f"ERROR: Table {{table_name}} not in registry")
        return 1
    
    print(f"Fetching {{table_name}} via {{table.provider_method}}...")
    method = getattr(ds, table.provider_method, None)
    if method is None:
        print(f"ERROR: Method {{table.provider_method}} not found on data source")
        return 1
    
    # Try to fetch sample data
    try:
        from analysis_v2.core.symbols import _read_all_symbols_txt
        symbols = _read_all_symbols_txt()[:5]  # Test with 5 symbols
        for sym in symbols:
            df = method(sym)
            if df is not None and not df.empty:
                print(f"  {{sym}}: {{len(df)}} rows, cols={{list(df.columns)}}")
            else:
                print(f"  {{sym}}: no data")
    except Exception as e:
        print(f"  Error: {{e}}")
    
    return 0

sys.exit(asyncio.run(fetch()))
"""
    fpath = f"/tmp/_fetch_{table_name}.py"
    with open(fpath, "w") as f:
        f.write(script)
    try:
        result = subprocess.run(
            ["uv", "run", "python", fpath],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0:
            print(f"  {table_name}: {result.stdout.strip()}")
        else:
            print(f"  {table_name}: ERROR - {result.stderr[:200]}")
            return False
    except Exception as e:
        print(f"  {table_name}: Exception - {e}")
        return False
    finally:
        if os.path.exists(fpath):
            os.remove(fpath)
    return True


def main():
    print("=== Fix #5: Download missing tables ===\n")
    
    has_cli = try_cli_download()
    print(f"CLI available: {has_cli}")
    
    for tname in MISSING_TABLES:
        print(f"\n[{tname}]")
        print(f"  Attempting {'CLI' if has_cli else 'direct API'} download...")
        if has_cli:
            # Try through CLI data sync
            result = subprocess.run(
                ["analysis-v2", "data", "sync", "daily"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode == 0:
                print(f"  OK: {result.stdout[:200]}")
            else:
                print(f"  CLI failed, trying direct API...")
                try_direct_api(tname)
        else:
            try_direct_api(tname)
    
    print("\nDone. Check data_cache/market_data/ for results.")


if __name__ == "__main__":
    main()
