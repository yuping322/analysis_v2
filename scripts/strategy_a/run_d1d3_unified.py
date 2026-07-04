#!/usr/bin/env python3
"""
Run D1/D3 Short-Horizon Alpha PoC — unified data source (StorageDataSource).

Uses analysis_v2's StorageDataSource (DuckDB-backed) for all data loading,
replacing the old monkey-patch adapter.  Produces output under
data_cache/temp/d1d3_poc/.

Usage
-----
    uv run python scripts/strategy_a/run_d1d3_unified.py
    uv run python scripts/strategy_a/run_d1d3_unified.py --pools csi500 --start 2024-01-01
    uv run python scripts/strategy_a/run_d1d3_unified.py --top-n 20 --cost 0.0010
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Ensure we can import from strategy_a/
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import d1d3_short_horizon_poc as poc
from lib.d1d3_data import D1D3DataSource


def main() -> None:
    # ── Initialise unified data source ───────────────────────────────────
    ds = D1D3DataSource()
    print("[d1d3_unified] Using StorageDataSource (DuckDB-backed)")
    print(f"[d1d3_unified] Data source type: {type(ds._ds).__name__}")

    # ── Override OUTPUT path ─────────────────────────────────────────────
    # Keep outputs in the same temp directory as before
    project_root = _SCRIPT_DIR.parent.parent  # analysis_v2/
    out_dir = project_root / "data_cache" / "temp" / "d1d3_poc"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Patch module-level names ─────────────────────────────────────────
    # We replace the data loading functions so poc.run() uses our unified
    # source.  This is still a form of monkey-patching, but the data module
    # itself is clean and reusable.
    poc.DATA = project_root / "data_cache" / "temp" / "d1d3_adapter"
    poc.DATA.mkdir(parents=True, exist_ok=True)
    poc.OUT = out_dir

    # Patch data loading functions with our unified methods
    poc.read_universe = ds.read_universe
    poc.load_stock_panel = ds.load_stock_panel
    poc.load_per_stock_dir = ds.load_per_stock_dir
    poc.load_industry = ds.load_industry
    poc.load_lhb = ds.load_lhb

    print(f"[d1d3_unified] OUT      -> {out_dir}")
    print(f"[d1d3_unified] Universe -> StorageDataSource.read_universe")
    print(f"[d1d3_unified] OHLCV    -> StorageDataSource (stock_daily, DuckDB)")
    print(f"[d1d3_unified] VWAP     -> amount/volume (computed)")
    print(f"[d1d3_unified] Moneyflow-> StorageDataSource (money_flow, DuckDB)")
    print(f"[d1d3_unified] LHB      -> StorageDataSource (dragon_tiger + circ_mv join)")
    print(f"[d1d3_unified] Industry -> StorageDataSource (meta/industry)")

    # ── Parse args & run ─────────────────────────────────────────────────
    cfg = poc.parse_args()
    poc.run(cfg)


if __name__ == "__main__":
    main()
