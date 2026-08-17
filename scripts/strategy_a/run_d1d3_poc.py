#!/usr/bin/env python3
"""
Run D1/D3 Short-Horizon Alpha PoC using data_cache/market_data/.

Usage
-----
    uv run python scripts/strategy_a/run_d1d3_poc.py
    uv run python scripts/strategy_a/run_d1d3_poc.py --pools csi500,csi1000 --start 2024-01-01
    uv run python scripts/strategy_a/run_d1d3_poc.py --pools csi1000 --top-n 20 --cost 0.0010
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure we can import from strategy_a/
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

# Patch before importing the main module
import d1d3_short_horizon_poc
from lib.d1d3_data_adapter import patch_d1d3_module

patch_d1d3_module(d1d3_short_horizon_poc)

if __name__ == "__main__":
    cfg = d1d3_short_horizon_poc.parse_args()
    d1d3_short_horizon_poc.run(cfg)
