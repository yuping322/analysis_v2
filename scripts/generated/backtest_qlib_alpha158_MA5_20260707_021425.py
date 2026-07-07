#!/usr/bin/env python3
"""
Generated script: Backtest script

Template: backtest
Generated: 2026-07-07 02:14:25 UTC
"""

from __future__ import annotations


def main():
from analysis_v2.api import do

do("load_factors", dims=None, start="2026-01-01", end="2026-07-01")
do("load_market_data", start="2026-01-01", end="2026-07-01")
do("eval_ic", factors=["qlib_alpha158_MA5"], start="2026-01-01", end="2026-07-01")



if __name__ == "__main__":
    main()
