#!/usr/bin/env python3
"""
RFScore7+PB10% Strategy - Monthly QVD Composite

Faithful adaptation of the proven joinquant RFScore7+PB10% strategy
for analysis_v2's consolidated factor data.

Design:
  1. Quality-Value-Defense multi-tier composite signal
  2. Market state gating: CSI300 breadth + MA20 trend
  3. Monthly rebalance on last signal day -> T+1 trade execution
  4. Equal-weight top-N with variable exposure by state
  5. EPS filter

Usage:
    uv run python3 scripts/rfscore7_pb10_strategy.py
    uv run python3 scripts/rfscore7_pb10_strategy.py --start 2024-07-01 --end 2026-06-30
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


FACTOR_DIR = Path("data_cache/factors/consolidated_v3")
STOCK_DIR = Path("data_cache/market_data/daily/stock_daily")
INDEX_DIR = Path("data_cache/market_data/daily/index_daily")
OUTPUT_BASE = Path("data_cache/temp/research")

CSI300_CODE = "000300.SH"

COMMISSION = 0.0003
STAMP_TAX = 0.001
SLIPPAGE = 0.001
BUY_COST = COMMISSION + SLIPPAGE
SELL_COST = COMMISSION + STAMP_TAX + SLIPPAGE

BREADTH_STOP = 0.15
BREADTH_REDUCE = 0.25

FACTOR_NAMES = [
    "F_SCORE",
    "val_pb_amt_corr",
    "defense_quality_raw",
    "defense_price_stability",
    "defense_profitability",
    "liquidity_amihud",
    "raw_financial_income_eps",
    "yoy_eps",
]


@dataclass
class Config:
    start: str = "2024-07-01"
    end: str = "2026-06-30"
    top_n: int = 20
    top_n_cautious: int = 10
    initial_capital: float = 1_000_000.0

    @property
    def start_dt(self) -> pd.Timestamp:
        return pd.Timestamp(self.start)

    @property
    def end_dt(self) -> pd.Timestamp:
        return pd.Timestamp(self.end)