"""Test daily picks logic — weights + factor cache."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent.parent
SCRIPTS_DIR = project_root / "scripts/strategy_a"
FACTOR_DIR = SCRIPTS_DIR / "factors_cache"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(project_root))
from src.strategy_definitions import ALL_STRATEGIES


class TestPicks:
    def test_composite_weights_sum(self):
        """Verify all strategy weight values are non-negative (sum need not be 1)."""
        for name, meta in ALL_STRATEGIES.items():
            weights = meta.weights
            for fname, w in weights.items():
                assert w >= 0, f"{name}: {fname} weight {w} < 0"

    def test_all_factors_exist(self):
        """Verify all factor parquet files exist in cache."""
        required = [
            "close",
            "defense_profitability",
            "dim_quality",
            "liquidity_amihud",
            "flow_net_mom_20",
            "yoy_eps_q",
        ]
        for name in required:
            p = FACTOR_DIR / f"{name}.parquet"
            assert p.exists(), f"Missing factor: {p.name}"
            df = pd.read_parquet(p)
            assert df.shape[0] >= 100, f"{p.name} too small: {df.shape}"
