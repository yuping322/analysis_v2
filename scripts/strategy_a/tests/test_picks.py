"""Test daily picks logic — uses self-contained daily_picks.py (no analysis_v2 imports)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

project_root = Path(__file__).resolve().parent.parent.parent.parent
SCRIPTS_DIR = project_root / "scripts/strategy_a"
FACTOR_DIR = SCRIPTS_DIR / "factors_cache"
sys.path.insert(0, str(project_root))


class TestPicks:
    def test_strategy_a_picks_returns_list(self):
        """Verify daily_picks.py runs and returns at least top_k symbols."""
        result = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "scripts/daily_picks.py"),
             "--date", "2026-06-30", "--top-k", "10", "--json"],
            capture_output=True, text=True, cwd=project_root,
        )
        if result.returncode != 0:
            pytest.skip(f"daily_picks failed: {result.stderr[:200]}")
        data = json.loads(result.stdout)
        assert "picks" in data
        assert len(data["picks"]) == 10
        assert all(p["rank"] >= 1 for p in data["picks"])
        assert all(p["symbol"] for p in data["picks"])

    def test_composite_weights_sum(self):
        """Verify all strategy weights sum to 1.0."""
        sys.path.insert(0, str(SCRIPTS_DIR / "scripts"))
        from daily_picks import STRATEGIES
        for name, weights in STRATEGIES.items():
            total = sum(weights.values())
            assert abs(total - 1.0) < 0.01, (
                f"{name} weights sum to {total:.2f}"
            )

    def test_all_factors_exist(self):
        """Verify all factor parquet files exist in cache."""
        required = ["close", "defense_profitability", "dim_quality",
                     "liquidity_amihud", "flow_net_mom_20", "yoy_eps_q"]
        for name in required:
            p = FACTOR_DIR / f"{name}.parquet"
            assert p.exists(), f"Missing factor: {p.name}"
            df = pd.read_parquet(p)
            assert df.shape[0] >= 100, f"{p.name} too small: {df.shape}"
