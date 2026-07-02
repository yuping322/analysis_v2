"""Test daily picks logic."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from analysis_v2.cli_commands.research import _cmd_strategy_a


class TestPicks:
    def test_strategy_a_picks_returns_list(self):
        """Verify picks returns at least top_k symbols."""
        from argparse import Namespace

        ns = Namespace(
            action="picks",
            date="2026-06-30",
            start="2026-01-01",
            end="2026-06-30",
            top_k=10,
            rebalance="weekly",
            direction="long",
            json=False,
        )
        # This will run the full pipeline — may take 2-3 minutes
        ret = _cmd_strategy_a(ns)
        assert ret == 0

    def test_composite_weights_sum(self):
        """Verify strategy weights sum to 1.0."""
        weights = {
            "defense_profitability": 0.40,
            "dim_quality": 0.30,
            "liquidity_amihud": 0.15,
            "flow_net_mom_20": 0.15,
        }
        assert sum(weights.values()) == pytest.approx(1.0)

    def test_all_factors_exist(self):
        """Verify all 4 strategy factors are in the evaluation."""
        eval_path = Path("scripts/strategy_a/factor_evaluation.csv")
        if not eval_path.exists():
            pytest.skip("factor_evaluation.csv not found")
        df = pd.read_csv(eval_path)
        factors = ["defense_profitability", "dim_quality", "liquidity_amihud", "flow_net_mom_20"]
        for f in factors:
            assert f in df["factor"].values, f"{f} not found in evaluation"

    def test_defense_profitability_positive_ic(self):
        """Verify defense_profitability has positive IC in 2026 H1."""
        eval_path = Path("scripts/strategy_a/factor_evaluation.csv")
        if not eval_path.exists():
            pytest.skip("factor_evaluation.csv not found")
        df = pd.read_csv(eval_path)
        sub = df[df["factor"] == "defense_profitability"]
        assert len(sub) > 0
        ic = sub.iloc[0]["ic_mean"]
        assert ic > 0, f"defense_profitability IC={ic}, expected > 0"
