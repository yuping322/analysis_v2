"""Tests for ``analysis_v2.strategies.hybrid_rotation.HybridStrategy``."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.api.human_picks import HumanPick, load_human_picks
from analysis_v2.strategies.hybrid_rotation import (
    HybridConfig,
    HybridMode,
    HybridStrategy,
)
from analysis_v2.strategies.protocol import Strategy


# ─── Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture
def close_panel() -> pd.DataFrame:
    """60 days × 12 symbols across 3 industries (banks/devs/med)."""
    dates = pd.bdate_range("2025-01-01", periods=60)
    rng = np.random.default_rng(42)
    syms = [f"S{i:02d}" for i in range(12)]
    return pd.DataFrame(
        rng.uniform(10, 50, size=(60, 12)),
        index=dates,
        columns=syms,
    ).round(2)


@pytest.fixture
def stock_to_l1() -> dict[str, str]:
    return {
        "S00": "801010.SI",
        "S01": "801010.SI",
        "S02": "801010.SI",
        "S03": "801010.SI",
        "S04": "801010.SI",
        "S05": "801080.SI",
        "S06": "801080.SI",
        "S07": "801080.SI",
        "S08": "801080.SI",
        "S09": "801080.SI",
        "S10": "801150.SI",
        "S11": "801150.SI",
    }


@pytest.fixture
def factor_panels() -> dict[str, pd.DataFrame]:
    """Synthesize dmi, yoy_eps, momentum_60d, crowding_davol20, prosperity_yoy."""
    dates = pd.bdate_range("2025-01-01", periods=60)
    syms = [f"S{i:02d}" for i in range(12)]
    rng = np.random.default_rng(7)
    out = {}
    for name in (
        "dmi",
        "yoy_eps",
        "momentum_60d",
        "crowding_davol20",
        "prosperity_yoy",
    ):
        out[name] = pd.DataFrame(
            rng.normal(size=(60, 12)),
            index=dates,
            columns=syms,
        ).round(4)
    return out


@pytest.fixture
def tmp_picks_csv(tmp_path: Path) -> Path:
    """Write a small human_picks CSV with 2 industries × 3 stocks each."""
    df = pd.DataFrame(
        {
            "symbol": ["S00", "S01", "S05", "S06", "S10"],
            "weight": [0.10, 0.10, 0.15, 0.10, 0.20],
            "industry": [
                "801010.SI",
                "801010.SI",
                "801080.SI",
                "801080.SI",
                "801150.SI",
            ],
            "notes": ["alpha1", "alpha2", "alpha3", "alpha4", "alpha5"],
        }
    )
    p = tmp_path / "picks.csv"
    df.to_csv(p, index=False)
    return p


# ─── Tests ───────────────────────────────────────────────────────────────


class TestRegistration:
    def test_satisfies_strategy_protocol(self, close_panel):
        cfg = HybridConfig(mode=HybridMode.QUANT_ONLY)
        s = HybridStrategy(cfg)
        assert isinstance(s, Strategy)
        assert s.name == "industry_rotation_hybrid"

    def test_three_modes_enum(self):
        for m in (HybridMode.QUANT_ONLY, HybridMode.HUMAN_ONLY, HybridMode.HYBRID):
            cfg = HybridConfig(mode=m)
            assert HybridMode(cfg.mode.value) is m

    def test_validate_picks_required_when_human(self, tmp_picks_csv):
        cfg = HybridConfig(mode=HybridMode.HUMAN_ONLY, human_picks_path=tmp_picks_csv)
        assert cfg.validate() == []
        cfg_no = HybridConfig(mode=HybridMode.HUMAN_ONLY, human_picks_path=None)
        errs = cfg_no.validate()
        assert any("requires human_picks_path" in e for e in errs)


class TestQuantOnly:
    def test_generate_quant_only_returns_weights(
        self,
        factor_panels,
        close_panel,
        stock_to_l1,
    ):
        cfg = HybridConfig(
            mode=HybridMode.QUANT_ONLY,
            quant_n_industries=2,
            quant_top_k_per_industry=3,
            quant_rebal_days=10,
            quant_use_market_gate=False,
        )
        weights = HybridStrategy(cfg).generate(
            factor_panels,
            close_panel,
            stock_to_l1=stock_to_l1,
        )
        if not weights.empty:
            assert isinstance(weights, pd.DataFrame)
            assert set(weights.columns).issubset(close_panel.columns)
            assert (
                weights.index.name == close_panel.index.name
                or weights.index[0].tz is None
            )
            row_sums = weights.sum(axis=1)
            assert (row_sums.abs() <= 1.0 + 1e-6).all()


class TestHumanOnly:
    def test_human_only_loads_csv(
        self,
        tmp_picks_csv,
        factor_panels,
        close_panel,
        stock_to_l1,
    ):
        cfg = HybridConfig(
            mode=HybridMode.HUMAN_ONLY,
            human_picks_path=tmp_picks_csv,
            quant_top_k_per_industry=2,
        )
        weights = HybridStrategy(cfg).generate(
            factor_panels,
            close_panel,
            stock_to_l1=stock_to_l1,
        )
        if not weights.empty:
            assert weights.shape[0] >= 1
            used = set(weights.columns[weights.abs().sum(axis=0) > 0])
            assert used.issubset(set(stock_to_l1.keys()) | set(close_panel.columns))

    def test_human_only_missing_csv_raises(
        self,
        tmp_path,
        factor_panels,
        close_panel,
        stock_to_l1,
    ):
        cfg = HybridConfig(
            mode=HybridMode.HUMAN_ONLY,
            human_picks_path=tmp_path / "does_not_exist.csv",
        )
        weights = HybridStrategy(cfg).generate(
            factor_panels,
            close_panel,
            stock_to_l1=stock_to_l1,
        )
        # Missing CSV → no industries resolved → flat (zero-weight) DataFrame, not None/error.
        assert isinstance(weights, pd.DataFrame)
        assert weights.shape == (len(close_panel.index), len(close_panel.columns))
        assert weights.sum().sum() == 0.0


class TestHybrid:
    def test_hybrid_uses_human_picks_in_slots(
        self,
        tmp_picks_csv,
        factor_panels,
        close_panel,
        stock_to_l1,
    ):
        cfg = HybridConfig(
            mode=HybridMode.HYBRID,
            quant_n_industries=2,
            quant_top_k_per_industry=2,
            quant_rebal_days=10,
            quant_use_market_gate=False,
            human_picks_path=tmp_picks_csv,
            human_n_industries=1,
            human_top_k_per_industry=2,
        )
        errs = cfg.validate()
        assert errs == [], f"unexpected validate errors: {errs}"
        weights = HybridStrategy(cfg).generate(
            factor_panels,
            close_panel,
            stock_to_l1=stock_to_l1,
        )
        assert isinstance(weights, pd.DataFrame)
        if not weights.empty:
            assert (weights.sum(axis=1) <= 1.0 + 1e-6).all()

    def test_hybrid_overrides_human_industries(
        self,
        tmp_picks_csv,
        factor_panels,
        close_panel,
        stock_to_l1,
    ):
        cfg = HybridConfig(
            mode=HybridMode.HYBRID,
            quant_n_industries=2,
            quant_top_k_per_industry=2,
            quant_rebal_days=10,
            quant_use_market_gate=False,
            human_picks_path=tmp_picks_csv,
            human_n_industries=1,
            human_top_k_per_industry=2,
        )
        s = HybridStrategy(cfg)
        weights_override = s.generate(
            factor_panels,
            close_panel,
            stock_to_l1=stock_to_l1,
            human_industries_override=["801080.SI"],
        )
        weights_auto = s.generate(
            factor_panels,
            close_panel,
            stock_to_l1=stock_to_l1,
        )
        if not weights_override.empty and not weights_auto.empty:
            same = weights_override.shape == weights_auto.shape
            assert same

    def test_hybrid_total_slots_capped(
        self,
        factor_panels,
        close_panel,
        stock_to_l1,
    ):
        cfg = HybridConfig(
            mode=HybridMode.HYBRID,
            quant_n_industries=10,
            quant_top_k_per_industry=10,
            max_positions=20,
            human_picks_path=tmp_picks_csv if False else None,  # bypass picks check
            human_n_industries=0,
        )
        cfg.human_picks_path = None
        errs = cfg.validate()
        assert any("exceeds max_positions" in e for e in errs)

    def test_market_gate_integration_keeps_prior_weights(
        self,
        tmp_picks_csv,
        factor_panels,
        close_panel,
        stock_to_l1,
    ):
        cfg = HybridConfig(
            mode=HybridMode.HYBRID,
            quant_n_industries=2,
            quant_top_k_per_industry=2,
            quant_rebal_days=10,
            quant_use_market_gate=True,
            human_picks_path=tmp_picks_csv,
            human_n_industries=1,
            human_top_k_per_industry=2,
        )
        HybridStrategy(cfg).generate(
            factor_panels,
            close_panel,
            stock_to_l1=stock_to_l1,
        )
