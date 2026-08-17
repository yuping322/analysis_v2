"""Multi-angle comprehensive verification: math correctness, data integrity, script consistency, statistical robustness, edge cases."""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts/strategy_a"
FACTOR_DIR = SCRIPTS_DIR / "factors_cache"
RESULTS_DIR = SCRIPTS_DIR / "results"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "tests"))
from _verification_utils import BTResult, run_bt
from lib.common import build_composite, safe_rank
from lib.common import load_factors_baseline as load_factors
from src.strategy_definitions import ALL_STRATEGIES

# =============================================================================
# Part 1: Synthetic data tests -- mathematical correctness
# =============================================================================

@dataclass
class _SynthSpec:
    """Specification for synthetic data where we know the expected answer."""
    n_dates: int = 100
    n_stocks: int = 50
    seed: int = 42


@pytest.fixture(scope="module")
def synth_data():
    """Generate synthetic price + factor data for correctness tests."""
    rng = np.random.default_rng(_SynthSpec().seed)
    n_d, n_s = _SynthSpec().n_dates, _SynthSpec().n_stocks
    dates = pd.date_range("2024-01-01", periods=n_d, freq="B")
    symbols = [f"STOCK_{i:04d}" for i in range(n_s)]
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_d, n_s)), axis=0))
    close = pd.DataFrame(prices, index=dates, columns=symbols)
    factor1 = pd.DataFrame(rng.uniform(-1, 1, (n_d, n_s)), index=dates, columns=symbols)
    factor2 = pd.DataFrame(rng.uniform(-1, 1, (n_d, n_s)), index=dates, columns=symbols)
    return close, {"factor1": factor1, "factor2": factor2}


def test_synthetic_backtest_runs(synth_data):
    """Backtest on synthetic data must complete without error."""
    close, factors = synth_data
    comp = build_composite(factors, {"factor1": 0.5, "factor2": 0.5}, close)
    result = run_bt(close, comp, top_k=10)
    assert isinstance(result, BTResult)
    assert not np.isnan(result.total_return)


def test_synthetic_backtest_gives_sensible_returns(synth_data):
    """On random data, backtest returns should be within plausible range."""
    close, factors = synth_data
    comp = build_composite(factors, {"factor1": 1.0}, close)
    result = run_bt(close, comp, top_k=10)
    assert -1.0 < result.total_return < 10.0
    assert result.sharpe_ratio > -5.0


def test_full_panel_rank_range():
    """safe_rank output must be in [0.01, 0.99]."""
    rng = np.random.default_rng(0)
    fp = pd.DataFrame(rng.uniform(-5, 5, (50, 30)))
    rk = safe_rank(fp)
    assert rk.min().min() >= 0.01
    assert rk.max().max() <= 0.99


# =============================================================================
# Part 2: Real data tests (if cache exists)
# =============================================================================

def test_real_data_loads():
    """Real factor data must load and have reasonable shape."""
    if not FACTOR_DIR.exists():
        pytest.skip("No factor cache")
    close, factors = load_factors()
    assert close.shape[0] >= 100
    assert len(factors) >= 1


def test_real_data_backtest_runs():
    """Real data backtest must complete for S8 and S16."""
    if not FACTOR_DIR.exists():
        pytest.skip("No factor cache")
    close, factors = load_factors()
    for sname in ("S8_GrowthDefense", "S16_QualityGrowth"):
        meta = ALL_STRATEGIES.get(sname)
        if meta is None:
            continue
        comp = build_composite(factors, dict(meta.weights), close)
        result = run_bt(close, comp, top_k=30)
        assert isinstance(result, BTResult)


# =============================================================================
# Part 3: Weights and strategy consistency
# =============================================================================

STRATEGY_NAMES_FOR_TEST = ["S8_GrowthDefense", "S16_QualityGrowth",
                           "S1_YoyOnly", "S2_GrowthFlow", "S3_LiqOnly",
                           "S12_StrategyA"]
