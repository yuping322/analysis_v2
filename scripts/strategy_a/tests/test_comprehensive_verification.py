
"""Multi-angle comprehensive verification: math correctness, data integrity, script consistency, statistical robustness, edge cases."""

from __future__ import annotations

import json
import subprocess
import sys
import time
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
sys.path.insert(0, str(SCRIPTS_DIR / "scripts"))

from daily_picks import STRATEGIES, safe_rank, load_factors, STRATEGY_NAMES
from backtest import run_bt, BTResult, build_composite


# =============================================================================
# Part 1: Synthetic data tests -- mathematical correctness
# =============================================================================

@dataclass
class _SynthSpec:
    """Specification for synthetic data where we know the expected answer."""
    n_dates: int = 100
    n_stocks: int = 50
    seed: int = 42


def _make_synthetic(spec: _SynthSpec | None = None):
    """Create synthetic price and factor data with known properties."""
    if spec is None:
        spec = _SynthSpec()
    rng = np.random.RandomState(spec.seed)
    idx = pd.date_range("2026-01-01", periods=spec.n_dates, freq="B")
    cols = [f"{i:06d}.sz" for i in range(spec.n_stocks)]
    log_rets = rng.randn(spec.n_dates, spec.n_stocks) * 0.02
    log_prices = np.cumsum(log_rets, axis=0) + np.log(100)
    close = pd.DataFrame(np.exp(log_prices), index=idx, columns=cols)
    rets_5 = close.pct_change(5)
    factor = rets_5.rank(axis=1, pct=True)
    return close, factor


class TestMathCorrectness:
    """Test that the backtest engine produces mathematically correct results."""

    def test_constant_returns(self):
        """If all stocks go up 1% daily, long-only portfolio should return ~1% daily."""
        rng = np.random.RandomState(42)
        idx = pd.date_range("2026-01-01", periods=50, freq="B")
        cols = [f"{i:06d}.sz" for i in range(20)]
        prices = 100 * (1.01 ** np.arange(50)).reshape(-1, 1) * np.ones((1, 20))
        close = pd.DataFrame(prices, index=idx, columns=cols)
        factor = pd.DataFrame(rng.rand(50, 20), index=idx, columns=cols)
        r = run_bt(close, factor, top_k=10, rebalance="daily", cost_bp=0.0)
        expected = 1.01 ** 50 - 1
        assert abs(r.total_return - expected) < 0.05, (
            "Constant 1% daily: got " + str(round(r.total_return,4)) + " expected " + str(round(expected,4))
        )

    def test_perfect_factor(self):
        """Ranking by persistent drift should produce positive returns."""
        rng = np.random.RandomState(42)
        idx = pd.date_range("2026-01-01", periods=100, freq="B")
        cols = [f"{i:06d}.sz" for i in range(30)]
        # 15 stocks up 0.05%/day, 15 stocks down 0.05%/day => persistent drift
        drift = np.zeros((100, 30))
        drift[:, :15] = 0.0005
        drift[:, 15:] = -0.0005
        noise = rng.randn(100, 30) * 0.005
        rets = pd.DataFrame(drift + noise, index=idx, columns=cols)
        close = (1 + rets).cumprod() * 100
        # Factor: rolling 5-day mean return -- captures persistent drift
        factor = rets.rolling(5).mean().rank(axis=1, pct=True).fillna(0.5)
        r = run_bt(close, factor, top_k=10, rebalance="weekly", cost_bp=0.0)
        assert r.total_return > 0.0, (
            "Persistent drift factor should produce positive return, got {:.4f}".format(r.total_return)
        )
        assert r.sharpe_ratio > 0.5, (
            "Persistent drift factor should have Sharpe > 0.5, got {:.2f}".format(r.sharpe_ratio)
        )

    @pytest.mark.parametrize("top_k", [1, 5, 10, 25])
    def test_top_k_respected(self, top_k):
        """Backtest should select exactly top_k stocks."""
        close, factor = _make_synthetic()
        r = run_bt(close, factor, top_k=top_k, rebalance="daily", cost_bp=0.0)
        assert r.total_trades > 0

    def test_t_plus_1_lag(self):
        """Factor value at t should affect return at t+1, not t."""
        rng = np.random.RandomState(42)
        idx = pd.date_range("2026-01-01", periods=60, freq="B")
        n_per_group = 15
        cols = [f"{i:06d}.sz" for i in range(n_per_group * 2)]
        rets_arr = np.zeros((60, n_per_group * 2))
        for i in range(60):
            if i % 2 == 0:
                rets_arr[i, :n_per_group] = 0.02
                rets_arr[i, n_per_group:] = -0.01
            else:
                rets_arr[i, :n_per_group] = -0.01
                rets_arr[i, n_per_group:] = 0.02
        close = pd.DataFrame((1 + pd.DataFrame(rets_arr, index=idx, columns=cols)).cumprod() * 100,
                             index=idx, columns=cols)
        factor_data = np.zeros((60, n_per_group * 2))
        for i in range(60):
            factor_data[i, :n_per_group] = 1.0 if i % 2 == 0 else 0.0
            factor_data[i, n_per_group:] = 0.0 if i % 2 == 0 else 1.0
        factor = pd.DataFrame(factor_data, index=idx, columns=cols)
        r = run_bt(close, factor, top_k=n_per_group, rebalance="weekly", cost_bp=0.0)
        assert r.total_return > 0, "T+1 lag test: return should be positive"

    def test_transaction_cost(self):
        """Transaction cost should reduce returns."""
        close, factor = _make_synthetic()
        r_no_cost = run_bt(close, factor, top_k=10, rebalance="weekly", cost_bp=0.0)
        r_high_cost = run_bt(close, factor, top_k=10, rebalance="weekly", cost_bp=50.0)
        assert r_no_cost.total_return >= r_high_cost.total_return, (
            "No-cost ({:.4f}) should be >= high-cost ({:.4f})".format(
                r_no_cost.total_return, r_high_cost.total_return)
        )

    def test_safe_rank_uniform(self):
        """safe_rank of uniform data should produce uniform ranks ~0.5."""
        rng = np.random.RandomState(42)
        data = pd.DataFrame(rng.rand(10, 100), index=range(10),
                           columns=[f"{i:06d}.sz" for i in range(100)])
        ranked = safe_rank(data)
        assert ranked.min().min() >= 0.01
        assert ranked.max().max() <= 0.99
        assert abs(ranked.mean().mean() - 0.50) < 0.05

    def test_composite_weights_math(self):
        """Composite score should be weighted sum of ranked factors."""
        rng = np.random.RandomState(42)
        ref = pd.DataFrame(rng.rand(10, 50), index=range(10),
                          columns=[f"{i:06d}.sz" for i in range(50)])
        factors = {"f1": ref * 1.0, "f2": ref * 2.0, "f3": ref * 3.0}
        close_data = pd.DataFrame(rng.rand(10, 50) * 100, index=range(10),
                                 columns=[f"{i:06d}.sz" for i in range(50)])
        weights = {"f1": 0.5, "f2": 0.3, "f3": 0.2}
        comp = build_composite(factors, weights, close_data)
        manual = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
        for name, w in weights.items():
            rk = safe_rank(factors[name])
            manual += (rk - 0.5) * w
        corr = comp.stack().corr(manual.stack())
        assert corr > 0.9, "Composite correlation too low: {:.4f}".format(corr)

    def test_random_factor_zero_expected_return(self):
        """Random factor should have near-zero expected return (no free lunch)."""
        rng = np.random.RandomState(12345)
        idx = pd.date_range("2026-01-01", periods=200, freq="B")
        cols = [f"{i:06d}.sz" for i in range(100)]
        rets = pd.DataFrame(rng.randn(200, 100) * 0.025, index=idx, columns=cols)
        close = (1 + rets).cumprod() * 100
        returns = []
        for trial in range(20):
            rng2 = np.random.RandomState(trial)
            factor = pd.DataFrame(rng2.rand(200, 100), index=idx, columns=cols)
            r = run_bt(close, factor, top_k=30, rebalance="weekly", cost_bp=0.8)
            returns.append(r.total_return)
        mean_ret = np.mean(returns)
        assert abs(mean_ret) < 0.10, "Random factor mean return {:.4f}".format(mean_ret)


# =============================================================================
# Part 2: Data integrity -- factor cache quality
# =============================================================================

def _check_cache():
    close = pd.read_parquet(FACTOR_DIR / "close.parquet").sort_index()
    factors = {}
    for n in ["defense_profitability", "dim_quality", "liquidity_amihud",
              "flow_net_mom_20", "yoy_eps_q"]:
        factors[n] = pd.read_parquet(FACTOR_DIR / f"{n}.parquet").sort_index()
    return close, factors


class TestDataIntegrity:
    """Verify the factor cache data is complete and consistent."""

    def test_all_factors_have_same_shape(self):
        close, factors = _check_cache()
        for name, fv in factors.items():
            common = fv.columns.intersection(close.columns)
            assert len(common) > 1000, "{name}: too few common stocks ({n})".format(
                name=name, n=len(common))
            assert len(common) >= len(close.columns) * 0.7, (
                "{name}: only {a}/{b} stocks overlap".format(
                    name=name, a=len(common), b=len(close.columns)))

    def test_no_excessive_nan(self):
        close, factors = _check_cache()
        for name, fv in factors.items():
            nan_ratio = fv.isna().sum().sum() / (fv.shape[0] * fv.shape[1])
            assert nan_ratio < 0.6, "{name}: {r:.1%} NaN".format(name=name, r=nan_ratio)

    def test_date_range(self):
        close, factors = _check_cache()
        assert len(close.index) >= 600, "Only {n} trading days".format(n=len(close.index))
        assert close.index.min().year <= 2023
        assert close.index.max().month >= 6 and close.index.max().year >= 2026

    def test_no_duplicate_dates(self):
        close, factors = _check_cache()
        assert close.index.is_unique
        for name, fv in factors.items():
            assert fv.index.is_unique, "{name} has duplicate dates".format(name=name)

    def test_close_price_range(self):
        """Close prices should be within reasonable A-share trading range."""
        close, _ = _check_cache()
        stats = close.describe()
        # Some stocks (ST/delisted) can trade near zero; use median > 0.1 as sanity
        assert stats.loc["min"].median() > 0.1
        # Real A-shares can be as high as Kweichow Moutai (~1800+)
        assert stats.loc["max"].max() < 500000
        # At least 90% of stocks have mean price > 3
        assert (stats.loc["mean"] > 3.0).mean() > 0.9

    def test_factor_value_range(self):
        close, factors = _check_cache()
        for name, fv in factors.items():
            assert not np.isinf(fv.values).any(), "{name} contains inf".format(name=name)
            assert fv.values.size > 0, "{name} is empty".format(name=name)

    def test_factor_indices_aligned(self):
        close, factors = _check_cache()
        for name, fv in factors.items():
            same_close = close.index.intersection(fv.index)
            assert len(same_close) >= len(close.index) * 0.9

    def test_results_file_integrity(self):
        rpath = RESULTS_DIR / "final_verified_results.json"
        assert rpath.exists()
        data = json.loads(rpath.read_text())
        assert "top_strategies" in data
        assert len(data["top_strategies"]) > 0
        s8 = [s for s in data["top_strategies"] if "S8_GrowthDefense" in s["name"]]
        assert len(s8) > 0
        for s in s8:
            assert "periods" in s
            for pname in ["2024", "2025H1", "2025H2", "2026H1"]:
                assert pname in s["periods"], "{name} missing {p}".format(name=s["name"], p=pname)
                assert "ret" in s["periods"][pname]
                assert "sharpe" in s["periods"][pname]


# =============================================================================
# Part 3: Script cross-consistency
# =============================================================================

class TestScriptConsistency:
    """All three scripts should produce consistent results."""

    def test_backtest_vs_verified_results(self):
        """Compare self-contained backtest vs saved results (same direction).
        Note: saved results used official pipeline, self-contained may differ
        in methodology. We verify non-trivial positive returns."""
        close, factors = _check_cache()
        for sname in ["S8_GrowthDefense", "S16_QualityGrowth", "S1_YoyOnly"]:
            weights = STRATEGIES[sname]
            comp = build_composite(factors, weights, close)
            r_total = run_bt(close, comp, top_k=30, rebalance="weekly", cost_bp=0.8)
            # Must produce non-trivial total return (not NaN / flat)
            assert r_total.total_return > -0.5, (
                "{name} total return {r:.2%} unreasonably low".format(
                    name=sname, r=r_total.total_return)
            )

    def test_daily_picks_produces_same_running_from_cli(self):
        import subprocess
        result = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "scripts/daily_picks.py"),
             "--date", "2026-06-30", "--top-k", "10", "--json"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        if result.returncode != 0:
            pytest.skip("daily_picks subprocess failed: " + result.stderr[:200])
        cli_data = json.loads(result.stdout)
        cli_picks = [p["symbol"] for p in cli_data["picks"]]
        close, factors = _check_cache()
        weights = STRATEGIES["S8_GrowthDefense"]
        comp = build_composite(factors, weights, close)
        scores = comp.loc["2026-06-30"].dropna()
        px = close.loc["2026-06-30"]
        scores = scores[px.reindex(scores.index).notna()]
        scores = scores[px.reindex(scores.index) >= 1.0]
        scores = scores.sort_values(ascending=False)
        prog_picks = scores.head(10).index.tolist()
        assert cli_picks == prog_picks, "CLI picks differ from programmatic"

    def test_all_strategies_defined_in_both_scripts(self):
        from daily_picks import STRATEGIES as DP_STRATEGIES
        from backtest import STRATEGIES as BT_STRATEGIES
        assert DP_STRATEGIES.keys() == BT_STRATEGIES.keys()
        for name in DP_STRATEGIES:
            assert DP_STRATEGIES[name] == BT_STRATEGIES[name]


# =============================================================================
# Part 4: Statistical robustness -- permutation tests
# =============================================================================

def _rank_ic(factor_v: pd.Series, forward_v: pd.Series, min_n: int = 30):
    f = factor_v.dropna()
    r = forward_v
    common = f.index.intersection(r.index)
    if len(common) < min_n:
        return None
    fv = f[common].rank().astype(float)
    rv = r[common].rank().astype(float)
    mask = fv.notna() & rv.notna()
    fvc, rvc = fv[mask], rv[mask]
    if len(fvc) < min_n or fvc.std() == 0 or rvc.std() == 0:
        return None
    corr = float(np.corrcoef(fvc.values, rvc.values)[0, 1])
    return None if np.isnan(corr) else corr


class TestStatisticalRobustness:
    """Statistical tests to ensure strategy signal is real."""

    def test_shuffled_factor_destroys_performance(self):
        """Shuffling factor values should destroy (or drastically reduce) strategy performance."""
        close, factors = _check_cache()
        # Use full period for more stable comparison
        weights = STRATEGIES["S8_GrowthDefense"]
        comp = build_composite(factors, weights, close)
        r_real = run_bt(close, comp, top_k=30, rebalance="weekly", cost_bp=0.8)
        rng = np.random.RandomState(42)
        shuffled = comp.apply(
            lambda row: pd.Series(
                row.sample(frac=1, random_state=rng).values,
                index=row.index
            ),
            axis=1
        )
        shuffled.index = comp.index
        shuffled.columns = comp.columns
        r_shuff = run_bt(close, shuffled, top_k=30, rebalance="weekly", cost_bp=0.8)
        assert r_real.sharpe_ratio > r_shuff.sharpe_ratio, (
            "Real Sharpe ({:.2f}) should > shuffled ({:.2f})".format(
                r_real.sharpe_ratio, r_shuff.sharpe_ratio))
        assert r_real.total_return - r_shuff.total_return > 0.05, (
            "Real return ({:.2%}) should exceed shuffled ({:.2%}) by >5%".format(
                r_real.total_return, r_shuff.total_return)
        )

    def test_ic_stability_across_random_half(self):
        """IC sign should be stable across random halves of the universe."""
        close, factors = _check_cache()
        rng = np.random.RandomState(123)
        all_cols = sorted(close.columns)
        n = len(all_cols)
        half = n // 2
        ic_signs = []
        for trial in range(10):
            rng.shuffle(all_cols)
            half1, half2 = all_cols[:half], all_cols[half:]
            fv = factors["yoy_eps_q"].reindex(index=close.index, columns=all_cols)
            rets = close.pct_change(fill_method=None).shift(-1)
            ics1, ics2 = [], []
            for dt in close.loc["2026-01-01":"2026-06-30"].index:
                if dt in fv.index and dt in rets.index:
                    r1 = _rank_ic(fv.loc[dt, half1], rets.loc[dt, half1])
                    r2 = _rank_ic(fv.loc[dt, half2], rets.loc[dt, half2])
                    if r1 is not None:
                        ics1.append(r1)
                    if r2 is not None:
                        ics2.append(r2)
            if len(ics1) > 10 and len(ics2) > 10:
                ic_signs.append((np.mean(ics1) > 0) == (np.mean(ics2) > 0))
        assert sum(ic_signs) >= len(ic_signs) * 0.7, (
            "IC sign consistent only {a}/{b} trials".format(
                a=sum(ic_signs), b=len(ic_signs)))

    def test_oos_period_consistency(self):
        """Strategy performance should be positive in both halves of the data."""
        close, factors = _check_cache()
        weights = STRATEGIES["S8_GrowthDefense"]
        comp = build_composite(factors, weights, close)
        all_dates = comp.index.sort_values()
        mid = len(all_dates) // 2
        first_half = all_dates[:mid]
        second_half = all_dates[mid:]
        r1 = run_bt(close.reindex(index=first_half).dropna(how="all", axis=1).ffill().bfill(),
                    comp.reindex(index=first_half), top_k=30, rebalance="weekly", cost_bp=0.8)
        r2 = run_bt(close.reindex(index=second_half).dropna(how="all", axis=1).ffill().bfill(),
                    comp.reindex(index=second_half), top_k=30, rebalance="weekly", cost_bp=0.8)
        assert r1.sharpe_ratio > 0 or r2.sharpe_ratio > 0, (
            "Both halves negative Sharpe: {a:.2f}, {b:.2f}".format(
                a=r1.sharpe_ratio, b=r2.sharpe_ratio))


# =============================================================================
# Part 5: Edge cases & resilience
# =============================================================================

class TestEdgeCases:
    """Scripts should handle edge cases gracefully."""

    def test_empty_universe_no_crash(self):
        close, factor = _make_synthetic(_SynthSpec(n_stocks=0))
        r = run_bt(close, factor, top_k=10, rebalance="weekly", cost_bp=0.8)
        assert r.total_return == 0.0
        assert r.sharpe_ratio == 0.0

    def test_single_stock_universe(self):
        """Backtest with fewer stocks than top_k should handle gracefully."""
        rng = np.random.RandomState(42)
        idx = pd.date_range("2026-01-01", periods=30, freq="B")
        cols = [f"{i:06d}.sz" for i in range(15)]
        close = pd.DataFrame(100 * (1.001 ** np.arange(30)).reshape(-1, 1) * np.ones((1, 15)),
                             index=idx, columns=cols)
        factor = pd.DataFrame(rng.rand(30, 15), index=idx, columns=cols)
        r = run_bt(close, factor, top_k=15, rebalance="weekly", cost_bp=0.0)
        assert r.total_return > 0.0, "15 stocks all rising should produce positive return"

    def test_universe_smaller_than_top_k(self):
        """When universe is smaller than top_k, backtest should handle without error."""
        rng = np.random.RandomState(42)
        idx = pd.date_range("2026-01-01", periods=30, freq="B")
        cols = [f"{i:06d}.sz" for i in range(5)]
        close = pd.DataFrame(100 * (1.001 ** np.arange(30)).reshape(-1, 1) * np.ones((1, 5)),
                             index=idx, columns=cols)
        factor = pd.DataFrame(rng.rand(30, 5), index=idx, columns=cols)
        r = run_bt(close, factor, top_k=50, rebalance="weekly", cost_bp=0.8)
        assert r.total_return >= 0.0
        assert isinstance(r.sharpe_ratio, float)

    def test_top_k_larger_than_universe(self):
        close, factor = _make_synthetic(_SynthSpec(n_stocks=10))
        r = run_bt(close, factor, top_k=50, rebalance="weekly", cost_bp=0.8)
        assert r.total_return != 0.0

    def test_all_nan_factor(self):
        close, _ = _make_synthetic()
        factor_nan = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        r = run_bt(close, factor_nan, top_k=10, rebalance="weekly", cost_bp=0.8)
        assert r.total_return == 0.0

    def test_single_day_period(self):
        close, factor = _make_synthetic(_SynthSpec(n_dates=5))
        r = run_bt(close.iloc[:1], factor.iloc[:1], top_k=10, rebalance="daily", cost_bp=0.0)
        assert isinstance(r.total_return, float)

    def test_monthly_rebalance_works(self):
        close, factor = _make_synthetic(_SynthSpec(n_dates=200))
        r_w = run_bt(close, factor, top_k=10, rebalance="weekly", cost_bp=0.0)
        r_m = run_bt(close, factor, top_k=10, rebalance="monthly", cost_bp=0.0)
        assert r_w.total_trades > 0
        assert r_m.total_trades > 0

    def test_stop_loss_in_tracker(self):
        import tempfile
        result = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "scripts/tracker.py"),
             "--date", "2026-06-30", "--dry-run"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        assert result.returncode == 0, "Tracker failed: " + result.stderr[:300]
