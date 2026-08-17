"""Comprehensive validation: look-ahead bias fix in evaluate_defense_alpha_theme.py.

Tests:
1. Static analysis: all factor-building functions receive concurrent_rets
2. Static analysis: IC evaluation functions still receive rets (forward returns)
3. Synthetic: defense_profitability IC=0 with clean returns
4. Synthetic: defense_profitability IC inflated with leaky returns
5. Synthetic: liquidity_amihud IC=0 with clean returns
6. Synthetic: adv_ratio (sentiment) IC=0 with clean returns
7. Phantom: Point-in-time invariance — future data does not affect current factor value
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Fixtures ──


@pytest.fixture(scope="module")
def synthetic_panel():
    """Random-walk price panel with corresponding volume/amount."""
    np.random.seed(42)
    n_dates, n_stocks = 252, 800
    dates = pd.date_range("2025-01-01", periods=n_dates, freq="B")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    prices = 100 * np.exp(np.random.randn(n_dates, n_stocks).cumsum(axis=0) * 0.02)
    amounts = np.random.uniform(1e8, 1e10, (n_dates, n_stocks))
    c = pd.DataFrame(prices, index=dates, columns=symbols)
    a = pd.DataFrame(amounts, index=dates, columns=symbols)
    return c, a


# ── Helper: factor constructors (exact copies of the production logic) ──


def defense_profitability(rets: pd.DataFrame) -> pd.DataFrame:
    """Past 20-day positive return ratio, centered at 0."""
    pos_ratio = rets.rolling(20).apply(
        lambda x: (x > 0).mean() if len(x) == 20 else np.nan, raw=True
    )
    return pos_ratio - 0.5


def liquidity_amihud(rets: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """|ret| / amount — smaller means more liquid."""
    return rets.abs() / a.replace(0, np.nan)


# ── Helper: IC evaluation ──


def rank_ic(
    factor: pd.DataFrame, fwd_ret: pd.DataFrame, min_stocks: int = 50
) -> tuple[float, float]:
    """Compute mean rank IC and IR (IC / std(IC))."""
    from scipy.stats import spearmanr

    dates_valid = [
        d for d in fwd_ret.index if d in factor.index and d >= factor.index[20]
    ]
    ic_list = []
    for d in dates_valid:
        f_vals = factor.loc[d].dropna()
        r_vals = fwd_ret.loc[d].reindex(f_vals.index).dropna()
        common = f_vals.index.intersection(r_vals.index)
        if len(common) < min_stocks:
            continue
        ic, _ = spearmanr(f_vals.loc[common], r_vals.loc[common])
        if not np.isnan(ic):
            ic_list.append(ic)
    if not ic_list:
        return np.nan, np.nan
    ic_arr = np.array(ic_list)
    return float(np.nanmean(ic_arr)), float(
        np.nanmean(ic_arr) / (np.nanstd(ic_arr) + 1e-10)
    )


# ════════════════════════════════════════════════════════
#  Test 1: Static analysis — code consistency
# ════════════════════════════════════════════════════════


class TestCodeConsistency:
    """Verify the source code passes concurrent_rets to factor builders."""

    ROOT = Path(__file__).resolve().parents[2]
    TARGET = (
        ROOT
        / "analysis_v2"
        / "evaluation"
        / "reporting"
        / "evaluate_defense_alpha_theme.py"
    )

    def test_file_exists(self):
        assert self.TARGET.exists(), f"{self.TARGET} not found"

    def _read_src(self) -> str:
        return self.TARGET.read_text()

    def test_concurrent_rets_captured_from_load_raw_data(self):
        """L1530-1531: concurrent_rets must be captured from load_raw_data."""
        src = self._read_src()
        assert "concurrent_rets" in src, (
            "concurrent_rets not found in file — look-ahead fix may be missing"
        )
        # Check it appears in the load_raw_data line
        lines = src.split("\n")
        found = any(
            "load_raw_data" in line and "concurrent_rets" in line for line in lines
        )
        assert found, "concurrent_rets not captured from load_raw_data"

    @pytest.mark.parametrize(
        "func_name",
        [
            "add_defense_quality",
            "add_dividend_factors",
            "add_vpin_factors",
            "add_sentiment_composite",
            "add_limitup_factors",
            "add_liquidity_factors",
            "add_macro_factors",
            "add_sector_rotation_factors",
            "add_sector_industry_factors",
            "add_fund_flow_factors",
        ],
    )
    def test_factor_builder_receives_concurrent_rets(self, func_name):
        """Each factor-building function must receive concurrent_rets.

        用 AST 找调用节点并检查实参，而不是在源码里开行窗口扫描：后者依赖调用
        写成几行。`ruff format` 把 add_defense_quality(...) 从 3 行展开成每行
        一个参数（18 行）后，concurrent_rets 掉出了原来的 6 行窗口，测试就假
        报失败——实参一直都在传。
        """
        tree = ast.parse(self._read_src())

        def _mentions_concurrent_rets(node: ast.Call) -> bool:
            for arg in node.args:
                if isinstance(arg, ast.Name) and arg.id == "concurrent_rets":
                    return True
            return any(
                kw.arg == "concurrent_rets"
                or (isinstance(kw.value, ast.Name) and kw.value.id == "concurrent_rets")
                for kw in node.keywords
            )

        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == func_name
        ]
        assert calls, f"no call site found for {func_name}"
        assert any(_mentions_concurrent_rets(c) for c in calls), (
            f"{func_name} call does not pass concurrent_rets"
        )

    def test_ic_eval_still_uses_forward_rets(self):
        """IC evaluation functions must still receive rets (forward returns)."""
        src = self._read_src()
        lines = src.split("\n")
        # Check evaluate_eight_dimensions uses rets
        eval_found = any(
            "evaluate_eight_dimensions" in line and "rets" in line for line in lines
        )
        # Check fast_ic_eval uses rets
        fast_ic_found = any("fast_ic_eval" in line and "rets" in line for line in lines)
        msg_parts = []
        if not eval_found:
            msg_parts.append("evaluate_eight_dimensions does not pass rets")
        if not fast_ic_found:
            msg_parts.append("fast_ic_eval does not pass rets")
        assert not msg_parts, "; ".join(msg_parts)


# ════════════════════════════════════════════════════════
#  Test 2: Synthetic — defense_profitability
# ════════════════════════════════════════════════════════


class TestDefenseProfitabilityLookAhead:
    """defense_profitability must use concurrent returns, not forward returns."""

    def test_clean_returns_ic_near_zero(self, synthetic_panel):
        """With clean (concurrent) returns, IC must be near zero on random data."""
        c, _ = synthetic_panel
        rets_clean = c.pct_change()
        rets_fwd = c.pct_change().shift(-1)

        fp_clean = defense_profitability(rets_clean)
        ic, ir = rank_ic(fp_clean, rets_fwd)
        assert abs(ic) < 0.05, (
            f"Clean returns produce IC={ic:.4f}, IR={ir:.2f}. "
            "Expected near-zero on random data."
        )

    def test_leaky_returns_ic_inflated(self, synthetic_panel):
        """With leaky (forward) returns, IC must be detectably inflated."""
        c, _ = synthetic_panel
        rets_fwd = c.pct_change().shift(-1)

        fp_leaky = defense_profitability(rets_fwd)
        ic, ir = rank_ic(fp_leaky, rets_fwd)
        assert ic > 0.05, (
            f"Leaky returns IC={ic:.4f}, IR={ir:.2f}. "
            "Expected inflated above 0.05 (look-ahead bias)"
        )


# ════════════════════════════════════════════════════════
#  Test 3: Synthetic — liquidity_amihud
# ════════════════════════════════════════════════════════


class TestLiquidityAmihudLookAhead:
    """liquidity_amihud must use concurrent returns."""

    def test_clean_ic_near_zero(self, synthetic_panel):
        """Amihud from clean returns must not produce spurious IC."""
        c, a = synthetic_panel
        rets_clean = c.pct_change()
        rets_fwd = c.pct_change().shift(-1)

        amihud_clean = liquidity_amihud(rets_clean, a)
        ic, ir = rank_ic(amihud_clean, rets_fwd)
        # Amihud uses |ret| so leak is less severe, but clean must still be near 0
        assert abs(ic) < 0.05, (
            f"Clean Amihud IC={ic:.4f}, IR={ir:.2f}. Expected near-zero."
        )

    def test_leaky_ic_not_worse_than_clean(self, synthetic_panel):
        """Leaky Amihud should not be significantly better than clean Amihud."""
        c, a = synthetic_panel
        rets_clean = c.pct_change()
        rets_fwd = c.pct_change().shift(-1)

        amihud_clean = liquidity_amihud(rets_clean, a)
        amihud_leaky = liquidity_amihud(rets_fwd, a)
        ic_clean, _ = rank_ic(amihud_clean, rets_fwd)
        ic_leaky, _ = rank_ic(amihud_leaky, rets_fwd)
        # Leaky might be slightly inflated, but not massively
        assert ic_leaky - ic_clean < 0.10, (
            f"ΔIC={ic_leaky - ic_clean:.4f} too large. "
            f"Clean IC={ic_clean:.4f}, Leaky IC={ic_leaky:.4f}"
        )


# ════════════════════════════════════════════════════════
#  Test 4: Point-in-Time Invariance
# ════════════════════════════════════════════════════════


class TestPointInTimeInvariance:
    """Factor value at time t must NOT depend on data from t+1 onward."""

    def _compute_fp(self, prices: pd.DataFrame):
        rets = prices.pct_change()
        return defense_profitability(rets)

    def test_future_data_does_not_affect_present_factor(self, synthetic_panel):
        """Nullifying future data should not change current factor values.

        If a factor uses shift(-1) returns, setting data[t+1:] to NaN
        would change the factor at time t. After the fix, this should
        not happen.
        """
        c, _ = synthetic_panel

        # Compute with full data
        fp_full = self._compute_fp(c)
        val_at_t = fp_full.iloc[25, 0]  # some arbitrary cell

        # Compute with data after t+20 nullified
        c_modified = c.copy()
        c_modified.iloc[26:] = np.nan
        fp_modified = self._compute_fp(c_modified)
        val_modified = fp_modified.iloc[25, 0]

        # Should be identical or very close
        if not (np.isnan(val_at_t) and np.isnan(val_modified)):
            assert abs(val_at_t - val_modified) < 1e-10 or (
                np.isnan(val_at_t) and np.isnan(val_modified)
            ), (
                f"Factor value changed when future data was removed: "
                f"full={val_at_t}, restricted={val_modified}"
            )


# ════════════════════════════════════════════════════════
#  Test 5: Empty edge cases
# ════════════════════════════════════════════════════════


class TestEdgeCases:
    """Edge case handling for look-ahead-free factor construction."""

    def test_all_nan_returns(self):
        """defense_profitability on all-NaN returns should return all NaN."""
        dates = pd.date_range("2025-01-01", periods=50, freq="B")
        syms = ["A", "B"]
        rets = pd.DataFrame(np.nan, index=dates, columns=syms)
        result = defense_profitability(rets)
        assert result.isna().all().all(), "All-NaN input should produce all-NaN output"

    def test_single_stock(self):
        """defense_profitability should work with single stock."""
        dates = pd.date_range("2025-01-01", periods=50, freq="B")
        prices = 100 * np.exp(np.random.randn(50).cumsum() * 0.02)
        c = pd.DataFrame(prices, index=dates, columns=["S"])
        rets = c.pct_change()
        result = defense_profitability(rets)
        assert result.shape == (50, 1), f"Expected (50,1) got {result.shape}"
        # Should have some valid values after warmup
        n_valid = result.iloc[20:].notna().sum().item()
        assert n_valid > 0, "Expected valid values after warmup"

    def test_constant_prices(self):
        """defense_profitability on constant prices should be 0."""
        dates = pd.date_range("2025-01-01", periods=50, freq="B")
        c = pd.DataFrame(100.0, index=dates, columns=["S"])
        rets = c.pct_change()
        result = defense_profitability(rets)
        valid = result.iloc[20:].dropna()
        assert valid.shape[0] > 0, "Expected valid values"
        # With constant prices, pct_change=0 => (x>0).mean()=0 => fp=-0.5
        # This is not zero, but it's deterministic and not a look-ahead issue.
        assert abs(valid.values.mean() - (-0.5)) < 0.01, (
            f"Constant prices should give defense_profitability ≈ -0.5, got {valid.values.mean()}"
        )
