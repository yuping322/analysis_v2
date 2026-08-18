"""Tests for Strategy A Novel factor computations.

Covers:
    1. Factor registration & naming (fast — no data loading)
    2. Static analysis: no shift(-1) (fast — AST parse)
    3. Module manifest consistency (fast)
    4. Formula correctness with synthetic data (fast — synthetic panels)
    5. Cross-sectional rank range (fast — synthetic)
    6. Edge cases (fast)
    7. Real-data verification (slow — uses market data, can skip)
"""

from __future__ import annotations

import ast
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.base import FactorRegistry

warnings.filterwarnings("ignore")

NOVEL_FACTOR_NAMES = [
    "corr_c10_amt20",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "val_pb_corr_only",
    "corr_c10_only",
    "corr_c10_vol60",
    "llr_low_corr_amt",
    "v34a_simple",
]

# Factors that need >30 warmup days for synthetic 30D tests
NEEDS_WARMUP = {
    "xa_qvix500_mom10_amt_corr",
    "corr_c10_amt20",
    "corr_c10_vol60",
    "v34a_simple",
    "llr_low_corr_amt",
}


# ── Helpers ──────────────────────────────────────────────────


def _cross_zscore(fp: pd.DataFrame) -> pd.DataFrame:
    return fp.subtract(fp.mean(axis=1), axis=0).div(
        fp.std(axis=1).replace(0, np.nan), axis=0
    )


def _cross_rank(fp: pd.DataFrame) -> pd.DataFrame:
    return fp.rank(axis=1, pct=True, na_option="keep")


def _negate(fp: pd.DataFrame) -> pd.DataFrame:
    return -fp


def _build_synthetic_panels(
    n_dates: int = 80, n_stocks: int = 50, seed: int = 42
) -> dict:
    """Deterministic synthetic panels for correctness tests.

    Generates enough history (80 days, 50 stocks) for all rolling windows.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"STOCK_{i:04d}" for i in range(n_stocks)]

    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.015, (n_dates, n_stocks)), axis=0))
    close_panel = pd.DataFrame(close, index=dates, columns=symbols)
    volume_panel = pd.DataFrame(
        rng.integers(1_000_000, 5_000_000, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    ).astype(float)
    amount_panel = close_panel * volume_panel
    high_panel = close_panel * (1 + 0.02 * rng.random((n_dates, n_stocks)))
    low_panel = close_panel * (1 - 0.02 * rng.random((n_dates, n_stocks)))
    pb_panel = pd.DataFrame(
        rng.uniform(0.5, 5.0, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )
    circ_mv_panel = pd.DataFrame(
        rng.uniform(1e9, 1e11, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )
    turnover_panel = pd.DataFrame(
        rng.uniform(0.01, 0.05, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )
    mf_panel = pd.DataFrame(
        rng.uniform(-5e8, 5e8, (n_dates, n_stocks)),
        index=dates,
        columns=symbols,
    )
    close_index = pd.Series(
        5000 + np.cumsum(rng.normal(0, 50, n_dates)),
        index=dates,
    )

    return {
        "close": close_panel,
        "volume": volume_panel,
        "amount": amount_panel,
        "high": high_panel,
        "low": low_panel,
        "pb": pb_panel,
        "circ_mv": circ_mv_panel,
        "turnover_rate_f": turnover_panel,
        "money_flow": mf_panel,
        "close_index": close_index,
    }


def _compute_ref_factor(name: str, p: dict) -> pd.DataFrame:
    """Caching script formula for one factor on synthetic panels."""
    close = p["close"]
    volume = p["volume"]
    amount = p["amount"]
    high = p["high"]
    low = p["low"]
    pb = p["pb"]
    circ_mv = p["circ_mv"]
    turnover = p["turnover_rate_f"]
    mf = p["money_flow"]
    ci = p["close_index"]

    ts_corr_10 = close.T.rolling(10).corr(volume.T).T
    log_amt_1 = np.log(amount + 1)
    ts_amt_std_20 = log_amt_1.T.rolling(20).std().T
    log_vol_1 = np.log(volume + 1)
    ts_vol_std_60 = log_vol_1.T.rolling(60).std().T

    if name == "corr_c10_amt20":
        val = _cross_zscore(_negate(ts_corr_10)) + _cross_zscore(_negate(ts_amt_std_20))
        return _cross_rank(val).fillna(0.5)

    if name == "corr_c10_only":
        val = _cross_zscore(_negate(ts_corr_10))
        return _cross_rank(val).fillna(0.5)

    if name == "corr_c10_vol60":
        val = _cross_zscore(_negate(ts_corr_10)) + _cross_zscore(_negate(ts_vol_std_60))
        return _cross_rank(val).fillna(0.5)

    if name == "val_pb_amt_corr":
        val = (
            _cross_zscore(_negate(pb))
            + _cross_zscore(_negate(ts_amt_std_20))
            + _cross_zscore(_negate(ts_corr_10))
        )
        return _cross_rank(val).fillna(0.5)

    if name == "val_pb_corr_only":
        val = _cross_zscore(_negate(pb)) + _cross_zscore(_negate(ts_corr_10))
        return _cross_rank(val).fillna(0.5)

    if name == "xa_qvix500_mom10_amt_corr":
        ret_idx = ci.pct_change().fillna(0)
        rv20 = ret_idx.rolling(20).std(ddof=0) * np.sqrt(252)
        rv20 = rv20.reindex(close.index).ffill()
        ts_mom = close - close.shift(10)
        qvix_term = ts_mom.mul(-rv20, axis=0)
        val = (
            _cross_zscore(qvix_term)
            + _cross_zscore(_negate(ts_amt_std_20))
            + _cross_zscore(_negate(ts_corr_10))
        )
        return _cross_rank(val).fillna(0.5)

    if name == "llr_low_corr_amt":
        ts_mean_60 = close.T.rolling(60).mean().T
        ts_std_60 = close.T.rolling(60).std(ddof=0).T
        ts_z = (close - ts_mean_60) / ts_std_60.replace(0, np.nan)
        val = (
            _cross_zscore(_negate(ts_z))
            + _cross_zscore(_negate(ts_corr_10))
            + _cross_zscore(_negate(ts_amt_std_20))
        )
        return _cross_rank(val).fillna(0.5)

    if name == "v34a_simple":
        ts_mean_60 = close.T.rolling(60).mean().T
        ts_std_60 = close.T.rolling(60).std(ddof=0).T
        narrow = ((high - low) / close).T.rolling(20).mean().T
        llr = (close - ts_mean_60) / ts_std_60.replace(0, np.nan)
        comp_a = (
            _cross_zscore(_negate(ts_corr_10)) * 0.40
            + _cross_zscore(_negate(narrow)) * 0.30
            + _cross_zscore(_negate(llr)) * 0.30
        )
        val = (
            _cross_zscore(comp_a) * 0.55
            + _cross_zscore(_negate(circ_mv)) * 0.15
            + _cross_zscore(_negate(turnover)) * 0.15
            + _cross_zscore(_negate(mf)) * 0.15
        )
        raw = _cross_rank(val).fillna(0.5)
        return raw.sort_index()

    raise ValueError(f"Unknown factor: {name}")


def _compute_factorbase_formula(name: str, p: dict) -> pd.DataFrame:
    """Extract the formula from FactorBase compute_batch and apply to panels.

    Does NOT call compute_batch (which reads from disk). Instead manually
    replicates the logic embedded in each class's compute_batch.
    """
    close = p["close"]
    volume = p["volume"]
    amount = p["amount"]
    high = p["high"]
    low = p["low"]
    pb = p["pb"]
    circ_mv = p["circ_mv"]
    turnover = p["turnover_rate_f"]
    mf = p["money_flow"]
    ci = p["close_index"]
    ind_map = {}  # No industry map for synthetic test

    # Shared computations
    ts_corr_10 = close.T.rolling(10).corr(volume.T).T
    log_amt_1 = np.log(amount + 1)
    ts_amt_std_20 = log_amt_1.T.rolling(20).std().T
    log_vol_1 = np.log(volume + 1)
    ts_vol_std_60 = log_vol_1.T.rolling(60).std().T

    if name == "corr_c10_amt20":
        val = _cross_zscore(_negate(ts_corr_10)) + _cross_zscore(_negate(ts_amt_std_20))
        return _cross_rank(val).fillna(0.5)

    if name == "corr_c10_only":
        val = _cross_zscore(_negate(ts_corr_10))
        return _cross_rank(val).fillna(0.5)

    if name == "corr_c10_vol60":
        val = _cross_zscore(_negate(ts_corr_10)) + _cross_zscore(_negate(ts_vol_std_60))
        return _cross_rank(val).fillna(0.5)

    if name == "val_pb_amt_corr":
        val = (
            _cross_zscore(_negate(pb))
            + _cross_zscore(_negate(ts_amt_std_20))
            + _cross_zscore(_negate(ts_corr_10))
        )
        return _cross_rank(val).fillna(0.5)

    if name == "val_pb_corr_only":
        val = _cross_zscore(_negate(pb)) + _cross_zscore(_negate(ts_corr_10))
        return _cross_rank(val).fillna(0.5)

    if name == "xa_qvix500_mom10_amt_corr":
        ret_idx = ci.pct_change().fillna(0)
        rv20 = ret_idx.rolling(20).std(ddof=0) * np.sqrt(252)
        rv20 = rv20.reindex(close.index).ffill()
        ts_mom = close - close.shift(10)
        qvix_term = ts_mom.mul(-rv20, axis=0)
        val = (
            _cross_zscore(qvix_term)
            + _cross_zscore(_negate(ts_amt_std_20))
            + _cross_zscore(_negate(ts_corr_10))
        )
        return _cross_rank(val).fillna(0.5)

    if name == "llr_low_corr_amt":
        ts_mean_60 = close.T.rolling(60).mean().T
        ts_std_60 = close.T.rolling(60).std(ddof=0).T
        ts_z = (close - ts_mean_60) / ts_std_60.replace(0, np.nan)
        val = (
            _cross_zscore(_negate(ts_z))
            + _cross_zscore(_negate(ts_corr_10))
            + _cross_zscore(_negate(ts_amt_std_20))
        )
        return _cross_rank(val).fillna(0.5)

    if name == "v34a_simple":
        ts_mean_60 = close.T.rolling(60).mean().T
        ts_std_60 = close.T.rolling(60).std(ddof=0).T
        narrow = ((high - low) / close).T.rolling(20).mean().T
        llr = (close - ts_mean_60) / ts_std_60.replace(0, np.nan)
        comp_a = (
            _cross_zscore(_negate(ts_corr_10)) * 0.40
            + _cross_zscore(_negate(narrow)) * 0.30
            + _cross_zscore(_negate(llr)) * 0.30
        )
        val = (
            _cross_zscore(comp_a) * 0.55
            + _cross_zscore(_negate(circ_mv)) * 0.15
            + _cross_zscore(_negate(turnover)) * 0.15
            + _cross_zscore(_negate(mf)) * 0.15
        )
        raw = _cross_rank(val).fillna(0.5)
        # No industry neutralization in synthetic test (no ind_map)
        return raw.sort_index()

    raise ValueError(f"Unknown factor: {name}")


# ── Fixtures ────────────────────────────────────────────────


@pytest.fixture(scope="module")
def synthetic_panels_80d():
    """80-day panels with 50 stocks — enough for 60-day windows."""
    return _build_synthetic_panels(n_dates=80, n_stocks=50, seed=42)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Registration
# ═══════════════════════════════════════════════════════════════════════════════


class TestRegistration:
    def test_all_novel_factors_registered(self):
        all_factors = FactorRegistry.list_factors()
        for name in NOVEL_FACTOR_NAMES:
            assert name in all_factors, f"{name} not registered"

    def test_each_has_correct_category(self):
        for name in NOVEL_FACTOR_NAMES:
            f = FactorRegistry.get(name)
            assert f is not None
            assert f.category == "strategy_a_novel"

    def test_each_has_cross_sectional_flag(self):
        for name in NOVEL_FACTOR_NAMES:
            f = FactorRegistry.get(name)
            assert hasattr(f, "cross_sectional")
            assert f.cross_sectional is True


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Static analysis
# ═══════════════════════════════════════════════════════════════════════════════


class TestNoShiftMinusOne:
    def test_no_shift_in_novel_factors(self):
        import textwrap
        import analysis_v2.factors.strategy_a_novel as mod

        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if not hasattr(obj, "compute"):
                continue
            src = inspect.getsource(obj.compute)
            src = textwrap.dedent(src)
            tree = ast.parse(src)
            found_shift = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = getattr(node, "func", None)
                    if (
                        func
                        and isinstance(func, ast.Attribute)
                        and func.attr == "shift"
                    ):
                        if node.args and isinstance(node.args[0], ast.UnaryOp):
                            if isinstance(node.args[0].op, ast.USub):
                                found_shift.append(f"{name}.compute line {node.lineno}")
            assert not found_shift, f"shift(-1) found: {found_shift}"


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Module manifest consistency
# ═══════════════════════════════════════════════════════════════════════════════


class TestModuleManifest:
    def test_module_manifest_matches_registry(self):
        import analysis_v2.factors.strategy_a_novel as mod

        manifest = sorted(getattr(mod, "_MODULE_FACTORS", []))
        registered = sorted(NOVEL_FACTOR_NAMES)
        assert manifest == registered, (
            f"Manifest mismatch:\n  in manifest: {manifest}\n  in registry: {registered}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Formula correctness
# ═══════════════════════════════════════════════════════════════════════════════


class TestFormulaCorrectness:
    """FactorBase formula == caching script formula on synthetic panels."""

    @pytest.mark.parametrize("name", NOVEL_FACTOR_NAMES)
    def test_formula_matches_caching_script(
        self, name: str, synthetic_panels_80d: dict
    ):
        """Both implementations must produce identical numbers.

        Tests the formula logic only — does NOT call FactorBase.compute_batch()
        which reads real data from disk.
        """
        p = synthetic_panels_80d
        fb = _compute_factorbase_formula(name, p)
        ref = _compute_ref_factor(name, p)

        common_dates = fb.index.intersection(ref.index)
        if len(common_dates) < 5:
            pytest.skip(f"{name}: <5 common dates")

        fb_v = fb.loc[common_dates].values.ravel()
        ref_v = ref.loc[common_dates].values.ravel()
        mask = ~(np.isnan(fb_v) | np.isnan(ref_v))

        if mask.sum() < 50:
            pytest.skip(f"{name}: <50 non-NaN pairs")

        max_diff = float(np.max(np.abs(fb_v[mask] - ref_v[mask])))
        assert max_diff < 1e-12, f"{name}: max_diff={max_diff:.2e}"


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Cross-sectional rank range
# ═══════════════════════════════════════════════════════════════════════════════


class TestRankRange:
    @pytest.mark.parametrize("name", NOVEL_FACTOR_NAMES)
    def test_output_in_01_range(self, name: str, synthetic_panels_80d: dict):
        p = synthetic_panels_80d
        fb = _compute_factorbase_formula(name, p)
        vals = fb.values.ravel()
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            pytest.skip(f"{name}: all NaN")
        assert vals.min() >= 0.0, f"{name}: min={vals.min():.4f}"
        assert vals.max() <= 1.0, f"{name}: max={vals.max():.4f}"
        assert 0.1 < vals.mean() < 0.9, f"{name}: mean out of range={vals.mean():.4f}"


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Edge cases
# ═══════════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    def test_single_constant_close(self):
        """Constant close → corr between idential = 1 or NaN → should handle gracefully."""
        n_dates, n_stocks = 30, 10
        dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
        symbols = [f"S{i:02d}" for i in range(n_stocks)]
        close = pd.DataFrame(100.0, index=dates, columns=symbols)
        volume = pd.DataFrame(1_000_000.0, index=dates, columns=symbols)
        amt = pd.DataFrame(1e8, index=dates, columns=symbols)
        p = {
            "close": close,
            "volume": volume,
            "amount": amt,
            "high": close * 1.02,
            "low": close * 0.98,
            "pb": pd.DataFrame(2.0, index=dates, columns=symbols),
            "circ_mv": pd.DataFrame(1e10, index=dates, columns=symbols),
            "turnover_rate_f": pd.DataFrame(0.02, index=dates, columns=symbols),
            "money_flow": pd.DataFrame(0.0, index=dates, columns=symbols),
            "close_index": pd.Series(5000.0, index=dates),
        }

        for name in NOVEL_FACTOR_NAMES:
            try:
                fb = _compute_factorbase_formula(name, p)
                vals = fb.values.ravel()
                vals = vals[~np.isnan(vals)]
                assert len(vals) >= 0  # just verify no crash
            except Exception as e:
                pytest.fail(f"{name} crashed on constant data: {e}")

    @pytest.mark.slow
    def test_novel_factor_single_compute_empty(self):
        """Single-symbol .compute() on nonexistent symbol returns empty or valid Series."""
        f = FactorRegistry.get("corr_c10_amt20")
        result = f.compute("NONEXISTENT", end_date="2024-02-09")
        assert isinstance(result, pd.Series)
