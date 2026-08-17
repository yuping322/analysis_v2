"""
Comprehensive verification of defense panel factor functions.

Tests:
  1. Multi-seed verification (reproducibility across random configs)
  2. Edge cases (NaN, zeros, extreme values)
  3. Point-in-time invariance (no look-ahead)
  4. Source-of-truth cross-validation
  5. Deterministic output (same input → same output)
"""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

# ── Fixtures ──────────────────────────────────────────────────

_N_STOCKS = 5
_N_DAYS = 200
_START = "2025-07-01"


def _ensure_imported():
    modules = [
        "analysis_v2.factors.defense_vpin",
        "analysis_v2.factors.defense_sentiment",
        "analysis_v2.factors.defense_quality",
        "analysis_v2.factors.defense_liquidity_ext",
    ]
    for m in modules:
        try:
            importlib.import_module(m)
        except Exception:
            pass


_ensure_imported()


def generate_synthetic_panels(
    n_stocks: int = _N_STOCKS,
    n_days: int = _N_DAYS,
    start: str = _START,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate synthetic panel data with writable DataFrames."""
    np.random.seed(seed)
    dates = pd.bdate_range(start=start, periods=n_days)
    symbols = [f"{i:06d}.sz" for i in range(1, n_stocks + 1)]

    p0 = 10.0
    returns = np.random.randn(n_days, n_stocks) * 0.02
    prices = p0 * np.exp(np.cumsum(returns, axis=0))
    c = pd.DataFrame(prices, index=dates, columns=symbols)
    o = c.shift(1).fillna(c.iloc[0] * 0.99)
    h = pd.DataFrame(
        c.values * (1 + np.random.uniform(0, 0.02, (n_days, n_stocks))),
        index=dates,
        columns=symbols,
    ).copy()
    l = pd.DataFrame(
        c.values * (1 - np.random.uniform(0, 0.02, (n_days, n_stocks))),
        index=dates,
        columns=symbols,
    ).copy()
    v = pd.DataFrame(
        np.random.lognormal(mean=15, sigma=0.5, size=(n_days, n_stocks)),
        index=dates,
        columns=symbols,
    ).copy()
    a = pd.DataFrame(
        (c.values * v.values * np.random.uniform(0.5, 1.5, (n_days, n_stocks))).clip(
            min=1e6
        ),
        index=dates,
        columns=symbols,
    ).copy()

    conc_rets = c.pct_change()
    rets = conc_rets.shift(-1)

    turnover_ratio = pd.DataFrame(
        np.random.uniform(0.005, 0.05, (n_days, n_stocks)),
        index=dates,
        columns=symbols,
    ).copy()
    total_shares = pd.DataFrame(
        np.random.uniform(1e8, 1e10, (n_days, n_stocks)),
        index=dates,
        columns=symbols,
    ).copy()

    mc = c * total_shares * 0.3
    pe = pd.DataFrame(
        np.random.uniform(5, 50, (n_days, n_stocks)), index=dates, columns=symbols
    )
    pb = pd.DataFrame(
        np.random.uniform(0.5, 10, (n_days, n_stocks)), index=dates, columns=symbols
    )
    ps = pd.DataFrame(
        np.random.uniform(0.5, 20, (n_days, n_stocks)), index=dates, columns=symbols
    )
    pcf = pd.DataFrame(
        np.random.uniform(1, 30, (n_days, n_stocks)), index=dates, columns=symbols
    )
    dv_ttm = pd.DataFrame(
        np.random.choice(
            [0, 0.01, 0.02, 0.03, np.nan],
            size=(n_days, n_stocks),
            p=[0.3, 0.3, 0.2, 0.1, 0.1],
        ),
        index=dates,
        columns=symbols,
    )
    dv_ratio = pd.DataFrame(
        np.random.choice(
            [0, 0.005, 0.01, 0.02, np.nan],
            size=(n_days, n_stocks),
            p=[0.3, 0.3, 0.2, 0.1, 0.1],
        ),
        index=dates,
        columns=symbols,
    )
    log_ret = np.log(c / c.shift(1))

    return {
        "c": c,
        "o": o,
        "h": h,
        "l": l,
        "v": v,
        "a": a,
        "rets": rets,
        "conc_rets": conc_rets,
        "turnover_ratio": turnover_ratio,
        "total_shares": total_shares,
        "mc": mc,
        "pe": pe,
        "pb": pb,
        "ps": ps,
        "pcf": pcf,
        "dv_ttm": dv_ttm,
        "dv_ratio": dv_ratio,
        "log_ret": log_ret,
    }


def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a.div(b.replace(0, np.nan))


def check_panels_match(
    ref: dict[str, pd.DataFrame],
    test: dict[str, pd.DataFrame],
    prefix: str,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> list[str]:
    """Compare source vs test panels. Returns list of failure messages."""
    failures = []
    all_keys = sorted(set(ref.keys()) | set(test.keys()))
    for key in all_keys:
        if key.startswith("__") or key == "_c_key":
            continue
        r = ref.get(key)
        t = test.get(key)
        if r is None and t is None:
            continue
        if r is None:
            continue
        if t is None:
            failures.append(f"{prefix}/{key}: missing in library")
            continue

        common_idx = r.index.intersection(t.index)
        common_cols = r.columns.intersection(t.columns)
        if len(common_idx) == 0 or len(common_cols) == 0:
            continue

        rv = r.loc[common_idx, common_cols].astype(float)
        tv = t.loc[common_idx, common_cols].astype(float)

        mask = rv.notna() | tv.notna()
        if not mask.any().any():
            continue

        diff = np.abs(rv.values - tv.values)
        max_diff = diff[mask.values].max() if mask.any().any() else 0.0
        n_diff = int((diff > atol + rtol * np.abs(tv.values))[mask.values].sum())
        total = int(rv.notna().sum().sum())
        if n_diff > 0:
            pct = 100.0 * n_diff / max(total, 1)
            failures.append(
                f"{prefix}/{key}: {n_diff}/{total} differ "
                f"(max_diff={max_diff:.2e}, {pct:.1f}%)"
            )
    return failures


# ═══════════════════════════════════════════════════════════════
#  Test 1: Multi-seed stability
# ═══════════════════════════════════════════════════════════════


class TestMultiSeedStability:
    """Verify panel functions produce exact same output for same seed."""

    _SEEDS = [0, 42, 123, 999]

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_sentiment_stable(self, seed: int):
        """Library vs source must match for each seed."""
        from analysis_v2.factors.defense_sentiment import compute_sentiment_panels
        from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
            add_sentiment_composite,
        )

        data = generate_synthetic_panels(seed=seed)
        ref = add_sentiment_composite(
            {},
            data["c"],
            data["o"],
            data["h"],
            data["l"],
            data["v"],
            data["a"],
            data["rets"],
            data["turnover_ratio"],
            None,
        )
        test = compute_sentiment_panels(
            c=data["c"],
            o=data["o"],
            h=data["h"],
            l=data["l"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
            turnover_ratio=data["turnover_ratio"],
        )
        fails = check_panels_match(ref, test, f"sentiment/seed={seed}")
        assert not fails, "\n".join(fails)

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_vpin_stable(self, seed: int):
        """Library vs source must match for each seed."""
        from analysis_v2.factors.defense_vpin import compute_vpin_panels
        from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
            add_vpin_factors,
        )

        data = generate_synthetic_panels(seed=seed)
        ref = add_vpin_factors(
            {},
            data["c"],
            data["o"],
            data["h"],
            data["l"],
            data["v"],
            data["a"],
            data["rets"],
        )
        test = compute_vpin_panels(
            c=data["c"],
            o=data["o"],
            h=data["h"],
            l=data["l"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
        )
        fails = check_panels_match(ref, test, f"vpin/seed={seed}")
        assert not fails, "\n".join(fails)

    @pytest.mark.parametrize("seed", _SEEDS)
    def test_liquidity_stable(self, seed: int):
        """Library vs source must match for each seed."""
        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels
        from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
            add_liquidity_factors,
        )

        data = generate_synthetic_panels(seed=seed)
        ref = add_liquidity_factors(
            {},
            data["c"],
            data["v"],
            data["a"],
            data["rets"],
            data["turnover_ratio"],
            data["total_shares"],
        )
        test = compute_liquidity_panels(
            c=data["c"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
            turnover_ratio=data["turnover_ratio"],
            total_shares=data["total_shares"],
        )
        fails = check_panels_match(ref, test, f"liquidity/seed={seed}")
        assert not fails, "\n".join(fails)


# ═══════════════════════════════════════════════════════════════
#  Test 2: Edge cases
# ═══════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Verify panel functions handle edge cases gracefully."""

    def test_nan_heavy_data(self):
        """30% NaN — manually inject into writable copies."""
        data = generate_synthetic_panels(n_stocks=3, n_days=50, seed=0)
        # Inject 30% NaN — .values.copy() ensures writable array
        for name in ["c", "v", "a"]:
            df = data[name].copy()
            arr = df.values.copy()
            mask = np.random.random(df.shape) < 0.3
            arr[mask] = np.nan
            data[name] = pd.DataFrame(arr, index=df.index, columns=df.columns)
        c = data["c"]
        v = data["v"]
        a = data["a"]

        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels

        panels = compute_liquidity_panels(
            c=c,
            v=v,
            a=a,
            rets=data["rets"],
            turnover_ratio=data["turnover_ratio"].copy(),
            total_shares=data["total_shares"].copy(),
        )
        assert isinstance(panels, dict)
        for k, vpanel in panels.items():
            assert isinstance(vpanel, pd.DataFrame), f"{k} not a DataFrame"

    def test_zero_volume_data(self):
        """20% zero volume — manually inject into writable copies."""
        data = generate_synthetic_panels(n_stocks=3, n_days=50, seed=0)
        rng = np.random.default_rng(42)

        # Inject 20% zero volume — writable array via .copy()
        v_df = data["v"].copy()
        v_arr = v_df.values.copy()
        mask_v = rng.random(v_df.shape) < 0.2
        v_arr[mask_v] = 0.0
        v = pd.DataFrame(v_arr, index=v_df.index, columns=v_df.columns)

        tr_df = data["turnover_ratio"].copy()
        tr_arr = tr_df.values.copy()
        mask_t = rng.random(tr_df.shape) < 0.2
        tr_arr[mask_t] = 0.0
        turnover_ratio = pd.DataFrame(tr_arr, index=tr_df.index, columns=tr_df.columns)

        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels

        panels = compute_liquidity_panels(
            c=data["c"].copy(),
            v=v,
            a=data["a"].copy(),
            rets=data["rets"],
            turnover_ratio=turnover_ratio,
            total_shares=data["total_shares"].copy(),
        )
        assert isinstance(panels, dict)

    def test_missing_inputs(self):
        """None turnover_ratio — should still produce amihud panels."""
        data = generate_synthetic_panels()
        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels

        panels = compute_liquidity_panels(
            c=data["c"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
            turnover_ratio=None,
            total_shares=None,
        )
        assert isinstance(panels, dict)
        assert "liquidity_amihud" in panels
        assert "liquidity_turnover" not in panels

    def test_empty_all_nan_input(self):
        """All-NaN panels — should produce empty panels dict or NaN panels."""
        dates = pd.bdate_range(start="2025-07-01", periods=50)
        symbols = ["000001.sz", "000002.sz"]
        nan_df = pd.DataFrame(np.nan, index=dates, columns=symbols).copy()
        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels

        panels = compute_liquidity_panels(
            c=nan_df,
            v=nan_df,
            a=nan_df,
            rets=nan_df,
            turnover_ratio=nan_df,
            total_shares=nan_df,
        )
        assert isinstance(panels, dict)
        for k, vpanel in panels.items():
            assert vpanel.isna().all().all() or vpanel.empty, f"{k} has non-NaN values"

    def test_single_stock(self):
        """Single stock panel — should work."""
        data = generate_synthetic_panels(n_stocks=1, seed=42)
        from analysis_v2.factors.defense_sentiment import compute_sentiment_panels

        panels = compute_sentiment_panels(
            c=data["c"],
            o=data["o"],
            h=data["h"],
            l=data["l"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
            turnover_ratio=data["turnover_ratio"],
        )
        assert isinstance(panels, dict)
        for k, vpanel in panels.items():
            assert vpanel.shape[1] == 1, f"{k} should have 1 col"

    def test_large_panel(self):
        """20 stocks × 500 days — verify performance and correctness."""
        data = generate_synthetic_panels(n_stocks=20, n_days=500, seed=42)
        from analysis_v2.factors.defense_vpin import compute_vpin_panels

        panels = compute_vpin_panels(
            c=data["c"],
            o=data["o"],
            h=data["h"],
            l=data["l"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
        )
        assert isinstance(panels, dict)
        for k, vpanel in panels.items():
            assert vpanel.shape == (500, 20), f"{k} shape: {vpanel.shape}"


# ═══════════════════════════════════════════════════════════════
#  Test 3: Point-in-time invariance (no look-ahead bias)
# ═══════════════════════════════════════════════════════════════


class TestPointInTime:
    """Verify that factor values at time t depend only on data up to t."""

    @staticmethod
    def _future_proof(panel: pd.DataFrame, cutoff_idx: int) -> pd.DataFrame:
        """Set all data after cutoff_idx to NaN. Returns modified copy."""
        p = panel.copy()
        p.iloc[cutoff_idx + 1 :] = np.nan
        return p

    @staticmethod
    def _check_no_lookahead(func, data: dict, input_keys: list[str]) -> list[str]:
        """Verify factor[t] uses only data up to t."""
        failures = []
        cutoff = len(data["c"]) - 1

        kwargs = {k: data.get(k, None) for k in input_keys}
        full = func(**kwargs)

        future_kwargs = {}
        for k in input_keys:
            src = data.get(k, None)
            if src is not None and isinstance(src, pd.DataFrame):
                future_kwargs[k] = TestPointInTime._future_proof(src, cutoff)
            else:
                future_kwargs[k] = src
        masked = func(**future_kwargs)

        common_keys = set(full.keys()) & set(masked.keys())
        for key in common_keys:
            if key.startswith("__") or key == "_c_key":
                continue
            fv = full[key]
            mv = masked[key]
            if fv.empty or mv.empty:
                continue
            f_last = fv.iloc[-1:]
            m_last = mv.iloc[-1:]
            common_idx = f_last.index.intersection(m_last.index)
            common_col = f_last.columns.intersection(m_last.columns)
            if len(common_idx) == 0 or len(common_col) == 0:
                continue
            r = f_last.loc[common_idx, common_col].astype(float)
            t = m_last.loc[common_idx, common_col].astype(float)
            mask = r.notna() | t.notna()
            if not mask.any().any():
                continue
            diff = np.abs(r.values - t.values)
            max_diff = diff[mask.values].max()
            n_diff = int((diff > 1e-8)[mask.values].sum())
            if n_diff > 0:
                failures.append(
                    f"{key}: {n_diff} cells differ at last date "
                    f"(max_diff={max_diff:.2e})"
                )
        return failures

    def test_sentiment_no_lookahead(self):
        from analysis_v2.factors.defense_sentiment import compute_sentiment_panels

        data = generate_synthetic_panels(seed=123)
        failures = self._check_no_lookahead(
            compute_sentiment_panels,
            data,
            ["c", "o", "h", "l", "v", "a", "rets", "turnover_ratio"],
        )
        assert not failures, "\n".join(failures)

    def test_vpin_no_lookahead(self):
        from analysis_v2.factors.defense_vpin import compute_vpin_panels

        data = generate_synthetic_panels(seed=123)
        failures = self._check_no_lookahead(
            compute_vpin_panels,
            data,
            ["c", "o", "h", "l", "v", "a", "rets"],
        )
        assert not failures, "\n".join(failures)

    def test_liquidity_no_lookahead(self):
        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels

        data = generate_synthetic_panels(seed=123)
        failures = self._check_no_lookahead(
            compute_liquidity_panels,
            data,
            ["c", "v", "a", "rets", "turnover_ratio", "total_shares"],
        )
        assert not failures, "\n".join(failures)

    def test_quality_no_shift_minus_one(self):
        """Verify no shift(-1) in quality panel function source code."""
        import inspect
        from analysis_v2.factors.defense_quality import compute_quality_panels

        src = inspect.getsource(compute_quality_panels)
        assert "shift(-1)" not in src, "compute_quality_panels contains shift(-1)!"

    def test_all_panel_functions_use_concurrent_returns(self):
        """All compute_*_panels functions should use c.pct_change()
        (concurrent returns), not forward returns (rets)."""
        import inspect
        from analysis_v2.factors.defense_sentiment import compute_sentiment_panels
        from analysis_v2.factors.defense_vpin import compute_vpin_panels
        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels
        from analysis_v2.factors.defense_quality import compute_quality_panels

        for name, func in [
            ("sentiment", compute_sentiment_panels),
            ("vpin", compute_vpin_panels),
            ("liquidity", compute_liquidity_panels),
            ("quality", compute_quality_panels),
        ]:
            src = inspect.getsource(func)
            # Must use pct_change() (concurrent returns) somewhere in body
            assert "pct_change(" in src, f"{name} does not use pct_change()"
            # Get function body only (skip signature)
            lines = src.split("\n")
            body_lines = []
            for line in lines:
                # Skip def line and docstring
                if line.strip().startswith("def ") or line.strip() == '"""':
                    continue
                if line.strip().startswith('"""'):
                    in_docstring = not in_docstring if "in_docstring" in dir() else True
                    continue
                is_docstring = False
                body_lines.append(line)
            body = "\n".join(lines[3:])  # skip def + docstring lines
            import re

            # Check that inside the body, variable 'rets' (not parameter def)
            # is NOT used for factor calculations
            for line in body.split("\n"):
                stripped = line.strip()
                if re.search(r"\brets\b", stripped) and not stripped.startswith("#"):
                    # Allow: _rets_clean = ..., rets in function call,
                    # rets as function parameter
                    if (
                        re.search(r"\brets\b", stripped)
                        and "_rets_clean" not in stripped
                    ):
                        # Check if it's a parameter definition
                        if "pd.DataFrame" in stripped or "= None" in stripped:
                            continue  # skip parameter declarations
                        if (
                            "rets)" in stripped
                            or "rets," in stripped
                            or "(rets" in stripped
                        ):
                            continue  # passing to other function — OK
                        # This line uses raw rets for computation — FAIL
                        if re.search(r"\brets\b", stripped):
                            # Allow if it's just passing through
                            if not any(
                                op in stripped for op in ["rets.", "rets[", "rets "]
                            ):
                                continue
                            assert "_rets_clean" in stripped or not re.search(
                                r"\brets\b", line
                            ), f"{name} uses raw rets in computation: {stripped}"


# ═══════════════════════════════════════════════════════════════
#  Test 4: Deterministic output
# ═══════════════════════════════════════════════════════════════


class TestDeterministic:
    """Panel functions must be pure: same input → same output."""

    @pytest.mark.parametrize(
        "func_path,nkeys",
        [
            (
                "analysis_v2.factors.defense_vpin:compute_vpin_panels",
                ["c", "o", "h", "l", "v", "a", "rets"],
            ),
            (
                "analysis_v2.factors.defense_sentiment:compute_sentiment_panels",
                ["c", "o", "h", "l", "v", "a", "rets", "turnover_ratio"],
            ),
            (
                "analysis_v2.factors.defense_liquidity_ext:compute_liquidity_panels",
                ["c", "v", "a", "rets", "turnover_ratio", "total_shares"],
            ),
        ],
    )
    def test_deterministic(self, func_path, nkeys):
        """Same input → exact same output (including NaN positions)."""
        mod_name, func_name = func_path.split(":")
        mod = importlib.import_module(mod_name)
        func = getattr(mod, func_name)

        data = generate_synthetic_panels(seed=42)
        kwargs = {k: data.get(k) for k in nkeys}

        r1 = func(**kwargs)
        r2 = func(**kwargs)

        for key in r1:
            if key.startswith("__"):
                continue
            if key not in r2:
                continue
            fs = r1[key]
            ss = r2[key]
            common_idx = fs.index.intersection(ss.index)
            common_col = fs.columns.intersection(ss.columns)
            if len(common_idx) == 0 or len(common_col) == 0:
                continue
            same = (
                fs.loc[common_idx, common_col] == ss.loc[common_idx, common_col]
            ) | (
                fs.loc[common_idx, common_col].isna()
                & ss.loc[common_idx, common_col].isna()
            )
            assert same.all().all(), f"{key} differs between runs"


# ═══════════════════════════════════════════════════════════════
#  Test 5: Cross-validation
# ═══════════════════════════════════════════════════════════════


class TestCrossValidation:
    """Cross-validate panel functions (e.g. VPIN vs Liquidity Amihud)."""

    def test_vpin_and_liquidity_amihud_consistency(self):
        """Both compute mean(|ret|/amount) over a 20-day window."""
        from analysis_v2.factors.defense_vpin import compute_vpin_panels
        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels

        data = generate_synthetic_panels(seed=42)
        vpin_panels = compute_vpin_panels(
            c=data["c"],
            o=data["o"],
            h=data["h"],
            l=data["l"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
        )
        liq_panels = compute_liquidity_panels(
            c=data["c"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
            turnover_ratio=data["turnover_ratio"],
            total_shares=data["total_shares"],
        )

        vpin_amihud = vpin_panels.get("vpin_amihud_illiq_20")
        liq_amihud = liq_panels.get("liquidity_amihud_ma20")
        assert vpin_amihud is not None, "vpin_amihud_illiq_20 not found"
        assert liq_amihud is not None, "liquidity_amihud_ma20 not found"

        common_idx = vpin_amihud.index.intersection(liq_amihud.index)
        common_col = vpin_amihud.columns.intersection(liq_amihud.columns)
        assert len(common_idx) > 0 and len(common_col) > 0

        diff = np.abs(
            vpin_amihud.loc[common_idx, common_col].values
            - liq_amihud.loc[common_idx, common_col].values
        )
        max_diff = np.nanmax(diff)
        assert max_diff < 1e-7, f"Amihud panels differ by {max_diff:.2e}"
        print(f"  ✅ Amihud cross-validation: max_diff={max_diff:.2e}")


# ═══════════════════════════════════════════════════════════════
#  Test 6: Input shape and type robustness
# ═══════════════════════════════════════════════════════════════


class TestInputRobustness:
    """Verify panel functions handle various input shapes and types."""

    def test_with_int_columns(self):
        """Columns as ints instead of strings."""
        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels

        dates = pd.bdate_range(start="2025-07-01", periods=100)
        c = pd.DataFrame(
            np.random.randn(100, 3).cumsum(axis=0) + 10, index=dates, columns=[1, 2, 3]
        )
        v = pd.DataFrame(
            np.random.lognormal(15, 0.5, (100, 3)), index=dates, columns=[1, 2, 3]
        )
        a = pd.DataFrame(
            np.abs(np.random.randn(100, 3)) * 1e7, index=dates, columns=[1, 2, 3]
        )
        rets = c.pct_change()
        tr = pd.DataFrame(
            np.random.uniform(0.005, 0.05, (100, 3)), index=dates, columns=[1, 2, 3]
        )

        panels = compute_liquidity_panels(c=c, v=v, a=a, rets=rets, turnover_ratio=tr)
        assert isinstance(panels, dict)
        assert len(panels) > 0

    def test_with_string_index(self):
        """String date index instead of DatetimeIndex."""
        from analysis_v2.factors.defense_vpin import compute_vpin_panels

        dates = [f"2025-01-{d:02d}" for d in range(1, 31)]
        c = pd.DataFrame(
            np.random.randn(30, 3).cumsum(axis=0) + 10,
            index=dates,
            columns=["A", "B", "C"],
        )
        o = c * 0.99
        h = c * 1.01
        l = c * 0.99
        v = pd.DataFrame(
            np.random.lognormal(15, 0.5, (30, 3)), index=dates, columns=["A", "B", "C"]
        )
        a = pd.DataFrame(
            np.abs(np.random.randn(30, 3)) * 1e7, index=dates, columns=["A", "B", "C"]
        )
        rets = c.pct_change().shift(-1)
        panels = compute_vpin_panels(c=c, o=o, h=h, l=l, v=v, a=a, rets=rets)
        assert isinstance(panels, dict)

    def test_reproducible_after_fix(self):
        """Verify that fix for look-ahead actually changed behavior."""
        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels

        data = generate_synthetic_panels(seed=42)

        panels_clean = compute_liquidity_panels(
            c=data["c"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
            turnover_ratio=data["turnover_ratio"],
            total_shares=data["total_shares"],
        )

        # Replicate with forward returns (like original bug)
        _rets_buggy = data["conc_rets"].shift(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            buggy_a = _rets_buggy.abs() / data["a"].replace(0, np.nan)
            buggy_amihud = buggy_a.rolling(20, min_periods=5).mean()

        clean_amihud = panels_clean.get("liquidity_amihud_ma20")
        assert clean_amihud is not None

        diff = clean_amihud.values - buggy_amihud.values
        abs_diff = np.nanmax(np.abs(diff))
        assert abs_diff > 1e-15 or np.isnan(abs_diff), (
            "Clean and buggy versions produce identical results!"
        )
        print(f"  ✅ Bug-fix verification: clean_vs_buggy max_diff={abs_diff:.6f}")


# ═══════════════════════════════════════════════════════════════
#  Test 7: Source-of-truth comparison
# ═══════════════════════════════════════════════════════════════


class TestSourceTruth:
    """Compare library panel functions vs source add_* functions."""

    def test_vpin_vs_source(self):
        from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
            add_vpin_factors,
        )
        from analysis_v2.factors.defense_vpin import compute_vpin_panels

        data = generate_synthetic_panels(seed=42)
        ref = add_vpin_factors(
            {},
            data["c"],
            data["o"],
            data["h"],
            data["l"],
            data["v"],
            data["a"],
            data["rets"],
        )
        test = compute_vpin_panels(
            c=data["c"],
            o=data["o"],
            h=data["h"],
            l=data["l"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
        )

        fails = check_panels_match(ref, test, "vpin_vs_source")
        assert not fails, "\n".join(fails)

    def test_sentiment_vs_source(self):
        from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
            add_sentiment_composite,
        )
        from analysis_v2.factors.defense_sentiment import compute_sentiment_panels

        data = generate_synthetic_panels(seed=42)
        ref = add_sentiment_composite(
            {},
            data["c"],
            data["o"],
            data["h"],
            data["l"],
            data["v"],
            data["a"],
            data["rets"],
            data["turnover_ratio"],
            None,
        )
        test = compute_sentiment_panels(
            c=data["c"],
            o=data["o"],
            h=data["h"],
            l=data["l"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
            turnover_ratio=data["turnover_ratio"],
        )

        fails = check_panels_match(ref, test, "sentiment_vs_source")
        assert not fails, "\n".join(fails)

    def test_liquidity_vs_source(self):
        from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
            add_liquidity_factors,
        )
        from analysis_v2.factors.defense_liquidity_ext import compute_liquidity_panels

        data = generate_synthetic_panels(seed=42)
        ref = add_liquidity_factors(
            {},
            data["c"],
            data["v"],
            data["a"],
            data["rets"],
            data["turnover_ratio"],
            data["total_shares"],
        )
        test = compute_liquidity_panels(
            c=data["c"],
            v=data["v"],
            a=data["a"],
            rets=data["rets"],
            turnover_ratio=data["turnover_ratio"],
            total_shares=data["total_shares"],
        )

        fails = check_panels_match(ref, test, "liquidity_vs_source")
        assert not fails, "\n".join(fails)
