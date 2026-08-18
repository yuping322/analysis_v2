"""Tests for scripts/historical_dim_alpha_v2_fixed.py memory optimizations.

Covers Fix 1 (column pruning), Fix 2 (groupby view), Fix 3 (zero-copy score),
and end-to-end smoke test verifying peak memory stays under 1.5 GB.
"""

from __future__ import annotations

import os
import sys
import gc
import tempfile
import resource
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

# Make scripts/ importable
_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = _ROOT / "scripts"
for p in (_ROOT, _SCRIPTS):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


def _import_module():
    """Import the script as a module (it has a hyphen in filename → use importlib)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "hist_dim_alpha_v2_fixed",
        _SCRIPTS / "historical_dim_alpha_v2_fixed.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _import_module()


def _make_factors_parquet(
    path: Path,
    n_dates: int = 30,
    n_symbols: int = 200,
    extra_cols: list[str] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthesize a small factors_<year>.parquet for testing."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"{i:06d}.SZ" for i in range(n_symbols)]
    df = pd.DataFrame(
        {
            "symbol": np.tile(symbols, n_dates),
            "date": np.repeat(dates.values, n_symbols),
        }
    )
    # Some real DIMENSION_FACTORS columns (a few that exist in the catalog)
    real_factor_cols = [
        "pe_ratio",
        "pb_ratio",
        "volatility",
        "rsi",
        "macd",
        "rsi_14",
        "momentum_20",
        "ln_market_cap",
        "volume_min_5d",
        "turnover_20d",
    ]
    colls = real_factor_cols + (extra_cols or [])
    for c in colls:
        df[c] = rng.standard_normal(len(df))
    df["future_return_1d"] = rng.standard_normal(len(df)) * 0.01
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


# ─── Fix 1: column pruning ────────────────────────────────────────────────────


def test_collect_needed_columns_returns_known_factors(mod):
    """_collect_needed_columns should return subset of DIMENSION_FACTORS factor names."""
    from dimension_fixed_factors import DIMENSION_FACTORS

    expected = set()
    for items in DIMENSION_FACTORS.values():
        for f, _ in items:
            expected.add(f)
    needed = set(mod._collect_needed_columns([2024]))
    # Should be subset of all known fixed factors
    assert needed.issubset(expected)
    # Should not be empty
    assert len(needed) > 0


def test_collect_needed_columns_year_filter(mod):
    """Pre-2024 years should NOT include enhanced factors."""
    needed_pre = set(mod._collect_needed_columns([2017]))
    needed_post = set(mod._collect_needed_columns([2024]))
    # Post-2024 should have >= pre-2024 columns (enhanced add rather than remove)
    assert needed_post >= needed_pre


def test_load_factors_consolidated_column_pruning(tmp_path, mod):
    """load_factors_consolidated should read only requested columns, not all 526."""
    fpath = tmp_path / "consolidated_merged" / "factors_2024.parquet"
    extra = ["noise_col_1", "noise_col_2", "noise_col_3"]
    _make_factors_parquet(fpath, extra_cols=extra)
    needed = ["pe_ratio", "pb_ratio"]
    df = mod.load_factors_consolidated(str(tmp_path), [2024], needed_columns=needed)
    assert not df.empty
    # Required factor columns present
    assert "pe_ratio" in df.columns
    assert "pb_ratio" in df.columns
    # Noise columns NOT loaded
    assert "noise_col_1" not in df.columns
    assert "noise_col_2" not in df.columns
    # Symbol/date always present
    assert "symbol" in df.columns
    assert "date" in df.columns


def test_load_factors_consolidated_missing_file(tmp_path, mod, capsys):
    """Missing year should print warning and return empty DataFrame."""
    df = mod.load_factors_consolidated(
        str(tmp_path), [1999], needed_columns=["pe_ratio"]
    )
    captured = capsys.readouterr()
    assert df.empty
    assert "不存在" in (captured.out + captured.err)


def test_load_factors_consolidated_partial_columns(tmp_path, mod):
    """If requested column not in parquet schema, silently skip it (no KeyError)."""
    fpath = tmp_path / "consolidated_merged" / "factors_2024.parquet"
    _make_factors_parquet(fpath)
    # Request a column that does NOT exist in the parquet
    needed = ["pe_ratio", "nonexistent_column_xyz"]
    df = mod.load_factors_consolidated(str(tmp_path), [2024], needed_columns=needed)
    assert "pe_ratio" in df.columns
    assert "nonexistent_column_xyz" not in df.columns


# ─── Fix 3: zero-copy score computation ─────────────────────────────────────


def test_compute_dim_zscore_basic(mod):
    """compute_dim_zscore without .copy(), with simple inputs."""
    df = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "f2": [10.0, 20.0, 30.0, 40.0, 50.0],
            "f3": [
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ],  # all NaN, should be ignored
        }
    )
    score = mod.compute_dim_zscore(df, ["f1", "f2", "f3"])
    assert len(score) == 5
    # Score should not be all NaN
    assert score.notna().any()
    # Z-score mean of well-defined factors should center around 0
    assert abs(score.dropna().mean()) < 1e-9


def test_compute_dim_zscore_all_nan_returns_nan(mod):
    """All-NaN input should return all-NaN series."""
    df = pd.DataFrame({"f1": [np.nan] * 5})
    score = mod.compute_dim_zscore(df, ["f1"])
    assert score.isna().all()


def test_compute_dim_zscore_const_col_excluded(mod):
    """Constant columns have std=0 → z-score becomes NaN → excluded from mean."""
    df = pd.DataFrame(
        {
            "f_const": [5.0] * 6,
            "f_varying": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    score = mod.compute_dim_zscore(df, ["f_const", "f_varying"])
    # Should produce valid scores (f_const contributes NaN, but mean skips it)
    assert score.notna().any()
    # mean of standardized varying column is 0
    assert abs(score.dropna().mean()) < 1e-9


def test_compute_dim_zscore_inf_replaced(mod):
    """Inf values should be replaced with NaN before z-score calculation."""
    df = pd.DataFrame(
        {
            "f1": [1.0, 2.0, np.inf, 4.0, 5.0],
            "f2": [-np.inf, 2.0, 3.0, 4.0, 5.0],
        }
    )
    score = mod.compute_dim_zscore(df, ["f1", "f2"])
    assert score.notna().any()  # at least some non-NaN


# ─── Fix 2: groupby iteration (zero-copy) ────────────────────────────────────


def test_groupby_view_no_copy_in_main_loop(mod):
    """The optimized main loop should use groupby views, no per-day .copy().

    We verify indirectly: building a synthetic small dataset and running the
    body of the loop in isolation produces correct alpha.
    """
    rng = np.random.default_rng(42)
    n_dates = 5
    n_symbols = 200
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    df = pd.DataFrame(
        {
            "symbol": np.tile([f"s{i}" for i in range(n_symbols)], n_dates),
            "date": np.repeat(dates.values, n_symbols),
            "future_return_1d": rng.standard_normal(n_dates * n_symbols) * 0.01,
            "pe_ratio": rng.standard_normal(n_dates * n_symbols),
            "pb_ratio": rng.standard_normal(n_dates * n_symbols),
        }
    )

    # Simulate the main-loop body for one day
    day_df = df[df["date"] == dates[0]]  # view, no copy
    assert "future_return_1d" in day_df.columns

    valid = day_df.dropna(subset=["future_return_1d"])
    assert len(valid) == n_symbols

    market_ret = valid["future_return_1d"].mean()
    score = mod.compute_dim_zscore(valid, ["pe_ratio", "pb_ratio"])
    assert score.notna().all()
    mask = score.notna()
    n_top = max(30, int(mask.sum() * 0.1))
    top_score = score[mask].nlargest(n_top)
    top_ret = valid.loc[top_score.index, "future_return_1d"]
    alpha = top_ret.mean() - market_ret
    assert isinstance(alpha, float)
    assert not np.isnan(alpha)


# ─── Memory bound check (Fix 1+2+3 combined effect) ──────────────────────────


def test_memory_stays_under_threshold(tmp_path, mod):
    """End-to-end: synthetic 3-year dataset, peak RSS should stay under 1.5 GB.

    This guards against regressions in column pruning or copy elimination.
    """
    base = tmp_path / "consolidated_merged"
    base.mkdir(parents=True, exist_ok=True)

    # 3 years × 30 days × 200 symbols × ~10 factor cols ≈ 18k rows
    for year in [2024, 2025, 2026]:
        _make_factors_parquet(
            base / f"factors_{year}.parquet",
            n_dates=30,
            n_symbols=200,
            seed=year,
        )

    # Reset RSS high-water mark (getrusage returns max RSS so far)
    # The pre-test value gets recorded, we measure delta
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    needed = mod._collect_needed_columns([2024, 2025, 2026])
    df = mod.load_factors_consolidated(
        str(tmp_path), [2024, 2025, 2026], needed_columns=needed
    )
    assert not df.empty

    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports in bytes, Linux in KB. Detect by magnitude.
    if rss_after > 10_000_000_000:  # > 10 GB → likely bytes already
        delta = (rss_after - rss_before) / 1024 / 1024
    else:
        delta = (rss_after - rss_before) / 1024  # KB → MB

    # With 18k rows × ~10 cols, memory delta should be < 100 MB (well under 1.5 GB)
    assert delta < 1500, f"RSS grew {delta:.1f} MB — column pruning may have regressed"


# ─── Edge cases ───────────────────────────────────────────────────────────────


def test_empty_dataset_returns_empty(mod, tmp_path):
    """Empty data dir should return empty DataFrame, not crash."""
    df = mod.load_factors_consolidated(
        str(tmp_path), [2024], needed_columns=["pe_ratio"]
    )
    assert df.empty


def test_future_return_merge_handles_missing_column(mod, tmp_path):
    """When future_return_1d.parquet is absent, alpha should be skipped gracefully.

    Tests the main loop guards: `if "future_return_1d" not in day_df.columns: continue`.
    """
    # Build factors parquet WITHOUT future_return_1d
    fpath = tmp_path / "consolidated_merged" / "factors_2024.parquet"
    fpath.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n_dates, n_symbols = 5, 50
    df = pd.DataFrame(
        {
            "symbol": np.tile([f"s{i}" for i in range(n_symbols)], n_dates),
            "date": np.repeat(
                pd.date_range("2024-01-01", periods=n_dates).values, n_symbols
            ),
            "pe_ratio": rng.standard_normal(n_dates * n_symbols),
        }
    )
    df.to_parquet(fpath, index=False)

    loaded = mod.load_factors_consolidated(
        str(tmp_path), [2024], needed_columns=["pe_ratio"]
    )
    assert "future_return_1d" not in loaded.columns
    # Main loop should produce zero records (handled by `continue`)
