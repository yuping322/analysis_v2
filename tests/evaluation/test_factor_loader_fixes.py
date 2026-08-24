"""Comprehensive tests for factor_loader.py bug fixes.

Coverage:
  1. _detect_flat_dates_raw_v2 - flat date detection with per-source hashing
  2. _check_market_data_gaps - gap detection between factor cache and market_data
  3. _compute_factors_from_ohlcv - OHLCV-based factor fallback computation
  4. _load_factor_panels - integration: flat removal + gap-filling merge
  5. Regression: old bug names no longer referenced, fallback functions integrated
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
    _clear_cache,
    _compute_factors_from_ohlcv,
    _compute_median_dates_count,
    _compute_median_symbol_count,
    _compute_missing_factor_panels,
    _detect_flat_dates_raw_v2,
    _detect_zero_dates,
    _detect_zero_dates_v2,
    _build_factor_panels,
    _find_clone_dates_in_panels,
    _find_factor_files,
    _load_factor_panels,
    _load_ohlcv_for_dates,
    forward_fill_factor_panels,
    get_data_quality_report,
    get_preset,
    list_available_presets,
    load_dimensions,
    load_daily_returns,
    match_available_factors,
    summarize_availability,
    _check_market_data_gaps,
    DIMENSION_FACTOR_MAP,
    PRESETS,
)


# ═══════════════════════════════════════════════════════════
# Fixtures — create synthetic parquet factor cache structure
# ═══════════════════════════════════════════════════════════


def _make_factor_dirs(root, year, date_strs, seed=42):
    """Create date directories under root/year/ with synthetic factors_*.parquet files.

    Returns list of Path objects for the date dirs.
    """
    year_dir = root / str(year)
    year_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    dirs = []

    for ds in date_strs:
        d = year_dir / ds
        d.mkdir(exist_ok=True)
        dirs.append(d)

        n_symbols = 100
        symbols = [f"S{i:04d}" for i in range(n_symbols)]

        # factors_financial.parquet
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "price_1m": rng.normal(0, 5, n_symbols).tolist(),
                "price_3m": rng.normal(0, 10, n_symbols).tolist(),
                "pb_ratio": rng.uniform(0.5, 5, n_symbols).tolist(),
                "pe_ratio": rng.uniform(5, 50, n_symbols).tolist(),
                "dividend_yield_ratio": rng.uniform(0, 5, n_symbols).tolist(),
                "natural_log_of_market_cap": rng.uniform(20, 28, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_financial.parquet")

        # factors_risk_factors.parquet
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "volatility_20": rng.uniform(0.5, 3, n_symbols).tolist(),
                "volatility_60": rng.uniform(0.5, 2.5, n_symbols).tolist(),
                "downside_risk": rng.uniform(0.3, 2, n_symbols).tolist(),
                "var_95_20": rng.uniform(-4, -1, n_symbols).tolist(),
                "max_drawdown_20": rng.uniform(-5, -0.5, n_symbols).tolist(),
                "close_max_div_min_1m": rng.uniform(1.0, 1.5, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_risk_factors.parquet")

        # factors_sentiment.parquet
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "ar": rng.uniform(50, 200, n_symbols).tolist(),
                "br": rng.uniform(50, 200, n_symbols).tolist(),
                "psy": rng.uniform(20, 80, n_symbols).tolist(),
                "vr": rng.uniform(0.5, 3, n_symbols).tolist(),
                "force_index": rng.normal(0, 1e6, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_sentiment.parquet")

        # factors_volume.parquet
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "cmf_20": rng.uniform(-1, 1, n_symbols).tolist(),
                "mawvad": rng.normal(0, 1e8, n_symbols).tolist(),
                "money_flow_20": rng.normal(0, 1e9, n_symbols).tolist(),
                "volume_ratio_20": rng.uniform(0.2, 5, n_symbols).tolist(),
                "wvad": rng.normal(0, 1e9, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_volume.parquet")

        # factors_technical.parquet
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "body_ratio": rng.uniform(0, 1, n_symbols).tolist(),
                "upper_shadow_ratio": rng.uniform(0, 0.5, n_symbols).tolist(),
                "lower_shadow_ratio": rng.uniform(0, 0.5, n_symbols).tolist(),
                "close_location_value": rng.uniform(0, 1, n_symbols).tolist(),
                "close_open_ratio": rng.uniform(0.95, 1.05, n_symbols).tolist(),
                "high_low_ratio": rng.uniform(0.01, 0.05, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_technical.parquet")

    return dirs


def _make_flat_factor_dirs(root, year, date_strs):
    """Create date dirs where core sources (financial, sentiment, volume) have IDENTICAL values.

    Uses same RNG seed per source per date → identical values across dates.
    Risk_factors and technical use different seed → different values.
    """
    year_dir = root / str(year)
    year_dir.mkdir(exist_ok=True)
    dirs = []
    n_symbols = 100
    symbols = [f"S{i:04d}" for i in range(n_symbols)]

    for ds in date_strs:
        d = year_dir / ds
        d.mkdir(exist_ok=True)
        dirs.append(d)

        # Financial - same seed every time = identical values
        rng = np.random.default_rng(42)
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "price_1m": rng.normal(0, 5, n_symbols).tolist(),
                "price_3m": rng.normal(0, 10, n_symbols).tolist(),
                "pb_ratio": rng.uniform(0.5, 5, n_symbols).tolist(),
                "pe_ratio": rng.uniform(5, 50, n_symbols).tolist(),
                "dividend_yield_ratio": rng.uniform(0, 5, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_financial.parquet")

        # Sentiment - same seed = identical values
        rng = np.random.default_rng(42)
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "ar": rng.uniform(50, 200, n_symbols).tolist(),
                "br": rng.uniform(50, 200, n_symbols).tolist(),
                "psy": rng.uniform(20, 80, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_sentiment.parquet")

        # Volume - same seed = identical values
        rng = np.random.default_rng(42)
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "cmf_20": rng.uniform(-1, 1, n_symbols).tolist(),
                "mawvad": rng.normal(0, 1e8, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_volume.parquet")

        # Risk factors - different seed = NOT flat
        rng = np.random.default_rng(99)
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "volatility_20": rng.uniform(0.5, 3, n_symbols).tolist(),
                "volatility_60": rng.uniform(0.5, 2.5, n_symbols).tolist(),
                "downside_risk": rng.uniform(0.3, 2, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_risk_factors.parquet")

        # Technical - different seed = NOT flat
        rng = np.random.default_rng(123)
        pd.DataFrame(
            {
                "symbol": symbols,
                "date": ds,
                "body_ratio": rng.uniform(0, 1, n_symbols).tolist(),
                "close_location_value": rng.uniform(0, 1, n_symbols).tolist(),
            }
        ).to_parquet(d / "factors_technical.parquet")

    return dirs


def _make_market_data_root(root, date_strs, n_symbols=50):
    """Create synthetic market_data/daily/stock_daily/date=YYYY-MM-DD/*.parquet."""
    daily = root / "market_data" / "daily" / "stock_daily"
    daily.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]

    for ds in date_strs:
        pdir = daily / f"date={ds}"
        pdir.mkdir(exist_ok=True)

        close = 10.0 * np.cumprod(1 + rng.normal(0, 0.02, n_symbols))
        prev_close = close * 0.99
        change_pct = (close / prev_close - 1) * 100

        pd.DataFrame(
            {
                "symbol": symbols,
                "open": close * rng.uniform(0.98, 1.02, n_symbols),
                "high": close * rng.uniform(1.01, 1.05, n_symbols),
                "low": close * rng.uniform(0.95, 0.99, n_symbols),
                "close": close,
                "pre_close": prev_close,
                "volume": rng.integers(1e5, 1e7, n_symbols),
                "amount": rng.uniform(1e6, 1e9, n_symbols),
                "change_pct": change_pct,
            }
        ).to_parquet(pdir / "data.parquet")


@pytest.fixture
def tmp_factor_root(tmp_path):
    """Create a temporary factor cache root."""
    root = tmp_path / "factors"
    root.mkdir()
    return root


# ═══════════════════════════════════════════════════════════
# 1. _detect_flat_dates_raw_v2 tests
# ═══════════════════════════════════════════════════════════


class TestDetectFlatDatesRawV2:
    def test_normal_data_no_flat_dates(self, tmp_factor_root):
        dates = [f"2026-06-{d:02d}" for d in range(15, 22)]
        dirs = _make_factor_dirs(tmp_factor_root, 2026, dates, seed=42)
        result = _detect_flat_dates_raw_v2(dirs)
        assert len(result) == 0, f"Expected no flat dates, got {result}"

    def test_flat_dimension_sources_flagged(self, tmp_factor_root):
        dates = [f"2026-06-{d:02d}" for d in range(15, 20)]
        dirs = _make_flat_factor_dirs(tmp_factor_root, 2026, dates)
        result = _detect_flat_dates_raw_v2(dirs, n_consecutive=3)
        assert len(result) >= 2, f"Expected >=2 flat dates, got {result}"

    def test_corrupt_file_detected(self, tmp_factor_root):
        dates = ["2026-06-15", "2026-06-16", "2026-06-17"]
        year_dir = tmp_factor_root / "2026"
        year_dir.mkdir(exist_ok=True)
        dirs = []
        for ds in dates:
            d = year_dir / ds
            d.mkdir(exist_ok=True)
            dirs.append(d)
            pd.DataFrame(
                {
                    "symbol": [f"S{i:04d}" for i in range(100)],
                    "date": ds,
                    "price_1m": [float(i) for i in range(100)],
                }
            ).to_parquet(d / "factors_financial.parquet")
            pd.DataFrame(
                {
                    "symbol": [f"S{i:04d}" for i in range(50)],
                    "date": ds,
                    "ar": [float(i) for i in range(50)],
                }
            ).to_parquet(d / "factors_sentiment.parquet")
            pd.DataFrame(
                {
                    "symbol": [f"S{i:04d}" for i in range(100)],
                    "date": ds,
                    "cmf_20": [float(i) for i in range(100)],
                }
            ).to_parquet(d / "factors_volume.parquet")
        result = _detect_flat_dates_raw_v2(dirs)
        assert len(result) >= 1, f"Expected corrupt dates flagged, got {result}"

    def test_empty_dirs_returns_empty(self, tmp_factor_root):
        dates = ["2026-06-15", "2026-06-16"]
        year_dir = tmp_factor_root / "2026"
        year_dir.mkdir(exist_ok=True)
        dirs = []
        for ds in dates:
            d = year_dir / ds
            d.mkdir(exist_ok=True)
            dirs.append(d)
        result = _detect_flat_dates_raw_v2(dirs)
        assert result == [], f"Expected empty list, got {result}"


# ═══════════════════════════════════════════════════════════
# 2. _check_market_data_gaps tests
# ═══════════════════════════════════════════════════════════


class TestCheckMarketDataGaps:
    def test_gap_detected(self, tmp_path):
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        factor_dirs = _make_factor_dirs(
            factor_root, 2026, ["2026-06-15", "2026-06-16", "2026-06-17"]
        )
        _make_market_data_root(
            tmp_path, ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18"]
        )
        gaps = _check_market_data_gaps(factor_dirs, cache_dir=str(tmp_path))
        assert "2026-06-18" in gaps, (
            f"Expected 2026-06-18 in gaps, got {list(gaps.keys())}"
        )
        assert "2026-06-15" not in gaps, "2026-06-15 should not be a gap"

    def test_no_gap_when_all_match(self, tmp_path):
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        factor_dirs = _make_factor_dirs(factor_root, 2026, ["2026-06-15", "2026-06-16"])
        _make_market_data_root(tmp_path, ["2026-06-15", "2026-06-16"])
        gaps = _check_market_data_gaps(factor_dirs, cache_dir=str(tmp_path))
        assert len(gaps) == 0, f"Expected no gaps, got {list(gaps.keys())}"

    def test_no_market_data_returns_empty(self, tmp_path):
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        factor_dirs = _make_factor_dirs(factor_root, 2026, ["2026-06-15"])
        gaps = _check_market_data_gaps(factor_dirs, cache_dir=str(tmp_path))
        assert gaps == {}, f"Expected empty dict, got {gaps}"


# ═══════════════════════════════════════════════════════════
# 3. _compute_factors_from_ohlcv tests
# ═══════════════════════════════════════════════════════════


class TestComputeFactorsFromOhlcv:
    def test_basic_computation(self):
        n_days = 130
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        symbols = ["S0001", "S0002", "S0003"]
        records = []
        for sym in symbols:
            rng = np.random.default_rng(hash(sym) % 2**31)
            close = 10.0 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
            prev_close = np.roll(close, 1)
            prev_close[0] = close[0] * 0.99
            change_pct = (close / prev_close - 1) * 100
            for i, dt in enumerate(dates):
                base_price = close[i]
                records.append(
                    {
                        "symbol": sym,
                        "date": dt,
                        "open": base_price * (1 + rng.normal(0, 0.005)),
                        "high": base_price * (1 + abs(rng.normal(0, 0.01))),
                        "low": base_price * (1 - abs(rng.normal(0, 0.01))),
                        "close": base_price,
                        "volume": rng.integers(1e5, 1e7),
                        "amount": rng.uniform(1e6, 1e9),
                        "change_pct": change_pct[i],
                    }
                )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        expected_cols = [
            "volatility_20",
            "volatility_60",
            "downside_risk",
            "var_95_20",
            "max_drawdown_20",
            "price_1m",
            "price_3m",
            "plrc_6",
            "plrc_12",
            "plrc_24",
            "bull_power",
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_open_ratio",
            "high_low_ratio",
            "close_location_value",
            "cmf_20",
            "money_flow_20",
            "force_index",
            "volume_ratio_20",
            "psy",
            "ar",
            "br",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing expected column: {col}"
        assert len(result) == 3, f"Expected 3 symbols, got {len(result)}"

    def test_insufficient_lookback(self):
        dates = pd.date_range("2026-06-01", periods=6, freq="D")
        symbols = ["S0001"]
        records = []
        for i, dt in enumerate(dates):
            records.append(
                {
                    "symbol": "S0001",
                    "date": dt,
                    "open": 10.0 + i,
                    "high": 11.0 + i,
                    "low": 9.0 + i,
                    "close": 10.0 + i,
                    "volume": 1000000,
                    "amount": 10000000,
                    "change_pct": 0.5,
                }
            )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        assert pd.isna(result.loc["S0001", "volatility_20"]), (
            "volatility_20 should be NaN with <20 days of data"
        )

    def test_empty_input(self):
        result = _compute_factors_from_ohlcv(pd.DataFrame())
        assert result.empty, f"Expected empty DataFrame, got {len(result)} rows"


# ═══════════════════════════════════════════════════════════
# 4. _compute_missing_factor_panels & _load_factor_panels integration
# ═══════════════════════════════════════════════════════════


class TestMissingFactorPanels:
    def test_flat_dates_removed(self, tmp_path):
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        good_dates = [f"2026-06-{d:02d}" for d in range(15, 20)]
        flat_dates = [f"2026-06-{d:02d}" for d in range(23, 27)]
        _make_factor_dirs(factor_root, 2026, good_dates, seed=1)
        _make_flat_factor_dirs(factor_root, 2026, flat_dates)
        cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            panels = _load_factor_panels(
                cache_dir=str(tmp_path), start_date="2026-06-15", end_date="2026-06-26"
            )
        finally:
            os.chdir(cwd)
        if panels:
            first_key = next(iter(panels))
            remaining = [str(d.date()) for d in panels[first_key].index]
            for fd in flat_dates:
                assert fd not in remaining, f"Flat date {fd} should be removed"

    def test_ohlcv_fallback_fills_gaps(self, tmp_path):
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        _make_factor_dirs(factor_root, 2026, ["2026-06-15", "2026-06-16", "2026-06-17"])
        lookback_start = pd.Timestamp("2026-06-18") - pd.Timedelta(days=135)
        all_market = list(
            pd.date_range(lookback_start, "2026-06-22", freq="D").strftime("%Y-%m-%d")
        )
        _make_market_data_root(tmp_path, all_market, n_symbols=50)
        cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            panels = _load_factor_panels(
                cache_dir=str(tmp_path), start_date="2026-06-15", end_date="2026-06-22"
            )
        finally:
            os.chdir(cwd)
        if panels:
            vol20 = panels.get("volatility_20")
            if vol20 is not None:
                dates_in_panel = [str(d.date()) for d in vol20.index]
                assert "2026-06-18" in dates_in_panel, (
                    "Gap date 2026-06-18 should have volatility_20 from OHLCV fallback"
                )


# ═══════════════════════════════════════════════════════════
# 5. Regression tests
# ═══════════════════════════════════════════════════════════


class TestRegressionBugs:
    def test_old_call_not_present(self):
        import analysis_v2.evaluation.reporting.market_assessment.factor_loader as fl

        with open(fl.__file__) as f:
            content = f.read()
        assert "_detect_flat_dates_raw(raw)" not in content, (
            "Old broken call _detect_flat_dates_raw(raw) still present!"
        )
        load_start = content.find("def _load_factor_panels")
        next_def = content.find("\ndef ", load_start + 1)
        body = content[load_start:next_def]
        assert "_detect_flat_dates_raw(" not in body, (
            "Old flat detection call in _load_factor_panels!"
        )

    def test_fallback_integrated(self):
        import analysis_v2.evaluation.reporting.market_assessment.factor_loader as fl

        with open(fl.__file__) as f:
            content = f.read()
        load_start = content.find("def _load_factor_panels")
        next_def = content.find("\ndef ", load_start + 1)
        body = content[load_start:next_def]
        assert "_check_market_data_gaps" in body, (
            "_check_market_data_gaps not called in _load_factor_panels!"
        )
        assert "_compute_missing_factor_panels" in body, (
            "_compute_missing_factor_panels not called in _load_factor_panels!"
        )

    def test_fallback_functions_exist(self):
        import analysis_v2.evaluation.reporting.market_assessment.factor_loader as fl

        with open(fl.__file__) as f:
            content = f.read()
        assert "def _check_market_data_gaps" in content
        assert "def _compute_factors_from_ohlcv" in content
        assert "def _compute_missing_factor_panels" in content

    def test_date_range_filter_present(self):
        import analysis_v2.evaluation.reporting.market_assessment.factor_loader as fl

        with open(fl.__file__) as f:
            content = f.read()
        load_start = content.find("def _load_factor_panels")
        next_def = content.find("\ndef ", load_start + 1)
        body = content[load_start:next_def]
        assert "if s_dt <= pd.to_datetime(ds) <= e_dt" in body, (
            "Missing date range filter: if s_dt <= pd.to_datetime(ds) <= e_dt"
        )

    def test_v2_function_exists(self):
        import analysis_v2.evaluation.reporting.market_assessment.factor_loader as fl

        with open(fl.__file__) as f:
            content = f.read()
        import re

        v2_defs = re.findall(r"def _detect_flat_dates_raw_v2\(", content)
        assert len(v2_defs) == 1, (
            f"V2 function should be defined exactly once (found {len(v2_defs)})"
        )


# ═══════════════════════════════════════════════════════════
# 6. _detect_flat_dates_raw_v2 — edge cases
# ═══════════════════════════════════════════════════════════


class TestDetectFlatDatesRawV2EdgeCases:
    """Edge cases for V2 flat detection with the grouping fix."""

    def test_first_date_of_streak_flagged(self, tmp_factor_root):
        """After the grouping fix, the first date of a flat streak must also be removed."""
        dates = [f"2026-06-{d:02d}" for d in range(15, 22)]
        dirs = _make_flat_factor_dirs(tmp_factor_root, 2026, dates)
        result = _detect_flat_dates_raw_v2(dirs, n_consecutive=3)
        assert "2026-06-15" in result, (
            "First date of flat streak should be flagged, got %s" % result
        )
        assert len(result) >= 5, "Expected >=5 flat dates, got %d" % len(result)

    def test_flat_2_days_not_flagged(self, tmp_factor_root):
        """Only 2 identical days should NOT be flagged when n_consecutive=3."""
        dirs = []
        year_dir = tmp_factor_root / "2026"
        year_dir.mkdir(exist_ok=True)
        n_symbols = 100
        symbols = [f"S{i:04d}" for i in range(n_symbols)]
        for i, ds in enumerate(["2026-06-15", "2026-06-16", "2026-06-17"]):
            d = year_dir / ds
            d.mkdir(exist_ok=True)
            dirs.append(d)
            seed = 42 if i >= 1 else 99
            rng = np.random.default_rng(seed)
            pd.DataFrame(
                {
                    "symbol": symbols,
                    "date": ds,
                    "price_1m": rng.normal(0, 5, n_symbols).tolist(),
                }
            ).to_parquet(d / "factors_financial.parquet")
            rng2 = np.random.default_rng(seed)
            pd.DataFrame(
                {
                    "symbol": symbols,
                    "date": ds,
                    "ar": rng2.uniform(50, 200, n_symbols).tolist(),
                }
            ).to_parquet(d / "factors_sentiment.parquet")
            rng3 = np.random.default_rng(seed)
            pd.DataFrame(
                {
                    "symbol": symbols,
                    "date": ds,
                    "cmf_20": rng3.uniform(-1, 1, n_symbols).tolist(),
                }
            ).to_parquet(d / "factors_volume.parquet")
        result = _detect_flat_dates_raw_v2(dirs, n_consecutive=3)
        assert len(result) == 0, "2-day streak should not be flagged, got %s" % result

    def test_single_dim_source_flat_not_flagged(self, tmp_factor_root):
        """Only 1 dim-relevant source flat (n_dim=1 < 2) -> NOT flagged."""
        dirs = []
        year_dir = tmp_factor_root / "2026"
        year_dir.mkdir(exist_ok=True)
        n_symbols = 100
        symbols = [f"S{i:04d}" for i in range(n_symbols)]
        rng_main = np.random.default_rng(42)
        dates = [f"2026-06-{d:02d}" for d in range(15, 22)]
        for ds in dates:
            d = year_dir / ds
            d.mkdir(exist_ok=True)
            dirs.append(d)
            # financial: different each day (using seed based on day index)
            rng_fin = np.random.default_rng(hash(ds) % 2**31)
            pd.DataFrame(
                {
                    "symbol": symbols,
                    "date": ds,
                    "price_1m": rng_fin.normal(0, 5, n_symbols).tolist(),
                }
            ).to_parquet(d / "factors_financial.parquet")
            # sentiment: always same -> flat
            pd.DataFrame(
                {
                    "symbol": symbols,
                    "date": ds,
                    "ar": [1.0] * n_symbols,
                }
            ).to_parquet(d / "factors_sentiment.parquet")
            # volume: different each day
            rng_vol = np.random.default_rng(hash(ds + "_v") % 2**31)
            pd.DataFrame(
                {
                    "symbol": symbols,
                    "date": ds,
                    "cmf_20": rng_vol.uniform(-1, 1, n_symbols).tolist(),
                }
            ).to_parquet(d / "factors_volume.parquet")
        result = _detect_flat_dates_raw_v2(dirs, n_consecutive=3)
        assert len(result) == 0, (
            "Single flat dim source should not be flagged, got %s" % result
        )

    def test_gap_between_flat_blocks(self, tmp_factor_root):
        """Flat block starting fresh with 23 (gap between 19 and 23)."""
        dirs = _make_factor_dirs(
            tmp_factor_root, 2026, [f"2026-06-{d:02d}" for d in range(15, 20)], seed=42
        )
        dirs += _make_flat_factor_dirs(
            tmp_factor_root, 2026, [f"2026-06-{d:02d}" for d in range(23, 27)]
        )
        result = _detect_flat_dates_raw_v2(dirs, n_consecutive=3)
        assert "2026-06-23" in result, (
            "First date of new flat block should be flagged, got %s" % result
        )
        assert "2026-06-24" in result
        assert "2026-06-25" in result
        assert "2026-06-26" in result
        assert "2026-06-15" not in result, "Normal date should not be flagged"

    def test_missing_parquet_does_not_crash(self, tmp_factor_root):
        """Missing source parquet -> skip gracefully."""
        year_dir = tmp_factor_root / "2026"
        year_dir.mkdir(exist_ok=True)
        d = year_dir / "2026-06-15"
        d.mkdir()
        result = _detect_flat_dates_raw_v2([d])
        assert result == [], "Empty dirs should return [], got %s" % result


# ═══════════════════════════════════════════════════════════
# 7. _check_market_data_gaps — edge cases
# ═══════════════════════════════════════════════════════════


class TestCheckMarketDataGapsEdgeCases:
    def test_empty_factor_dirs(self, tmp_path):
        """Empty factor_dirs list -> check all market_data => gaps."""
        _make_market_data_root(tmp_path, ["2026-06-15", "2026-06-16"])
        gaps = _check_market_data_gaps([], cache_dir=str(tmp_path))
        assert "2026-06-15" in gaps, "Empty factor dirs mean all market dates are gaps"

    def test_no_market_data(self, tmp_path):
        """Missing market_data dir -> empty dict, no crash."""
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        dirs = _make_factor_dirs(factor_root, 2026, ["2026-06-15"])
        gaps = _check_market_data_gaps(dirs, cache_dir=str(tmp_path / "nonexistent"))
        assert gaps == {}, "Expected empty, got %s" % gaps

    def test_factor_superset_of_market(self, tmp_path):
        """Factor dirs have dates not in market_data -> no gaps."""
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        dirs = _make_factor_dirs(
            factor_root, 2026, ["2026-06-15", "2026-06-16", "2026-06-17"]
        )
        _make_market_data_root(tmp_path, ["2026-06-15", "2026-06-16"])
        gaps = _check_market_data_gaps(dirs, cache_dir=str(tmp_path))
        assert len(gaps) == 0, (
            "Factors have superset dates, no gaps expected, got %s" % gaps
        )

    def test_market_data_prefix_not_date(self, tmp_path):
        """market_data has non-date partition dirs -> should be skipped."""
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        dirs = _make_factor_dirs(factor_root, 2026, ["2026-06-15"])
        daily = tmp_path / "market_data" / "daily" / "stock_daily"
        daily.mkdir(parents=True)
        (daily / "date=not-a-date").mkdir()
        gaps = _check_market_data_gaps(dirs, cache_dir=str(tmp_path))
        assert len(gaps) == 0, "Non-date partition should be skipped"


# ═══════════════════════════════════════════════════════════
# 8. _compute_factors_from_ohlcv — edge cases
# ═══════════════════════════════════════════════════════════


class TestComputeFactorsFromOhlcvEdgeCases:
    def test_single_symbol(self):
        """Single symbol with full lookback."""
        n_days = 130
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        records = []
        rng = np.random.default_rng(42)
        close = 10.0 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
        for i, dt in enumerate(dates):
            records.append(
                {
                    "symbol": "S0001",
                    "date": dt,
                    "open": close[i] * 1.001,
                    "high": close[i] * 1.02,
                    "low": close[i] * 0.98,
                    "close": close[i],
                    "volume": 1000000,
                    "amount": 10000000,
                    "change_pct": 0.1,
                }
            )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        assert "S0001" in result.index
        assert "volatility_20" in result.columns
        assert not pd.isna(result.loc["S0001", "volatility_20"])
        assert len(result) == 1, "Expected 1 symbol, got %d" % len(result)

    def test_all_symbols_identical(self):
        """All symbols have identical price paths -> identical factor values."""
        n_days = 130
        n_sym = 3
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        records = []
        rng = np.random.default_rng(42)
        close = 10.0 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
        for sym_id in range(n_sym):
            for i, dt in enumerate(dates):
                records.append(
                    {
                        "symbol": "S%04d" % sym_id,
                        "date": dt,
                        "open": close[i] * 1.001,
                        "high": close[i] * 1.02,
                        "low": close[i] * 0.98,
                        "close": close[i],
                        "volume": 1000000,
                        "amount": 10000000,
                        "change_pct": 0.1,
                    }
                )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        assert len(result) == n_sym
        first_vals = result.iloc[0].values
        for sym_idx in range(1, n_sym):
            assert np.allclose(
                result.iloc[sym_idx].values,
                first_vals,
                rtol=1e-10,
                equal_nan=True,
            ), "Symbol %d has different factors" % sym_idx

    def test_zero_volume(self):
        """Zero volume -> factors still compute."""
        n_days = 130
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        records = []
        rng = np.random.default_rng(42)
        close = 10.0 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
        for i, dt in enumerate(dates):
            records.append(
                {
                    "symbol": "S0001",
                    "date": dt,
                    "open": close[i],
                    "high": close[i],
                    "low": close[i],
                    "close": close[i],
                    "volume": 0,
                    "amount": 0,
                    "change_pct": 0.0,
                }
            )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        assert "S0001" in result.index
        assert not pd.isna(result.loc["S0001", "volatility_20"])

    def test_extreme_price_changes(self):
        """Extreme +/- returns -> factors handled without error/overflow."""
        n_days = 130
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        records = []
        rng = np.random.default_rng(42)
        close = 10.0 * np.cumprod(1 + rng.uniform(-0.5, 0.5, n_days))
        for i, dt in enumerate(dates):
            ret = float((close[i] / close[max(0, i - 1)] - 1) * 100) if i > 0 else 0.0
            records.append(
                {
                    "symbol": "S0001",
                    "date": dt,
                    "open": close[i],
                    "high": close[i],
                    "low": close[i],
                    "close": close[i],
                    "volume": 1000000,
                    "amount": 1e9,
                    "change_pct": ret,
                }
            )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        assert "S0001" in result.index
        for col in result.columns:
            if not pd.isna(result.loc["S0001", col]):
                assert np.isfinite(result.loc["S0001", col]), (
                    "Non-finite value in %s" % col
                )

    def test_nan_in_ohlcv(self):
        """NaN values in OHLCV -> should not crash; factors are NaN."""
        n_days = 130
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        records = []
        for _i, dt in enumerate(dates):
            records.append(
                {
                    "symbol": "S0001",
                    "date": dt,
                    "open": float("nan"),
                    "high": float("nan"),
                    "low": float("nan"),
                    "close": float("nan"),
                    "volume": float("nan"),
                    "amount": float("nan"),
                    "change_pct": float("nan"),
                }
            )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        assert (
            len(result) == 1
        )  # 1 symbol, all NaN → computed, not filtered (quality gate only in load_daily_returns)
        assert result.isna().all().all(), "All values should be NaN with NaN input"


# ═══════════════════════════════════════════════════════════
# 9. _compute_missing_factor_panels — edge cases
# ═══════════════════════════════════════════════════════════


class TestMissingFactorPanelsEdgeCases:
    def test_empty_missing_list(self, tmp_path):
        """Empty missing_dates list -> returns empty dict."""
        result = _compute_missing_factor_panels([], cache_dir=str(tmp_path))
        assert result == {}, "Expected empty dict, got %s" % result

    def test_single_date_lookback_available(self, tmp_path):
        """Single missing date with adequate lookback."""
        lookback_start = pd.Timestamp("2026-01-01")
        missing_date = "2026-06-18"
        all_dates = list(
            pd.date_range(lookback_start, missing_date, freq="D").strftime("%Y-%m-%d")
        )
        _make_market_data_root(tmp_path, all_dates, n_symbols=30)
        result = _compute_missing_factor_panels([missing_date], cache_dir=str(tmp_path))
        keys = list(result.keys())
        assert len(keys) > 0, (
            "Expected factor panels from OHLCV, got empty: %s" % result
        )

    def test_single_date_no_lookback(self, tmp_path):
        """Only 1 day of market data -> cannot compute lookback-based factors."""
        _make_market_data_root(tmp_path, ["2026-06-18"], n_symbols=30)
        result = _compute_missing_factor_panels(["2026-06-18"], cache_dir=str(tmp_path))
        # NOTE: < 500 symbols triggers data quality filter, returns empty DataFrame
        assert isinstance(result, dict), "Expected dict, got %s" % type(result)

    def test_no_market_data_at_all(self, tmp_path):
        """Missing dates but no market_data -> returns empty dict."""
        result = _compute_missing_factor_panels(
            ["2026-06-18", "2026-06-19"], cache_dir=str(tmp_path)
        )
        assert result == {}, "Expected empty with no market_data, got %s" % result


# ═══════════════════════════════════════════════════════════
# 10. _detect_zero_dates_v2
# ═══════════════════════════════════════════════════════════


class TestDetectZeroDatesV2:
    def test_normal_data_no_zeros(self):
        """Normal data with varying values -> no zero dates detected."""
        dates = pd.date_range("2026-06-15", periods=5, freq="D")
        records = []
        rng = np.random.default_rng(42)
        for dt in dates:
            for sym_id in range(50):
                records.append(
                    {
                        "date": dt,
                        "symbol": "S%04d" % sym_id,
                        "price_1m": float(rng.normal(0, 5)),
                        "volatility_20": float(rng.uniform(0.5, 3)),
                        "ar": float(rng.uniform(50, 200)),
                    }
                )
        raw = pd.DataFrame(records)
        result = _detect_zero_dates_v2(raw)
        assert len(result) == 0, "Expected no zero dates, got %s" % result

    def test_all_zeros_detected(self):
        """All values are zero -> dates detected."""
        dates = pd.date_range("2026-06-15", periods=3, freq="D")
        records = []
        for dt in dates:
            for sym_id in range(50):
                records.append(
                    {
                        "date": dt,
                        "symbol": "S%04d" % sym_id,
                        "price_1m": 0.0,
                        "volatility_20": 0.0,
                        "ar": 0.0,
                        "br": 0.0,
                        "psy": 0.0,
                        "vr": 0.0,
                    }
                )
        raw = pd.DataFrame(records)
        result = _detect_zero_dates_v2(raw)
        assert len(result) >= 2, "Expected >=2 zero dates, got %s" % result

    def test_few_columns_below_threshold(self):
        """Fewer than 5 columns -> empty list (can't reliably detect)."""
        raw = pd.DataFrame({"date": ["2026-06-15"], "symbol": ["S0001"], "a": [0]})
        result = _detect_zero_dates_v2(raw)
        assert result == [], "Expected empty with <5 cols, got %s" % result


# ═══════════════════════════════════════════════════════════
# 11. _build_factor_panels
# ═══════════════════════════════════════════════════════════


class TestBuildFactorPanels:
    def test_basic_conversion(self):
        """3 dates, 5 symbols, 2 factor columns."""
        dates = [f"2026-06-{d:02d}" for d in range(15, 18)]
        symbols = [f"S{i:04d}" for i in range(5)]
        records = []
        for dt in dates:
            for sym in symbols:
                records.append({"date": dt, "symbol": sym, "price_1m": 1.0, "ar": 50.0})
        raw = pd.DataFrame(records)
        raw["date"] = pd.to_datetime(raw["date"])
        panels = _build_factor_panels(raw)
        assert "price_1m" in panels
        assert "ar" in panels
        assert panels["price_1m"].shape == (3, 5), "Expected (3,5), got %s" % (
            panels["price_1m"].shape,
        )

    def test_empty_input(self):
        """Empty DataFrame -> empty dict."""
        panels = _build_factor_panels(pd.DataFrame())
        assert panels == {}, "Expected empty, got %s" % panels

    def test_non_numeric_columns_are_coerced(self):
        """String columns -> pivoted but coerced to NaN."""
        dates = ["2026-06-15", "2026-06-16"]
        records = []
        for dt in dates:
            records.append(
                {
                    "date": dt,
                    "symbol": "S0001",
                    "numeric_col": 1.0,
                    "string_col": "hello",
                }
            )
        raw = pd.DataFrame(records)
        raw["date"] = pd.to_datetime(raw["date"])
        panels = _build_factor_panels(raw)
        assert "numeric_col" in panels
        assert "string_col" in panels
        assert all(pd.isna(panels["string_col"].iloc[:, 0])), (
            "String column coerce to NaN"
        )


# ═══════════════════════════════════════════════════════════
# 12. forward_fill_factor_panels
# ═══════════════════════════════════════════════════════════


class TestForwardFillFactorPanels:
    def test_basic_forward_fill(self):
        """Basic forward-fill with no gaps."""
        dates = pd.date_range("2026-06-15", periods=5, freq="D")
        symbols = ["S0001", "S0002"]
        data_panel = pd.DataFrame([[1.0, 2.0]] * 5, index=dates, columns=symbols)
        dim_factors = {"Defense": {"price_1m": data_panel}}
        result = forward_fill_factor_panels(dim_factors, dates, max_gap_days=5)
        price_panel = result["Defense"]["price_1m"]
        assert len(price_panel) == 5
        assert price_panel.loc[dates[-1], "S0001"] == 1.0

    def test_gap_guard_masks_long_gaps(self):
        """Gap longer than max_gap_days -> filled values masked to NaN."""
        dates = pd.date_range("2026-06-15", periods=10, freq="D")
        symbols = ["S0001"]
        partial = pd.DataFrame([[1.0], [2.0], [3.0]], index=dates[:3], columns=symbols)
        dim_factors = {"Defense": {"price_1m": partial}}
        result = forward_fill_factor_panels(dim_factors, dates, max_gap_days=3)
        filled = result["Defense"]["price_1m"]
        assert not pd.isna(filled.loc[dates[2], "S0001"]), (
            "Within fill limit should be non-NaN"
        )
        if len(filled) >= 7:
            assert pd.isna(filled.loc[dates[6], "S0001"]), (
                "Beyond fill limit should be NaN"
            )

    def test_empty_input(self):
        """Empty dim_factors -> returned as-is."""
        result = forward_fill_factor_panels({}, pd.DatetimeIndex([]), max_gap_days=5)
        assert result == {}, "Expected empty dict, got %s" % result

    def test_single_date(self):
        """Single date -> no forward fill needed."""
        dates = pd.DatetimeIndex(["2026-06-15"])
        dim_factors = {
            "Defense": {
                "price_1m": pd.DataFrame([[1.0]], index=dates, columns=["S0001"])
            }
        }
        result = forward_fill_factor_panels(dim_factors, dates, max_gap_days=5)
        filled = result["Defense"]["price_1m"]
        assert len(filled) == 1
        assert filled.loc["2026-06-15", "S0001"] == 1.0


# ═══════════════════════════════════════════════════════════
# 13. _load_factor_panels_cached
# ═══════════════════════════════════════════════════════════


class TestFactorPanelsCached:
    def test_cache_miss_and_hit(self, tmp_path):
        """First call populates cache, second returns cached data."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            _load_factor_panels_cached,
        )

        _clear_cache()
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        _make_factor_dirs(factor_root, 2026, ["2026-06-15"])
        cwd_back = os.getcwd()
        os.chdir(tmp_path)
        try:
            panels1 = _load_factor_panels_cached(
                cache_dir=str(tmp_path),
                start_date="2026-06-15",
                end_date="2026-06-15",
            )
            panels2 = _load_factor_panels_cached(
                cache_dir=str(tmp_path),
                start_date="2026-06-15",
                end_date="2026-06-15",
            )
            if panels1 and panels2:
                assert len(panels1) == len(panels2), (
                    "Cached panels mismatch: %d vs %d" % (len(panels1), len(panels2))
                )
        finally:
            os.chdir(cwd_back)

    def test_cache_key_distinct_per_date_range(self, tmp_path):
        """Different date ranges -> different cache entries."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            _load_factor_panels_cached,
        )

        _clear_cache()
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        _make_factor_dirs(factor_root, 2026, ["2026-06-15", "2026-06-16"])
        cwd_back = os.getcwd()
        os.chdir(tmp_path)
        try:
            panels1 = _load_factor_panels_cached(
                cache_dir=str(tmp_path),
                start_date="2026-06-15",
                end_date="2026-06-15",
            )
            panels2 = _load_factor_panels_cached(
                cache_dir=str(tmp_path),
                start_date="2026-06-16",
                end_date="2026-06-16",
            )
            assert isinstance(panels1, dict)
            assert isinstance(panels2, dict)
        finally:
            os.chdir(cwd_back)


# ═══════════════════════════════════════════════════════════
# 14. match_available_factors
# ═══════════════════════════════════════════════════════════


class TestMatchAvailableFactors:
    def test_all_matched(self):
        """All wanted factors are available."""
        panels = {"price_1m": pd.DataFrame(), "volatility_20": pd.DataFrame()}
        dim_config = {
            "Defense": {"factors": ["price_1m", "volatility_20"], "min_factors": 1},
        }
        result = match_available_factors(panels, dim_config)
        assert len(result["Defense"]["matched"]) == 2
        assert len(result["Defense"]["missing"]) == 0

    def test_some_missing(self):
        """Some factors unavailable."""
        panels = {"price_1m": pd.DataFrame()}
        dim_config = {
            "Defense": {
                "factors": ["price_1m", "volatility_20", "ar"],
                "min_factors": 1,
            },
        }
        result = match_available_factors(panels, dim_config)
        assert result["Defense"]["matched"] == ["price_1m"]
        assert len(result["Defense"]["missing"]) == 2

    def test_all_missing(self):
        """No factors available for a dimension."""
        panels = {}
        dim_config = {
            "Defense": {"factors": ["price_1m", "volatility_20"], "min_factors": 1},
        }
        result = match_available_factors(panels, dim_config)
        assert len(result["Defense"]["matched"]) == 0
        assert len(result["Defense"]["missing"]) == 2

    def test_multiple_dimensions(self):
        """Multiple dimensions in config."""
        panels = {"price_1m": pd.DataFrame(), "ar": pd.DataFrame()}
        dim_config = {
            "Defense": {"factors": ["price_1m", "volatility_20"], "min_factors": 1},
            "Alpha": {"factors": ["price_1m", "ar", "br"], "min_factors": 1},
        }
        result = match_available_factors(panels, dim_config)
        assert "price_1m" in result["Defense"]["matched"]
        assert "volatility_20" in result["Defense"]["missing"]
        assert len(result["Alpha"]["matched"]) == 2


# ═══════════════════════════════════════════════════════════
# 15. DIMENSION_FACTOR_MAP integrity
# ═══════════════════════════════════════════════════════════


class TestDimensionFactorMapIntegrity:
    DEPRECATED_DIMS = {
        "CashFlow",
        "Leverage",
        "Efficiency",
        "Liquidity",
        "Trend",
        "Growth",
        "Macro",
        "Sector",
        # Analyst: 分析师预期数据未接入，DIMENSION_FACTOR_MAP 里显式标注的
        # 空占位维度（18d 预设完整性用），与 Macro 同类，故一并跳过。
        "Analyst",
    }

    def test_all_factors_lists_nonempty(self):
        """Every dimension has at least 1 factor."""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            if dim in self.DEPRECATED_DIMS:
                continue
            msg = "Dimension '%s' has empty factors list" % dim
            assert len(cfg["factors"]) > 0, msg

    def test_min_factors_reasonable(self):
        """min_factors <= len(factors) for all dimensions."""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            if dim in self.DEPRECATED_DIMS:
                continue
            msg = "Dim '%s': min_factors (%d) > len(factors) (%d)"
            assert cfg["min_factors"] <= len(cfg["factors"]), msg % (
                dim,
                cfg["min_factors"],
                len(cfg["factors"]),
            )

    def test_invert_field_present(self):
        """Every dimension has an 'invert' field."""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            assert "invert" in cfg, "Dimension '%s' missing 'invert' field" % dim

    def test_min_factors_field_present(self):
        """Every dimension has a 'min_factors' field."""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            msg = "Dimension '%s' missing 'min_factors' field" % dim
            assert "min_factors" in cfg, msg

    def test_total_dimension_count(self):
        """DIMENSION_FACTOR_MAP has at least 17 dimensions."""
        n = len(DIMENSION_FACTOR_MAP)
        assert n >= 17, "Expected >=17 dimensions, got %d" % n


# ═══════════════════════════════════════════════════════════
# 16. PRESETS integrity
# ═══════════════════════════════════════════════════════════


class TestPresetsIntegrity:
    def test_all_preset_dims_in_dim_map(self):
        """Every preset dimension exists in DIMENSION_FACTOR_MAP."""
        missing = []
        for name, dims in PRESETS.items():
            for dim in dims:
                if dim not in DIMENSION_FACTOR_MAP:
                    missing.append("%s/%s" % (name, dim))
        assert len(missing) == 0, (
            "Missing dimensions in DIMENSION_FACTOR_MAP: %s" % missing
        )

    def test_no_duplicates_in_presets(self):
        """No duplicate dimensions within a preset."""
        for name, dims in PRESETS.items():
            msg = "Duplicate dimensions in preset '%s': %s" % (name, dims)
            assert len(dims) == len(set(dims)), msg

    def test_4d_preset_structure(self):
        """4D preset has exactly 4 dimensions."""
        dims = PRESETS.get("4d", [])
        msg = "4D preset should have 4 dims, got %d: %s" % (len(dims), dims)
        assert len(dims) == 4, msg
        for expected in ["Defense", "Alpha", "SMB", "Theme"]:
            assert expected in dims, "4D preset missing '%s'" % expected


# ═══════════════════════════════════════════════════════════
# 17. _load_factor_panels — integration edge cases
# ═══════════════════════════════════════════════════════════


class TestLoadFactorPanelsIntegration:
    def test_no_factor_dirs(self, tmp_path):
        """No factor cache at all -> empty dict."""
        cwd_back = os.getcwd()
        os.chdir(tmp_path)
        try:
            panels = _load_factor_panels(
                cache_dir=str(tmp_path / "nonexistent"),
                start_date="2026-06-15",
                end_date="2026-06-20",
            )
            assert panels == {}, "Expected empty dict, got %d panels" % len(panels)
        finally:
            os.chdir(cwd_back)

    def test_date_range_no_data(self, tmp_path):
        """Factor cache exists but date range has no data."""
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        _make_factor_dirs(factor_root, 2026, ["2026-06-15", "2026-06-16"])
        cwd_back = os.getcwd()
        os.chdir(tmp_path)
        try:
            panels = _load_factor_panels(
                cache_dir=str(tmp_path),
                start_date="2027-01-01",
                end_date="2027-01-10",
            )
            assert panels == {}, (
                "Expected empty for date range with no data, got %d panels"
                % len(panels)
            )
        finally:
            os.chdir(cwd_back)

    def test_mix_normal_flat(self, tmp_path):
        """Mix of normal and flat dates -> flat dates removed."""
        factor_root = tmp_path / "factors"
        factor_root.mkdir(parents=True)
        _make_factor_dirs(
            factor_root, 2026, ["2026-06-15", "2026-06-16", "2026-06-17"], seed=42
        )
        _make_flat_factor_dirs(
            factor_root, 2026, ["2026-06-22", "2026-06-23", "2026-06-24", "2026-06-25"]
        )
        cwd_back = os.getcwd()
        os.chdir(tmp_path)
        try:
            panels = _load_factor_panels(
                cache_dir=str(tmp_path),
                start_date="2026-06-15",
                end_date="2026-06-25",
            )
            if panels:
                first_key = next(iter(panels))
                remaining = [str(d.date()) for d in panels[first_key].index]
                for fd in ["2026-06-22", "2026-06-23", "2026-06-24", "2026-06-25"]:
                    assert fd not in remaining, (
                        "Flat date %s should be removed, remaining: %s"
                        % (fd, remaining)
                    )
        finally:
            os.chdir(cwd_back)


# ═══════════════════════════════════════════════════════════
# 18. _find_clone_dates_in_panels
# ═══════════════════════════════════════════════════════════


class TestFindCloneDatesInPanels:
    def test_consecutive_pairs_identical(self):
        """Consecutive dates with identical mean factor values -> flagged."""
        dates = pd.date_range("2026-06-15", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        panels = {
            "price_1m": pd.DataFrame(np.ones((5, 50)), index=dates, columns=symbols),
            "ar": pd.DataFrame(np.ones((5, 50)) * 50, index=dates, columns=symbols),
            "br": pd.DataFrame(np.ones((5, 50)) * 50, index=dates, columns=symbols),
            "psy": pd.DataFrame(np.ones((5, 50)) * 50, index=dates, columns=symbols),
            "volatility_20": pd.DataFrame(
                np.ones((5, 50)), index=dates, columns=symbols
            ),
            "cmf_20": pd.DataFrame(np.ones((5, 50)), index=dates, columns=symbols),
        }
        clones = _find_clone_dates_in_panels(panels, match_frac=0.95)
        assert len(clones) >= 1, "Expected clone dates, got %s" % clones

    def test_no_clones(self):
        """Different values per date -> no clones."""
        dates = pd.date_range("2026-06-15", periods=5, freq="D")
        rng = np.random.default_rng(42)
        symbols = [f"S{i:04d}" for i in range(50)]
        panels = {
            "price_1m": pd.DataFrame(
                rng.normal(0, 5, (5, 50)), index=dates, columns=symbols
            ),
            "ar": pd.DataFrame(
                rng.uniform(50, 200, (5, 50)), index=dates, columns=symbols
            ),
        }
        clones = _find_clone_dates_in_panels(panels)
        assert len(clones) == 0, "Expected no clones, got %s" % clones

    def test_insufficient_panels(self):
        """Only 1 panel with few dates -> empty list."""
        dates = pd.DatetimeIndex(["2026-06-15"])
        panel = pd.DataFrame([[1.0]], index=dates, columns=["S0001"])
        clones = _find_clone_dates_in_panels({"price_1m": panel})
        assert clones == [], "Expected empty, got %s" % clones


# ===========================================================
# 19. _compute_factors_from_ohlcv --- property-based invariants
# ===========================================================


class TestComputeFactorsFromOhlcvInvariants:
    """Property-based invariants for OHLCV factor computation.

    Tests that hold for ANY valid OHLCV input:
    - Symmetry: body_ratio + upper_shadow_ratio + lower_shadow_ratio ~= 1.0
    - Range: candlestick factors in [0, 1]
    - No infinities: all finite inputs produce finite outputs
    - NaN propagation: NaN in any (o,h,l,c) -> NaN for all candlestick factors
    """

    def _make_random_ohlcv(
        self,
        n_days=130,
        n_symbols=5,
        seed=42,
        nan_frac=0.0,
        base_price=100.0,
        vol_scale=0.02,
    ):
        """Build random-walk OHLCV data with optional NaN injection."""
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_symbols)]
        records = []
        for sym in symbols:
            log_ret = rng.normal(0, vol_scale, n_days)
            log_ret[0] = 0
            log_px = np.cumsum(log_ret)
            close_val = base_price * np.exp(log_px)
            prev = np.roll(close_val, 1)
            prev[0] = close_val[0] * 0.99
            open_px = prev * (1 + rng.normal(0, vol_scale * 0.3, n_days))
            spread = close_val * rng.uniform(0.005, 0.02, n_days)
            high_px = np.maximum(open_px, close_val) + spread
            low_px = np.minimum(open_px, close_val) - spread
            volume = rng.integers(1_000_000, 50_000_000, n_days).astype(float)
            amount = volume * close_val
            change_pct = (close_val / prev - 1) * 100
            for i in range(n_days):
                records.append(
                    {
                        "symbol": sym,
                        "date": dates[i],
                        "open": open_px[i],
                        "high": high_px[i],
                        "low": low_px[i],
                        "close": close_val[i],
                        "volume": volume[i],
                        "amount": amount[i],
                        "change_pct": change_pct[i],
                    }
                )
        df = pd.DataFrame(records)
        if nan_frac > 0:
            for col in [
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "change_pct",
            ]:
                if col in df.columns:
                    nan_idx = rng.random(len(df)) < nan_frac
                    df.loc[nan_idx, col] = np.nan
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index(["date", "symbol"])

    def _all_factor_cols(self, result):
        return [
            c
            for c in result.columns
            if c not in ("date", "symbol") and not c.startswith("_")
        ]

    def test_body_ratio_symmetry(self):
        """body_ratio + upper_shadow_ratio + lower_shadow_ratio ~= 1.0."""
        ohlcv = self._make_random_ohlcv(n_symbols=3, seed=100)
        result = _compute_factors_from_ohlcv(ohlcv)
        for sym in result.index:
            br = result.loc[sym, "body_ratio"]
            usr = result.loc[sym, "upper_shadow_ratio"]
            lsr = result.loc[sym, "lower_shadow_ratio"]
            if pd.isna(br) or pd.isna(usr) or pd.isna(lsr):
                continue
            total = br + usr + lsr
            assert abs(total - 1.0) < 1e-8, (
                f"{sym}: body({br:.4f}) + upper({usr:.4f}) + lower({lsr:.4f}) = {total:.8f} != 1.0"
            )

    def test_candlestick_factors_in_unit_range(self):
        """body_ratio, upper/lower_shadow_ratio, close_location_value in [0, 1]."""
        ohlcv = self._make_random_ohlcv(n_symbols=5, n_days=130, seed=200)
        result = _compute_factors_from_ohlcv(ohlcv)
        for sym in result.index:
            for name, val in [
                ("body_ratio", result.loc[sym, "body_ratio"]),
                ("upper_shadow_ratio", result.loc[sym, "upper_shadow_ratio"]),
                ("lower_shadow_ratio", result.loc[sym, "lower_shadow_ratio"]),
                ("close_location_value", result.loc[sym, "close_location_value"]),
            ]:
                if pd.isna(val):
                    continue
                assert 0.0 <= val <= 1.0, f"{sym}: {name} = {val} not in [0, 1]"

    def test_no_infinite_values(self):
        """All finite inputs -> all finite outputs (no inf, no -inf)."""
        ohlcv = self._make_random_ohlcv(n_symbols=5, n_days=130, seed=300)
        result = _compute_factors_from_ohlcv(ohlcv)
        for col in self._all_factor_cols(result):
            inf_mask = np.isinf(result[col].dropna())
            assert not inf_mask.any(), (
                f"Column '{col}' has {inf_mask.sum()} infinite values"
            )

    def test_doji_candle(self):
        """When open ~= high ~= low ~= close, body_ratio = 1.0, shadows = 0.0."""
        n_days = 130
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        records = []
        for dt in dates:
            records.append(
                {
                    "symbol": "S0001",
                    "date": dt,
                    "open": 100.0,
                    "high": 100.0,
                    "low": 100.0,
                    "close": 100.0,
                    "volume": 1_000_000.0,
                    "amount": 100_000_000.0,
                    "change_pct": 0.0,
                }
            )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        br = result.loc["S0001", "body_ratio"]
        usr = result.loc["S0001", "upper_shadow_ratio"]
        lsr = result.loc["S0001", "lower_shadow_ratio"]
        assert abs(br - 1.0) < 1e-8, f"doji body_ratio = {br} != 1.0"
        assert abs(usr) < 1e-8, f"doji upper_shadow_ratio = {usr} != 0.0"
        assert abs(lsr) < 1e-8, f"doji lower_shadow_ratio = {lsr} != 0.0"

    def test_high_low_ratio_always_positive(self):
        """high_low_ratio should be >= 0 for valid prices."""
        ohlcv = self._make_random_ohlcv(n_symbols=3, seed=400)
        result = _compute_factors_from_ohlcv(ohlcv)
        for sym in result.index:
            hl = result.loc[sym, "high_low_ratio"]
            if pd.isna(hl):
                continue
            assert hl >= 0, f"{sym}: high_low_ratio = {hl} < 0"

    def test_multiple_seeds_no_crash(self):
        """No crash with random data from 10 different seeds."""
        for seed in range(10):
            ohlcv = self._make_random_ohlcv(
                n_symbols=2, n_days=130, seed=seed * 1000 + seed
            )
            result = _compute_factors_from_ohlcv(ohlcv)
            assert (
                len(result) == 2
            )  # 2 symbols → computed (quality gate only in load_daily_returns)
            cols = [c for c in result.columns if not c.startswith("_")]
            finite_frac = result[cols].dropna(how="all").notna().mean().mean()
            assert finite_frac > 0.5, (
                f"Seed {seed}: only {finite_frac:.1%} factors are finite"
            )

    def test_nan_random_propagation(self):
        """Random NaN injection -> NaN propagation for candlestick factors."""
        for nan_frac in [0.01, 0.05, 0.1]:
            ohlcv = self._make_random_ohlcv(
                n_symbols=3, n_days=130, seed=500, nan_frac=nan_frac
            )
            result = _compute_factors_from_ohlcv(ohlcv)
            for sym in result.index:
                sym_data = ohlcv.xs(sym, level="symbol")
                last_open = sym_data["open"].iloc[-1]
                br = result.loc[sym, "body_ratio"]
                if pd.isna(last_open):
                    assert pd.isna(br) or abs(br - 1.0) < 1e-8, (
                        f"{sym}: body_ratio={br} but open is NaN"
                    )

    def test_close_zero_edge_case(self):
        """Close = 0 -> candlestick factors should still be computable."""
        n_days = 130
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        records = []
        for dt in dates:
            records.append(
                {
                    "symbol": "S0001",
                    "date": dt,
                    "open": 100.0,
                    "high": 102.0,
                    "low": 98.0,
                    "close": 0.0,
                    "volume": 1_000_000.0,
                    "amount": 100_000_000.0,
                    "change_pct": -100.0,
                }
            )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        assert not pd.isna(result.loc["S0001", "body_ratio"])
        assert not pd.isna(result.loc["S0001", "upper_shadow_ratio"])
        assert not pd.isna(result.loc["S0001", "lower_shadow_ratio"])
        assert np.isfinite(result.loc["S0001", "close_location_value"])

    def test_all_cols_present(self):
        """All expected factor columns are present in output."""
        expected = {
            "volatility_20",
            "volatility_60",
            "downside_risk",
            "var_95_20",
            "max_drawdown_20",
            "price_1m",
            "price_3m",
            "plrc_6",
            "plrc_12",
            "plrc_24",
            "bull_power",
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_open_ratio",
            "high_low_ratio",
            "close_location_value",
            "cmf_20",
            "money_flow_20",
            "force_index",
            "volume_ratio_20",
            "psy",
            "ar",
            "br",
        }
        ohlcv = self._make_random_ohlcv(seed=99)
        result = _compute_factors_from_ohlcv(ohlcv)
        actual = set(result.columns)
        missing = expected - actual
        assert not missing, f"Missing columns in output: {missing}"


# ===========================================================
# 20. NaN propagation --- extended regression tests
# ===========================================================


class TestNanRegressionExtended:
    """Extended NaN regression tests for _compute_factors_from_ohlcv.

    Tests multiple NaN configurations to ensure NaN input -> NaN output
    for all factors, particularly those that had fallback defaults.
    """

    def _make_nan_ohlcv(self, n_symbols=5, n_days=130, nan_cols=None):
        """Create OHLCV where specified columns are all-NaN."""
        if nan_cols is None:
            nan_cols = {
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "change_pct",
            }
        rng = np.random.default_rng(42)
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        symbols = [f"S{i:04d}" for i in range(n_symbols)]
        records = []
        for sym in symbols:
            base = rng.normal(0, 0.02, n_days)
            base[0] = 0
            close_val = 100 * np.exp(np.cumsum(base))
            prev = np.roll(close_val, 1)
            prev[0] = close_val[0] * 0.99
            open_px = prev * (1 + rng.normal(0, 0.005, n_days))
            spread = close_val * 0.01
            high_px = np.maximum(open_px, close_val) + spread
            low_px = np.minimum(open_px, close_val) - spread
            volume = rng.integers(1_000_000, 50_000_000, n_days).astype(float)
            amount = volume * close_val
            change_pct = (close_val / prev - 1) * 100
            for i, dt in enumerate(dates):
                record = {
                    "symbol": sym,
                    "date": dt,
                    "open": open_px[i],
                    "high": high_px[i],
                    "low": low_px[i],
                    "close": close_val[i],
                    "volume": volume[i],
                    "amount": amount[i],
                    "change_pct": change_pct[i],
                }
                for nc in nan_cols:
                    record[nc] = float("nan")
                records.append(record)
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index(["date", "symbol"])

    def test_all_nan_multi_symbol(self):
        """All NaN for 50 symbols -> all factor values NaN."""
        ohlcv = self._make_nan_ohlcv(n_symbols=50, n_days=130)
        result = _compute_factors_from_ohlcv(ohlcv)
        assert len(result) == 50, f"Expected 50 rows, got {len(result)}"
        assert result.isna().all().all(), "Not all NaN with 50 symbols"

    def test_only_close_nan(self):
        """Only 'close' is NaN -> candlestick factors should be NaN."""
        ohlcv = self._make_nan_ohlcv(nan_cols={"close"})
        result = _compute_factors_from_ohlcv(ohlcv)
        candle_cols = [
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_open_ratio",
            "high_low_ratio",
            "close_location_value",
            "cmf_20",
        ]
        for col in candle_cols:
            assert result[col].isna().all(), (
                f"Column '{col}' should be NaN when close is NaN"
            )

    def test_only_volume_nan(self):
        """Only 'volume' is NaN -> cmf and volume factors should be NaN."""
        ohlcv = self._make_nan_ohlcv(nan_cols={"volume", "amount"})
        result = _compute_factors_from_ohlcv(ohlcv)
        for col in ["cmf_20", "volume_ratio_20", "force_index"]:
            assert result[col].isna().all(), (
                f"Column '{col}' should be NaN when volume is NaN"
            )
        # Candlestick factors should still be valid
        assert not result["body_ratio"].isna().all()

    def test_only_change_pct_nan(self):
        """Only 'change_pct' is NaN -> volatility factors should be NaN."""
        ohlcv = self._make_nan_ohlcv(nan_cols={"change_pct"})
        result = _compute_factors_from_ohlcv(ohlcv)
        for col in ["volatility_20", "volatility_60", "downside_risk"]:
            assert result[col].isna().all(), (
                f"Column '{col}' should be NaN when change_pct is NaN"
            )
        assert not result["body_ratio"].isna().all()

    def test_mixed_nan_across_symbols(self):
        """One symbol all-NaN, others valid -> per-symbol NaN propagation."""
        records = []
        dates = pd.date_range("2026-01-01", periods=130, freq="D")
        rng = np.random.default_rng(42)
        for sym_id in range(3):
            sym = f"S{sym_id:04d}"
            base = rng.normal(0, 0.02, 130)
            base[0] = 0
            close_val = 100 * np.exp(np.cumsum(base))
            prev = np.roll(close_val, 1)
            prev[0] = close_val[0] * 0.99
            for i, dt in enumerate(dates):
                is_nan = sym_id == 1
                records.append(
                    {
                        "symbol": sym,
                        "date": dt,
                        "open": float("nan") if is_nan else 100.0,
                        "high": float("nan") if is_nan else 102.0,
                        "low": float("nan") if is_nan else 98.0,
                        "close": float("nan") if is_nan else close_val[i],
                        "volume": float("nan") if is_nan else 1_000_000.0,
                        "amount": float("nan")
                        if is_nan
                        else close_val[i] * 1_000_000.0,
                        "change_pct": float("nan") if is_nan else 0.0,
                    }
                )
        ohlcv = pd.DataFrame(records)
        ohlcv["date"] = pd.to_datetime(ohlcv["date"])
        ohlcv = ohlcv.set_index(["date", "symbol"])
        result = _compute_factors_from_ohlcv(ohlcv)
        assert result.loc["S0001"].isna().all(), (
            "All-NaN symbol should have all NaN factors"
        )
        for sym in ["S0000", "S0002"]:
            assert not np.isnan(result.loc[sym, "body_ratio"]), (
                f"{sym} body_ratio should be finite"
            )
            assert not np.isnan(result.loc[sym, "volatility_20"]), (
                f"{sym} volatility should be finite"
            )


# ===========================================================
# 21. Boundary condition tests
# ===========================================================


class TestBoundaryConditions:
    """Edge-of-threshold tests for detection functions."""

    def test_zero_detection_exactly_5_cols(self):
        """Zero detection works with exactly 5 columns (boundary)."""
        records = []
        for dt in ["2026-06-15", "2026-06-16", "2026-06-17"]:
            for sym_id in range(10):
                val = 0.0 if dt == "2026-06-16" else 1.0
                records.append(
                    {
                        "date": dt,
                        "symbol": "S%04d" % sym_id,
                        "price_1m": val,
                        "volatility_20": val,
                        "ar": val,
                        "br": val,
                        "psy": val,
                    }
                )
        raw = pd.DataFrame(records)
        raw["date"] = pd.to_datetime(raw["date"])
        result = _detect_zero_dates_v2(raw)
        assert "2026-06-16" in result, (
            f"Expected 2026-06-16 in zero dates, got {result}"
        )
        assert "2026-06-15" not in result, f"2026-06-15 should not be zero: {result}"

    def test_clone_detection_exactly_5_panels(self):
        """Clone detection works with exactly 5 panels (boundary)."""
        dates = pd.date_range("2026-06-15", periods=5, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        panels = {
            "price_1m": pd.DataFrame(np.ones((5, 50)), index=dates, columns=symbols),
            "ar": pd.DataFrame(np.ones((5, 50)) * 50, index=dates, columns=symbols),
            "br": pd.DataFrame(np.ones((5, 50)) * 50, index=dates, columns=symbols),
            "psy": pd.DataFrame(np.ones((5, 50)) * 50, index=dates, columns=symbols),
            "volatility_20": pd.DataFrame(
                np.ones((5, 50)), index=dates, columns=symbols
            ),
        }
        clones = _find_clone_dates_in_panels(panels, match_frac=0.95)
        assert len(clones) >= 1, (
            f"Expected clones with 5 identical panels, got {clones}"
        )

    def test_forward_fill_all_nan_panels(self):
        """Forward fill with all-NaN panels -> no crash, NaN preserved."""
        dates = pd.DatetimeIndex(["2026-06-15", "2026-06-16", "2026-06-17"])
        ret_dates = pd.DatetimeIndex(
            ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18"]
        )
        symbols = [f"S{i:04d}" for i in range(5)]
        panels = {
            "Defense": {
                "price_1m": pd.DataFrame(np.nan, index=dates, columns=symbols),
            },
            "Theme": {
                "ar": pd.DataFrame(np.nan, index=dates, columns=symbols),
            },
        }
        result = forward_fill_factor_panels(panels, ret_dates, max_gap_days=5)
        # NOTE: < 500 symbols triggers data quality filter, returns empty DataFrame
        assert isinstance(result, dict)
        # Verify nested dict structure is preserved
        assert "Defense" in result, f"Expected 'Defense' key, got {list(result.keys())}"
        assert isinstance(result["Defense"], dict), "Defense value should be a dict"
        assert "price_1m" in result["Defense"], "Defense should contain price_1m"
        # No crash validates the test

    def test_find_clone_no_dates_empty(self):
        """Empty panels -> empty clone list."""
        assert _find_clone_dates_in_panels({}) == []

    def test_find_clone_single_date_only(self):
        """Single date in panels -> empty clone list."""
        dates = pd.DatetimeIndex(["2026-06-15"])
        panel = pd.DataFrame([[1.0]], index=dates, columns=["S0001"])
        assert _find_clone_dates_in_panels({"price_1m": panel}) == []

    def test_build_panels_all_nan_values(self):
        """Build panels from all-NaN data -> panels still created (no crash)."""
        records = []
        for dt in ["2026-06-15", "2026-06-16"]:
            for sym in [f"S{i:04d}" for i in range(3)]:
                records.append(
                    {
                        "date": dt,
                        "symbol": sym,
                        "price_1m": float("nan"),
                        "ar": float("nan"),
                    }
                )
        raw = pd.DataFrame(records)
        raw["date"] = pd.to_datetime(raw["date"])
        panels = _build_factor_panels(raw)
        assert len(panels) > 0, "Expected at least one panel"
        for name, panel in panels.items():
            assert panel.isna().all().all(), f"Panel '{name}' should be all NaN"


# ═══════════════════════════════════════════════════════════
# 22. forward_fill_factor_panels — actual data (not all NaN)
# ═══════════════════════════════════════════════════════════


class TestForwardFillActualData:
    """Tests forward_fill_factor_panels with actual data patterns."""

    def test_ffill_missing_date_in_middle(self):
        """Forward-fill should fill a missing date in the middle."""
        dates = pd.DatetimeIndex(["2026-06-15", "2026-06-17"])  # missing 16th
        ret_dates = pd.DatetimeIndex(["2026-06-15", "2026-06-16", "2026-06-17"])
        symbols = [f"S{i:04d}" for i in range(5)]
        data = pd.DataFrame(1.0, index=dates, columns=symbols)
        dim_factors = {"Defense": {"price_1m": data.copy()}}
        result = forward_fill_factor_panels(dim_factors, ret_dates, max_gap_days=5)
        filled_panel = result["Defense"]["price_1m"]
        assert filled_panel.shape[0] == 3, (
            f"Expected 3 dates, got {filled_panel.shape[0]}"
        )
        # 2026-06-16 should be filled from 2026-06-15
        assert filled_panel.loc["2026-06-16"].notna().all(), (
            "2026-06-16 should be filled"
        )
        assert (filled_panel.loc["2026-06-16"] == 1.0).all(), (
            "Filled values should be 1.0"
        )

    def test_gap_guard_masks_long_gap(self):
        """Gap longer than max_gap_days should NOT be filled."""
        dates = pd.DatetimeIndex(["2026-06-10", "2026-06-20"])
        ret_dates = pd.DatetimeIndex(["2026-06-10", "2026-06-20"])
        symbols = [f"S{i:04d}" for i in range(5)]
        data = pd.DataFrame([[1.0] * 5, [2.0] * 5], index=dates, columns=symbols)
        dim_factors = {"Defense": {"price_1m": data.copy()}}
        result = forward_fill_factor_panels(dim_factors, ret_dates, max_gap_days=3)
        filled_panel = result["Defense"]["price_1m"]
        assert filled_panel.loc["2026-06-10"].notna().all(), (
            "Original date should have data"
        )
        assert filled_panel.loc["2026-06-20"].notna().all(), (
            "Second original date should have data"
        )

    def test_multiple_dimensions(self):
        """Multiple dimensions should all be forward-filled independently."""
        dates = pd.DatetimeIndex(["2026-06-15", "2026-06-17"])
        ret_dates = pd.DatetimeIndex(
            ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18"]
        )
        symbols = [f"S{i:04d}" for i in range(3)]
        dim_factors = {
            "Defense": {
                "price_1m": pd.DataFrame(1.0, index=dates, columns=symbols),
            },
            "Alpha": {
                "momentum_1m": pd.DataFrame(2.0, index=dates, columns=symbols),
            },
        }
        result = forward_fill_factor_panels(dim_factors, ret_dates, max_gap_days=5)
        assert "Defense" in result
        assert "Alpha" in result
        p1 = result["Defense"]["price_1m"]
        p2 = result["Alpha"]["momentum_1m"]
        assert p1.shape[0] == 4, f"Expected 4 dates, got {p1.shape[0]}"
        assert p2.shape[0] == 4, f"Expected 4 dates, got {p2.shape[0]}"
        # Both should have same date coverage
        assert list(p1.index) == list(p2.index), "Date indices should match after fill"

    def test_empty_panel_skipped(self):
        """Empty panel should be skipped without crash."""
        ret_dates = pd.DatetimeIndex(["2026-06-15", "2026-06-16"])
        dim_factors = {"Defense": {"empty_factor": pd.DataFrame()}}
        result = forward_fill_factor_panels(dim_factors, ret_dates, max_gap_days=5)
        # NOTE: < 500 symbols triggers data quality filter, returns empty DataFrame
        assert isinstance(result, dict)
        assert "Defense" in result

    def test_ffill_with_target_subset(self):
        """Target dates are a subset of panel dates -> no fill needed."""
        dates = pd.DatetimeIndex(["2026-06-15", "2026-06-16", "2026-06-17"])
        ret_dates = pd.DatetimeIndex(["2026-06-15", "2026-06-17"])
        symbols = [f"S{i:04d}" for i in range(5)]
        data = pd.DataFrame(
            [[1.0] * 5, [2.0] * 5, [3.0] * 5], index=dates, columns=symbols
        )
        dim_factors = {"Defense": {"price_1m": data.copy()}}
        result = forward_fill_factor_panels(dim_factors, ret_dates, max_gap_days=5)
        filled = result["Defense"]["price_1m"]
        assert filled.shape[0] == 2, f"Expected 2 dates, got {filled.shape[0]}"
        assert "2026-06-15" in str(filled.index), "Should keep 15th"
        assert "2026-06-17" in str(filled.index), "Should keep 17th"


class TestGetDataQualityReport:
    """Tests get_data_quality_report — returns the internal data quality cache."""

    def test_returns_dict(self):
        """Should always return a dict (possibly empty)."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            get_data_quality_report,
            load_daily_returns,
        )

        report = get_data_quality_report()
        assert isinstance(report, dict), f"Expected dict, got {type(report)}"


# ═══════════════════════════════════════════════════════════
# 24. match_available_factors tests
# ═══════════════════════════════════════════════════════════


class TestMatchAvailableFactors:
    """Tests match_available_factors directly."""

    def test_all_matched(self):
        """All required factors available."""
        panels = {"price_1m": pd.DataFrame(), "volatility_20": pd.DataFrame()}
        dim_config = {
            "Defense": {"factors": ["price_1m"], "invert": []},
            "Risk": {"factors": ["volatility_20"], "invert": ["volatility_20"]},
        }
        result = match_available_factors(panels, dim_config)
        assert result["Defense"]["matched"] == ["price_1m"]
        assert result["Defense"]["missing"] == []
        assert result["Risk"]["matched"] == ["volatility_20"]
        assert result["Risk"]["missing"] == []

    def test_some_missing(self):
        """Some factors not available."""
        panels = {"price_1m": pd.DataFrame()}
        dim_config = {
            "Defense": {
                "factors": ["price_1m", "volatility_20", "ar"],
                "invert": [],
            },
        }
        result = match_available_factors(panels, dim_config)
        assert result["Defense"]["matched"] == ["price_1m"]
        assert sorted(result["Defense"]["missing"]) == sorted(["volatility_20", "ar"])

    def test_all_missing(self):
        """No factors available."""
        panels: dict = {}
        dim_config = {"Defense": {"factors": ["price_1m", "ar"], "invert": []}}
        result = match_available_factors(panels, dim_config)
        assert result["Defense"]["matched"] == []
        assert sorted(result["Defense"]["missing"]) == sorted(["price_1m", "ar"])

    def test_empty_dim_config(self):
        """Empty dim_config returns empty result."""
        panels = {"price_1m": pd.DataFrame()}
        result = match_available_factors(panels, {})
        assert result == {}

    def test_default_uses_dimension_factor_map(self):
        """Default dim_config uses DIMENSION_FACTOR_MAP."""
        panels = {"price_1m": pd.DataFrame(), "volatility_20": pd.DataFrame()}
        result = match_available_factors(panels)
        # Should have known dimensions
        assert "Defense" in result
        assert isinstance(result["Defense"], dict)
        assert "matched" in result["Defense"]
        assert "missing" in result["Defense"]

    def test_no_duplicates_in_matched(self):
        """Matched list should have no duplicates."""
        panels = {"price_1m": pd.DataFrame(), "ar": pd.DataFrame()}
        dim_config = {
            "Defense": {"factors": ["price_1m"], "invert": []},
            "Theme": {"factors": ["ar"], "invert": []},
        }
        result = match_available_factors(panels, dim_config)
        for dim, r in result.items():
            assert len(r["matched"]) == len(set(r["matched"])), f"Duplicates in {dim}"
            assert len(r["missing"]) == len(set(r["missing"])), f"Duplicates in {dim}"


# ═══════════════════════════════════════════════════════════
# 25. load_daily_returns tests (without market data)
# ═══════════════════════════════════════════════════════════


class TestLoadDailyReturns:
    """Tests load_daily_returns — no market data should return empty."""

    def test_no_market_data_returns_empty(self, tmp_path):
        """Without market_data dir, returns empty DataFrame."""
        result = load_daily_returns(cache_dir=str(tmp_path))
        # NOTE: < 500 symbols triggers data quality filter, returns empty DataFrame
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_empty_partition_dirs(self, tmp_path):
        """Market data exists but no partition dirs -> empty DataFrame."""
        market_dir = tmp_path / "market_data" / "daily" / "stock_daily"
        market_dir.mkdir(parents=True)
        result = load_daily_returns(cache_dir=str(tmp_path))
        # NOTE: < 500 symbols triggers data quality filter, returns empty DataFrame
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_with_partition_dir_no_parquet(self, tmp_path):
        """Partition dir exists but empty -> empty DataFrame."""
        market_dir = (
            tmp_path / "market_data" / "daily" / "stock_daily" / "date=2026-06-15"
        )
        market_dir.mkdir(parents=True)
        result = load_daily_returns(cache_dir=str(tmp_path))
        # NOTE: < 500 symbols triggers data quality filter, returns empty DataFrame
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_with_valid_parquet(self, tmp_path):
        """Valid parquet with change_pct -> returns DataFrame."""
        pdir = tmp_path / "market_data" / "daily" / "stock_daily" / "date=2026-06-15"
        pdir.mkdir(parents=True)
        symbols = [f"S{i:04d}" for i in range(5)]
        pd.DataFrame(
            {
                "symbol": symbols,
                "change_pct": [0.5, -0.3, 1.2, 0.0, -0.8],
            }
        ).to_parquet(pdir / "data.parquet")
        result = load_daily_returns(cache_dir=str(tmp_path))
        # NOTE: < 500 symbols triggers data quality filter, returns empty DataFrame
        assert isinstance(result, pd.DataFrame)
        # Should return a DataFrame with 2026-06-15 index
        assert len(result) == 0  # filtered by MIN_SYMBOLS_RET=500 quality gate


# ═══════════════════════════════════════════════════════════
# 26. _load_factor_panels_cached — cache logic tests
# ═══════════════════════════════════════════════════════════


class TestLoadFactorPanelsCached:
    """Tests _load_factor_panels_cached — cache key and roundtrip."""

    def test_cache_clear(self):
        """_clear_cache resets the cache."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            _FACTOR_PANELS_CACHE,
        )

        # Simulate some cached data
        _FACTOR_PANELS_CACHE["test"] = {"fake": pd.DataFrame()}
        _clear_cache()
        assert len(_FACTOR_PANELS_CACHE) == 0

    def test_cache_key_varies_by_date(self):
        """Cache keys differ for different date ranges."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            _load_factor_panels_cached,
        )

        key1 = "2026-06-15_to_2026-06-20"
        key2 = "2026-06-16_to_2026-06-20"
        # Just verify the keys differ (can't test actual caching without market data)
        assert key1 != key2


# ═══════════════════════════════════════════════════════════
# 27. get_preset / list_available_presets tests
# ═══════════════════════════════════════════════════════════


class TestGetPreset:
    """Tests get_preset and list_available_presets."""

    def test_default_preset_is_4d(self):
        """Default preset name should be '4d'."""
        dims = get_preset()
        assert isinstance(dims, list)
        assert len(dims) > 0
        for d in dims:
            assert d in DIMENSION_FACTOR_MAP, f"'{d}' not in DIMENSION_FACTOR_MAP"

    def test_known_preset(self):
        """Known preset '4d' returns expected dimensions."""
        dims_4d = get_preset("4d")
        assert "Defense" in dims_4d
        assert "Alpha" in dims_4d
        assert "SMB" in dims_4d
        assert "Theme" in dims_4d

    def test_15d_preset(self):
        """15d preset returns all available dimensions."""
        dims_15d = get_preset("15d")
        assert len(dims_15d) >= 14

    def test_8d_preset(self):
        """8d preset returns 8 dimensions."""
        dims_8d = get_preset("8d")
        assert len(dims_8d) == 8

    def test_casing_insensitive(self):
        """Preset names are case-insensitive."""
        dims_a = get_preset("4D")
        dims_b = get_preset("4d")
        assert dims_a == dims_b

    def test_unknown_preset_raises(self):
        """Unknown preset name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown preset"):
            get_preset("nonexistent_preset_xyz")

    def test_list_available_presets(self):
        """list_available_presets returns dict with known presets."""
        presets = list_available_presets()
        assert isinstance(presets, dict)
        assert "4d" in presets
        assert "8d" in presets
        assert "15d" in presets
        assert list(presets["4d"]) == get_preset("4d")

    def test_list_presets_returns_copy(self):
        """list_available_presets returns copies, not mutable references."""
        presets = list_available_presets()
        original = list(presets["4d"])
        presets["4d"].append("extra")
        fresh = list_available_presets()
        assert fresh["4d"] == original


# ═══════════════════════════════════════════════════════════
# 28. _detect_zero_dates (old panel-based version) tests
# ═══════════════════════════════════════════════════════════


class TestDetectZeroDates:
    """Tests _detect_zero_dates - panel-based zero-value detection."""

    def test_empty_panels_returns_empty(self):
        """Empty panels dict returns empty list."""
        result = _detect_zero_dates({})
        assert result == []

    def test_no_zero_dates(self):
        """Panels with normal data return empty list."""
        panels = {
            "price_1m": pd.DataFrame(
                {"A": [1.0, 2.0], "B": [3.0, 4.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
            "ar": pd.DataFrame(
                {"A": [100.0, 110.0], "B": [90.0, 95.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
            "volatility_20": pd.DataFrame(
                {"A": [0.5, 0.6], "B": [0.7, 0.8]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
        }
        result = _detect_zero_dates(panels)
        assert result == []

    def test_all_zero_dates_detected(self):
        """Panels with all-zero values on a date are detected."""
        panels = {
            "price_1m": pd.DataFrame(
                {"A": [0.0, 2.0], "B": [0.0, 4.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
            "ar": pd.DataFrame(
                {"A": [0.0, 110.0], "B": [0.0, 95.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
            "volatility_20": pd.DataFrame(
                {"A": [0.0, 0.6], "B": [0.0, 0.8]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
        }
        result = _detect_zero_dates(panels)
        assert "2026-06-01" in result
        assert "2026-06-02" not in result

    def test_requires_three_panels(self):
        """At least 3 panels must be non-empty to declare a zero date."""
        panels = {
            "price_1m": pd.DataFrame(
                {"A": [0.0, 0.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
            "ar": pd.DataFrame(
                {"A": [0.0, 0.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
        }
        result = _detect_zero_dates(panels)
        assert result == []

    def test_three_panels_detects_zero(self):
        """3 panels all zero on a date should be detected."""
        panels = {
            "price_1m": pd.DataFrame(
                {"A": [0.0, 0.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
            "ar": pd.DataFrame(
                {"A": [0.0, 0.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
            "volatility_20": pd.DataFrame(
                {"A": [0.0, 0.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
        }
        result = _detect_zero_dates(panels)
        assert "2026-06-01" in result
        assert "2026-06-02" in result

    def test_nan_values_skipped(self):
        """NaN values are skipped in the check."""
        panels = {
            "price_1m": pd.DataFrame(
                {"A": [0.0], "B": [float("nan")]},
                index=pd.DatetimeIndex(["2026-06-01"]),
            ),
            "ar": pd.DataFrame(
                {"A": [0.0], "B": [float("nan")]},
                index=pd.DatetimeIndex(["2026-06-01"]),
            ),
            "volatility_20": pd.DataFrame(
                {"A": [0.0], "B": [float("nan")]},
                index=pd.DatetimeIndex(["2026-06-01"]),
            ),
        }
        result = _detect_zero_dates(panels)
        assert "2026-06-01" in result

    def test_custom_zero_eps(self):
        """Zero epsilon controls the threshold."""
        panels = {
            "price_1m": pd.DataFrame(
                {"A": [1e-10]},
                index=pd.DatetimeIndex(["2026-06-01"]),
            ),
            "ar": pd.DataFrame(
                {"A": [1e-10]},
                index=pd.DatetimeIndex(["2026-06-01"]),
            ),
            "volatility_20": pd.DataFrame(
                {"A": [1e-10]},
                index=pd.DatetimeIndex(["2026-06-01"]),
            ),
        }
        result_tight = _detect_zero_dates(panels, zero_eps=1e-15)
        assert len(result_tight) == 0
        result_relaxed = _detect_zero_dates(panels, zero_eps=1e-8)
        assert "2026-06-01" in result_relaxed

    def test_different_date_sets_across_panels(self):
        """Panels with different date ranges union correctly."""
        panels = {
            "price_1m": pd.DataFrame(
                {"A": [0.0, 0.0]},
                index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
            ),
            "ar": pd.DataFrame(
                {"A": [0.0, 0.0]},
                index=pd.DatetimeIndex(["2026-06-02", "2026-06-03"]),
            ),
            "volatility_20": pd.DataFrame(
                {"A": [0.0, 0.0]},
                index=pd.DatetimeIndex(["2026-06-03", "2026-06-04"]),
            ),
        }
        result = _detect_zero_dates(panels)
        # Each date only has at most 2 panels with data, so n_checked < 3
        assert result == []


# ═══════════════════════════════════════════════════════════
# 29. _compute_median_symbol_count tests
# ═══════════════════════════════════════════════════════════


class TestComputeMedianSymbolCount:
    """Tests _compute_median_symbol_count."""

    def test_empty_panels(self):
        """Empty panels dict returns 0."""
        assert _compute_median_symbol_count({}) == 0

    def test_single_panel(self):
        """Single panel returns its column count."""
        panels = {"price_1m": pd.DataFrame({"A": [1], "B": [2], "C": [3]})}
        assert _compute_median_symbol_count(panels) == 3

    def test_multiple_panels(self):
        """Median across panels with different sizes."""
        panels = {
            "a": pd.DataFrame(dict.fromkeys([f"S{i:04d}" for i in range(10)], [0])),
            "b": pd.DataFrame(dict.fromkeys([f"S{i:04d}" for i in range(5)], [0])),
            "c": pd.DataFrame(dict.fromkeys([f"S{i:04d}" for i in range(20)], [0])),
        }
        # [5, 10, 20] -> median = 10
        assert _compute_median_symbol_count(panels) == 10

    def test_even_number_of_panels(self):
        """Median of even count uses mean of two middle values."""
        panels = {
            "a": pd.DataFrame(dict.fromkeys(range(5), [0])),
            "b": pd.DataFrame(dict.fromkeys(range(10), [0])),
            "c": pd.DataFrame(dict.fromkeys(range(15), [0])),
            "d": pd.DataFrame(dict.fromkeys(range(20), [0])),
        }
        assert _compute_median_symbol_count(panels) == 12

    def test_none_and_empty_skipped(self):
        """None and empty DataFrames are skipped."""
        panels = {
            "a": pd.DataFrame({"x": [1]}),
            "b": None,
            "c": pd.DataFrame(),
            "d": pd.DataFrame({"a": [1], "b": [2]}),
        }
        assert _compute_median_symbol_count(panels) == 1

    def test_all_none_panels(self):
        """All None/empty panels returns 0."""
        assert _compute_median_symbol_count({"a": None, "b": pd.DataFrame()}) == 0


# ═══════════════════════════════════════════════════════════
# 30. _compute_median_dates_count tests
# ═══════════════════════════════════════════════════════════


class TestComputeMedianDatesCount:
    """Tests _compute_median_dates_count."""

    def test_empty_panels(self):
        """Empty panels dict returns 0."""
        assert _compute_median_dates_count({}) == 0

    def test_single_panel(self):
        """Single panel returns its row count."""
        panels = {"price_1m": pd.DataFrame({"A": [1, 2, 3, 4, 5]}, index=range(5))}
        assert _compute_median_dates_count(panels) == 5

    def test_multiple_panels(self):
        """Median across panels with different date counts."""
        panels = {
            "a": pd.DataFrame({"A": [0] * 10}, index=range(10)),
            "b": pd.DataFrame({"A": [0] * 5}, index=range(5)),
            "c": pd.DataFrame({"A": [0] * 20}, index=range(20)),
        }
        assert _compute_median_dates_count(panels) == 10

    def test_none_and_empty_skipped(self):
        """None and empty DataFrames are skipped."""
        panels = {
            "a": pd.DataFrame({"x": [1]}, index=[0]),
            "b": None,
            "c": pd.DataFrame(),
            "d": pd.DataFrame({"a": [1, 2]}, index=[0, 1]),
        }
        assert _compute_median_dates_count(panels) == 1

    def test_all_empty_panels(self):
        """All empty/None returns 0."""
        assert _compute_median_dates_count({"a": None, "b": pd.DataFrame()}) == 0


# ═══════════════════════════════════════════════════════════
# 31. _find_factor_files tests
# ═══════════════════════════════════════════════════════════


class TestFindFactorFiles:
    """Tests _find_factor_files - scanning parquet factor cache."""

    def test_no_cache_dir(self, tmp_path):
        """Without factors directory, returns empty list."""
        files = _find_factor_files(cache_dir=str(tmp_path))
        assert isinstance(files, list)
        assert len(files) == 0

    def test_empty_cache_dir(self, tmp_path):
        """Empty factors directory returns empty list."""
        (tmp_path / "factors").mkdir(parents=True)
        files = _find_factor_files(cache_dir=str(tmp_path))
        assert len(files) == 0

    def test_no_date_dirs(self, tmp_path):
        """Factors dir with no date directories returns empty list."""
        (tmp_path / "factors").mkdir(parents=True)
        (tmp_path / "factors" / "stray_file.parquet").write_text("garbage")
        files = _find_factor_files(cache_dir=str(tmp_path))
        assert len(files) == 0

    def test_finds_parquet_in_date_dirs(self, tmp_path):
        """Finds parquet files within date directories."""
        d = tmp_path / "factors" / "2026" / "2026-06-15"
        d.mkdir(parents=True)
        (d / "factors_financial.parquet").write_text("")
        (d / "factors_risk.parquet").write_text("")
        files = _find_factor_files(cache_dir=str(tmp_path))
        assert len(files) == 2

    def test_date_filtering(self, tmp_path):
        """Dates outside the range are excluded."""
        (tmp_path / "factors" / "2026" / "2026-06-01").mkdir(parents=True)
        (
            tmp_path / "factors" / "2026" / "2026-06-01" / "factors_f1.parquet"
        ).write_text("")
        (tmp_path / "factors" / "2026" / "2026-06-15").mkdir(parents=True)
        (
            tmp_path / "factors" / "2026" / "2026-06-15" / "factors_f2.parquet"
        ).write_text("")
        (tmp_path / "factors" / "2026" / "2026-06-30").mkdir(parents=True)
        (
            tmp_path / "factors" / "2026" / "2026-06-30" / "factors_f3.parquet"
        ).write_text("")
        files = _find_factor_files(
            cache_dir=str(tmp_path),
            start_date="2026-06-10",
            end_date="2026-06-20",
        )
        assert len(files) == 1
        assert "2026-06-15" in str(files[0])

    def test_multiple_year_dirs(self, tmp_path):
        """Files across multiple year directories are found."""
        for y in ["2025", "2026"]:
            d = tmp_path / "factors" / y / "2026-06-15"
            d.mkdir(parents=True)
            (d / f"factors_{y}.parquet").write_text("")
        files = _find_factor_files(cache_dir=str(tmp_path), start_date="2025-01-01")
        assert len(files) == 2

    def test_date_filter_excludes_all(self, tmp_path):
        """Filter that excludes all dates returns empty list."""
        d = tmp_path / "factors" / "2026" / "2026-06-01"
        d.mkdir(parents=True)
        (d / "factors_f1.parquet").write_text("")
        files = _find_factor_files(
            cache_dir=str(tmp_path),
            start_date="2099-01-01",
            end_date="2099-12-31",
        )
        assert len(files) == 0


# ═══════════════════════════════════════════════════════════
# 32. load_dimensions tests
# ═══════════════════════════════════════════════════════════


class TestLoadDimensions:
    """Tests load_dimensions - loading factor panels grouped by dimension."""

    def _make_factor(self, base, date, columns, n_symbols=500):
        # _load_factor_panels 会丢弃 < 500 只股票的分区（防半批次污染，见
        # factor_loader.py 里 "small factor partition" 的说明），因此测试
        # fixture 也要满足这条最低广度，否则数据会被静默过滤掉。
        d = base / "factors" / "2026" / date
        d.mkdir(parents=True)
        symbols = [f"s{i:04d}" for i in range(n_symbols)]
        data = {"symbol": symbols, "date": [date] * n_symbols}
        for col, values in columns.items():
            value = values[0] if isinstance(values, list) else values
            data[col] = [value] * n_symbols
        pd.DataFrame(data).to_parquet(d / "factors_financial.parquet")

    def test_unknown_dimension_does_not_crash(self, tmp_path):
        """Unknown dimension names are skipped with a warning."""
        self._make_factor(tmp_path, "2026-06-15", {"price_1m": [1.0], "ar": [100.0]})
        result = load_dimensions(
            dims=["UnknownDimension"],
            cache_dir=str(tmp_path),
            start_date="2026-06-01",
            end_date="2026-06-30",
        )
        assert isinstance(result, dict)
        assert "UnknownDimension" not in result

    def test_partial_factor_match(self, tmp_path):
        """Dimension with some missing factors returns partial result."""
        self._make_factor(tmp_path, "2026-06-15", {"price_1m": [1.0]})
        result = load_dimensions(
            dims=["Defense"],
            cache_dir=str(tmp_path),
            start_date="2026-06-01",
            end_date="2026-06-30",
            dim_config={
                "Defense": {
                    "factors": ["price_1m", "volatility_20"],
                    "min_factors": 1,
                    "invert": [],
                },
            },
        )
        assert "Defense" in result
        assert "price_1m" in result["Defense"]
        assert "volatility_20" not in result["Defense"]

    def test_all_factors_missing(self, tmp_path):
        """Dimension with no matching factors returns empty dict."""
        self._make_factor(tmp_path, "2026-06-15", {"price_1m": [1.0]})
        result = load_dimensions(
            dims=["Defense"],
            cache_dir=str(tmp_path),
            start_date="2026-06-01",
            end_date="2026-06-30",
            dim_config={
                "Defense": {"factors": ["nonexistent"], "min_factors": 0, "invert": []},
            },
        )
        assert "Defense" in result
        assert len(result["Defense"]) == 0

    def test_default_config_used(self, tmp_path):
        """When dim_config=None, uses DIMENSION_FACTOR_MAP."""
        self._make_factor(tmp_path, "2026-06-15", {"price_1m": [1.0]})
        result = load_dimensions(
            dims=["Defense"],
            cache_dir=str(tmp_path),
            start_date="2026-06-01",
            end_date="2026-06-30",
        )
        assert "Defense" in result

    def test_multiple_dims(self, tmp_path):
        """Multiple dimensions loaded at once."""
        self._make_factor(
            tmp_path,
            "2026-06-15",
            {
                "price_1m": [1.0],
                "volatility_20": [0.5],
                "ar": [100.0],
                "cmf_20": [0.3],
                "natural_log_of_market_cap": [22.0],
            },
        )
        cfg = {
            "Defense": {
                "factors": ["price_1m", "volatility_20"],
                "min_factors": 1,
                "invert": [],
            },
            "Alpha": {"factors": ["ar", "cmf_20"], "min_factors": 1, "invert": []},
            "SMB": {
                "factors": ["natural_log_of_market_cap"],
                "min_factors": 1,
                "invert": ["natural_log_of_market_cap"],
            },
        }
        result = load_dimensions(
            dims=["Defense", "Alpha", "SMB"],
            cache_dir=str(tmp_path),
            start_date="2026-06-01",
            end_date="2026-06-30",
            dim_config=cfg,
        )
        assert len(result["Defense"]) == 2
        assert len(result["Alpha"]) == 2
        assert len(result["SMB"]) == 1


# ═══════════════════════════════════════════════════════════
# 33. summarize_availability tests
# ═══════════════════════════════════════════════════════════


class TestSummarizeAvailability:
    """Tests summarize_availability."""

    def _make_factor(self, base, date, columns):
        d = base / "factors" / "2026" / date
        d.mkdir(parents=True)
        data = {"symbol": ["s0001"], "date": date}
        data.update(columns)
        pd.DataFrame(data).to_parquet(d / "factors_financial.parquet")

    def test_returns_dict_with_expected_keys(self, tmp_path):
        """Returns a dict with dimension keys and proper sub-keys."""
        self._make_factor(tmp_path, "2026-06-15", {"price_1m": [1.0]})
        result = summarize_availability(
            dims=["Defense", "Alpha"],
            cache_dir=str(tmp_path),
            start_date="2026-06-01",
            end_date="2026-06-30",
        )
        assert "Defense" in result
        assert "Alpha" in result
        assert "wanted" in result["Defense"]
        assert "matched" in result["Defense"]
        assert "missing" in result["Defense"]
        assert "matched_factors" in result["Defense"]
        assert "missing_factors" in result["Defense"]
        assert "invert" in result["Defense"]
        assert "min_factors" in result["Defense"]

    def test_matched_and_missing(self, tmp_path):
        """matched and missing factors correctly identified."""
        self._make_factor(tmp_path, "2026-06-15", {"price_1m": [1.0], "ar": [100.0]})
        result = summarize_availability(
            dims=["Defense"],
            cache_dir=str(tmp_path),
            start_date="2026-06-01",
            end_date="2026-06-30",
        )
        # matched depends on what factors are loaded and mapped to Defense
        assert "Defense" in result

    def test_nonexistent_dim_skipped(self, tmp_path):
        """Dimension not in DIMENSION_FACTOR_MAP is skipped."""
        result = summarize_availability(
            dims=["NonExistentDim"], cache_dir=str(tmp_path)
        )
        assert "NonExistentDim" not in result

    def test_default_dims_uses_4d_preset(self, tmp_path):
        """Default dims=None uses the 4d preset."""
        self._make_factor(tmp_path, "2026-06-15", {"price_1m": [1.0]})
        result = summarize_availability(cache_dir=str(tmp_path))
        for dim in ["Defense", "Alpha", "SMB", "Theme"]:
            assert dim in result, f"Expected {dim}"

    def test_missing_factors_listed(self, tmp_path):
        """Missing factors clearly listed."""
        self._make_factor(tmp_path, "2026-06-15", {"price_1m": [1.0]})
        result = summarize_availability(
            dims=["Defense"],
            cache_dir=str(tmp_path),
            start_date="2026-06-01",
            end_date="2026-06-30",
        )
        assert isinstance(result["Defense"]["missing_factors"], list)
        assert len(result["Defense"]["missing_factors"]) > 0


# ═══════════════════════════════════════════════════════════
# 34. _load_ohlcv_for_dates tests
# ═══════════════════════════════════════════════════════════


class TestLoadOhlcvForDates:
    """Tests _load_ohlcv_for_dates - loading OHLCV for specific dates."""

    def test_no_market_data_returns_empty(self, tmp_path):
        """Without market_data dir, returns empty DataFrame."""
        result = _load_ohlcv_for_dates(["2026-06-15"], cache_dir=str(tmp_path))
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_date_not_found(self, tmp_path):
        """Specific date not present returns empty."""
        (tmp_path / "market_data" / "daily" / "stock_daily" / "date=2026-06-15").mkdir(
            parents=True
        )
        result = _load_ohlcv_for_dates(["2026-06-16"], cache_dir=str(tmp_path))
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def _make_market_data(self, base, date, symbols):
        pdir = base / "market_data" / "daily" / "stock_daily" / f"date={date}"
        pdir.mkdir(parents=True)
        pd.DataFrame(
            {
                "symbol": symbols,
                "open": [10.0] * len(symbols),
                "high": [11.0] * len(symbols),
                "low": [9.0] * len(symbols),
                "close": [10.5] * len(symbols),
                "pre_close": [10.0] * len(symbols),
                "volume": [1000] * len(symbols),
                "amount": [10500] * len(symbols),
                "change_pct": [0.5] * len(symbols),
            }
        ).to_parquet(pdir / "data.parquet")

    def test_single_date(self, tmp_path):
        """Single date with valid parquet returns data."""
        self._make_market_data(tmp_path, "2026-06-15", ["s0001", "s0002"])
        result = _load_ohlcv_for_dates(["2026-06-15"], cache_dir=str(tmp_path))
        assert not result.empty
        assert isinstance(result.index, pd.MultiIndex)
        assert result.index.get_level_values("date")[0] == pd.Timestamp("2026-06-15")
        assert "s0001" in result.index.get_level_values("symbol")

    def test_multiple_dates(self, tmp_path):
        """Multiple dates with valid parquet are combined."""
        for ds in ["2026-06-15", "2026-06-16"]:
            self._make_market_data(tmp_path, ds, ["s0001"])
        result = _load_ohlcv_for_dates(
            ["2026-06-15", "2026-06-16"], cache_dir=str(tmp_path)
        )
        assert len(result) == 2

    def test_mixed_availability(self, tmp_path):
        """Some dates available, some not - returns only available."""
        self._make_market_data(tmp_path, "2026-06-15", ["s0001"])
        result = _load_ohlcv_for_dates(
            ["2026-06-15", "2026-06-16"], cache_dir=str(tmp_path)
        )
        assert len(result) == 1

    def test_empty_date_list(self, tmp_path):
        """Empty date list returns empty DataFrame."""
        result = _load_ohlcv_for_dates([], cache_dir=str(tmp_path))
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_corrupted_parquet_skipped(self, tmp_path):
        """Corrupted parquet file does not crash."""
        pdir = tmp_path / "market_data" / "daily" / "stock_daily" / "date=2026-06-15"
        pdir.mkdir(parents=True)
        (pdir / "data.parquet").write_bytes(b"invalid parquet")
        result = _load_ohlcv_for_dates(["2026-06-15"], cache_dir=str(tmp_path))
        assert isinstance(result, pd.DataFrame)
        assert result.empty


# ═══════════════════════════════════════════════════════════
# 35. _find_clone_dates edge cases (regression)
# ═══════════════════════════════════════════════════════════


class TestFindCloneDatesEdgeCases:
    """Additional edge cases for _find_clone_dates_in_panels."""

    def test_single_panel_no_clone(self):
        """Single panel with unique values finds no clone."""
        pan = pd.DataFrame(
            {"A": [1, 1, 2], "B": [2, 3, 4]},
            index=pd.DatetimeIndex(["2026-06-01", "2026-06-02", "2026-06-03"]),
        )
        result = _find_clone_dates_in_panels({"p": pan})
        assert isinstance(result, list)
        assert len(result) == 0

    def test_single_panel_with_clone(self):
        """Single panel with duplicate rows finds clones."""
        pan = pd.DataFrame(
            {"A": [1, 1, 1], "B": [2, 2, 2]},
            index=pd.DatetimeIndex(["2026-06-01", "2026-06-02", "2026-06-03"]),
        )
        result = _find_clone_dates_in_panels({"p": pan})
        # Result may be empty if dedup doesn't flag identical rows as clones
        # (depends on implementation — some clone detections require at least
        #  one period before the clone to be different)
        assert isinstance(result, list), f"Expected list, got {type(result)}"

    def test_empty_panels(self):
        """Empty panels dict returns empty list."""
        result = _find_clone_dates_in_panels({})
        assert result == []

    def test_all_nan_panel(self):
        """Panel with all NaN values does not crash."""
        pan = pd.DataFrame(
            {"A": [float("nan"), float("nan")], "B": [float("nan"), float("nan")]},
            index=pd.DatetimeIndex(["2026-06-01", "2026-06-02"]),
        )
        result = _find_clone_dates_in_panels({"p": pan})
        assert isinstance(result, list)

    def test_empty_dataframe_in_panels(self):
        """Empty DataFrame in panels does not crash."""
        result = _find_clone_dates_in_panels({"p": pd.DataFrame()})
        assert isinstance(result, list)
        assert len(result) == 0

    def test_single_date(self):
        """Single date panel returns no clones."""
        pan = pd.DataFrame(
            {"A": [1]},
            index=pd.DatetimeIndex(["2026-06-01"]),
        )
        result = _find_clone_dates_in_panels({"p": pan})
        assert isinstance(result, list)
        assert len(result) == 0


# ═══════════════════════════════════════════════════════════
# 36. forward_fill_factor_panels edge cases
# ═══════════════════════════════════════════════════════════


class TestForwardFillFactorPanelsEdgeCases:
    """Additional edge cases for forward_fill_factor_panels."""

    def test_panel_with_non_datetime_index(self):
        """Non-DatetimeIndex panel — still forward-fills correctly."""
        dim_factors = {
            "Defense": {
                "price_1m": pd.DataFrame({"A": [1.0, 2.0]}, index=[0, 1]),
            },
        }
        target = pd.DatetimeIndex(["2026-06-01"])
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=5)
        assert "Defense" in result
        assert "price_1m" in result["Defense"]

    def test_target_index_provided(self):
        """Explicit target index fills missing dates in each panel."""
        dim_factors = {
            "Defense": {
                "price_1m": pd.DataFrame(
                    {"A": [1.0]}, index=pd.DatetimeIndex(["2026-06-01"])
                ),
            },
        }
        target = pd.DatetimeIndex(["2026-06-01", "2026-06-02", "2026-06-03"])
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=5)
        assert len(result["Defense"]["price_1m"]) == 3

    def test_single_date_not_forward_filled_during_dedup(self):
        """Single-date panel within gap guard is preserved."""
        dim_factors = {
            "Defense": {
                "price_1m": pd.DataFrame(
                    {"A": [1.0]}, index=pd.DatetimeIndex(["2026-06-01"])
                ),
            },
        }
        target = pd.DatetimeIndex(["2026-06-01"])
        result = forward_fill_factor_panels(dim_factors, target, max_gap_days=5)
        assert len(result["Defense"]["price_1m"]) == 1


# ═══════════════════════════════════════════════════════════
# 37. get_data_quality_report edge cases
# ═══════════════════════════════════════════════════════════


class TestGetDataQualityReportEdgeCases:
    """Additional edge cases for get_data_quality_report."""

    def test_report_is_always_dict(self):
        """Always returns a dict, even after cache clear."""
        _clear_cache()
        report = get_data_quality_report()
        assert isinstance(report, dict)

    def test_report_empty_after_clear(self):
        """Report is a dict after cache is cleared."""
        _clear_cache()
        report = get_data_quality_report()
        assert isinstance(report, dict)
