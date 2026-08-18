"""Tests for commodity futures alpha factor computation.

Covers: data loading, compute, safe pct_change, factor count,
IC evaluation, output formats, edge cases (empty/invalid data).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from scripts.commodity_futures_alpha import (
    _safe,
    compute,
    evaluate_ic,
    load_all,
    summarize,
)

# =========================================================================
# 1. Utility function tests
# =========================================================================


class TestSafePctChange:
    def test_normal(self):
        s = pd.Series([100.0, 110.0, 121.0])
        r = _safe(s)
        assert len(r) == 3
        assert pd.isna(r.iloc[0])
        assert abs(r.iloc[1] - 0.10) < 1e-9
        assert abs(r.iloc[2] - 0.10) < 1e-9

    def test_handles_inf_from_zero(self):
        s = pd.Series([100.0, 0.0, 100.0])
        r = _safe(s, 1)
        assert not np.isinf(r.iloc[1])
        assert (
            r.iloc[1] == -1.0
            or r.iloc[1] == 0.0
            or np.isnan(r.iloc[1])
            or pd.isna(r.iloc[1])
        )

    def test_handles_inf_multi_period(self):
        s = pd.Series([100.0, 0.0, 0.0, 100.0])
        r = _safe(s, 3)
        assert not np.isinf(r.iloc[3])

    def test_period_parameter(self):
        s = pd.Series([100.0, 105.0, 110.0])
        r = _safe(s, 2)
        assert pd.isna(r.iloc[0])
        assert pd.isna(r.iloc[1])
        assert abs(r.iloc[2] - 0.10) < 1e-9


# =========================================================================
# 2. Data Loading Tests
# =========================================================================


class TestLoadAll:
    def test_returns_multiindex_dataframe(self):
        with patch("scripts.commodity_futures_alpha.DataSourceContext") as MockDSC:
            mock_ds = MockDSC.get_data_source.return_value
            dates = pd.date_range("2024-01-01", periods=10, freq="B")
            df1 = pd.DataFrame(
                {
                    "open": 100,
                    "high": 110,
                    "low": 90,
                    "close": 105,
                    "volume": 1000,
                    "open_interest": 500,
                },
                index=dates,
            )
            df2 = df1.copy()
            mock_ds.get_commodity_futures_daily.side_effect = [df1, df2] + [
                pd.DataFrame()
            ] * 39
            with patch(
                "scripts.commodity_futures_alpha.COMMODITY_FUTURES_AKS_CODES",
                ["沪铜主连", "沪铝主连"],
            ):
                result = load_all(start="2024-01-01", end="2024-01-31")
                assert isinstance(result, pd.DataFrame)
                assert isinstance(result.index, pd.MultiIndex)
                assert result.index.names == ["date", "symbol"]
                assert result.index.get_level_values("symbol").nunique() == 2
                assert len(result) == 20

    def test_returns_empty_for_no_data(self):
        with patch("scripts.commodity_futures_alpha.DataSourceContext") as MockDSC:
            mock_ds = MockDSC.get_data_source.return_value
            mock_ds.get_commodity_futures_daily.return_value = pd.DataFrame()
            result = load_all(start="2024-01-01", end="2024-01-31")
            assert isinstance(result, pd.DataFrame)
            assert result.empty


# =========================================================================
# 3. Factor Computation Tests
# =========================================================================


def make_test_panel(n_dates=100, n_symbols=3):
    """Create a synthetic panel for factor computation testing."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    rows = []
    for sym_idx in range(n_symbols):
        base = 3000 + sym_idx * 500
        price = base + np.cumsum(rng.normal(0, 30, n_dates))
        for i, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "symbol": f"TestSym{sym_idx}",
                    "open": price[i] + rng.normal(0, 5),
                    "high": price[i] + abs(rng.normal(10, 8)),
                    "low": price[i] - abs(rng.normal(10, 8)),
                    "close": price[i],
                    "volume": abs(int(rng.normal(500_000, 100_000))),
                    "open_interest": abs(int(rng.normal(200_000, 50_000))),
                    "_source": "test",
                }
            )
    df = pd.DataFrame(rows).set_index(["date", "symbol"])
    df.index = pd.MultiIndex.from_tuples(df.index, names=["date", "symbol"])
    return df.sort_index()


class TestCompute:
    def test_returns_all_rows(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        assert len(result) == len(panel)

    def test_computes_base_return(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        assert "ret" in result.columns
        assert result["ret"].notna().sum() > 0

    def test_computes_momentum_factors(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        for w in [5, 10, 20, 60]:
            assert f"mom_{w}d" in result.columns

    def test_computes_oi_factors(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        assert "oi_chg_5d" in result.columns
        assert "vol_oi_ratio" in result.columns
        assert "oi_x_price" in result.columns
        assert "cum_oi_20d" in result.columns

    def test_computes_volatility_factors(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        for w in [10, 20, 60]:
            assert f"hist_vol_{w}d" in result.columns
        assert "atr_14" in result.columns
        assert "bb_width" in result.columns
        assert "bb_position" in result.columns

    def test_computes_cross_sectional(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        has_zscore = any("zscore" in c for c in result.columns)
        has_rank = any("_rank" in c for c in result.columns)
        assert has_zscore, "No zscore columns found"
        assert has_rank, "No rank columns found"

    def test_computes_price_vol_corr(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        assert "price_vol_corr_20d" in result.columns

    def test_computes_vwap(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        assert "vwap_deviation" in result.columns
        assert "vwap_trend" in result.columns

    def test_computes_obv_slope(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        assert "obv_slope_20d" in result.columns

    def test_computes_advanced_timing(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        assert "max_dd_20" in result.columns
        assert "up_down_ratio_20" in result.columns
        assert "consecutive_gain_5" in result.columns
        assert "hurst_20" in result.columns

    def test_no_inf_values(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        inf_count = np.isinf(result[numeric_cols]).sum().sum()
        assert inf_count == 0, f"Found {inf_count} inf values in numeric columns"

    def test_no_source_or_temp_cols_in_output(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        for bad in ("_typ_price", "_pv", "tr"):
            assert bad not in result.columns, f"Temp column {bad} leaked into output"

    def test_factor_count(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        exclude = {
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "open_interest",
            "_source",
            "ret",
            "tr",
            "date",
        }
        factors = [c for c in result.columns if c not in exclude]
        assert len(factors) >= 50, f"Only {len(factors)} factors, expected >= 50"

    def test_consistent_across_symbols(self):
        panel = make_test_panel(100, 3)
        result = compute(panel)
        result = result.reset_index()
        syms = result["symbol"].unique()
        for c in ["mom_20d", "atr_14", "bb_width"]:
            if c in result.columns:
                for sym in syms:
                    subset = result[result["symbol"] == sym][c]
                    assert subset.notna().sum() >= 2, (
                        f"{c} for {sym} has too few non-na"
                    )


# =========================================================================
# 4. Summarize Tests
# =========================================================================


class TestSummarize:
    def test_returns_dataframe(self):
        panel = make_test_panel(100, 3)
        factors = compute(panel)
        stats = summarize(factors)
        assert isinstance(stats, pd.DataFrame)
        assert "factor" in stats.columns
        assert "count" in stats.columns
        assert "mean" in stats.columns

    def test_coverage_between_0_and_1(self):
        panel = make_test_panel(100, 3)
        factors = compute(panel)
        stats = summarize(factors)
        for cov in stats["coverage"]:
            pct = float(cov.replace("%", ""))
            assert 0 <= pct <= 100


# =========================================================================
# 5. IC Evaluation Tests
# =========================================================================


class TestEvaluateIC:
    def test_returns_dataframe(self):
        panel = make_test_panel(100, 3)
        factors = compute(panel)
        ic_df = evaluate_ic(factors)
        assert isinstance(ic_df, pd.DataFrame)
        if not ic_df.empty:
            assert "factor" in ic_df.columns
            assert "ic_mean" in ic_df.columns

    def test_ic_range_reasonable(self):
        panel = make_test_panel(120, 10)
        factors = compute(panel)
        ic_df = evaluate_ic(factors)
        if not ic_df.empty:
            assert ic_df["ic_mean"].between(-1, 1).all()
            assert ic_df["ic_ir"].between(-10, 10).all()


# =========================================================================
# 6. Empty/Edge Case Tests
# =========================================================================


class TestEdgeCases:
    def test_empty_panel(self):
        empty = pd.DataFrame(
            index=pd.MultiIndex.from_tuples([], names=["date", "symbol"]),
            columns=["close", "open", "high", "low", "volume", "open_interest"],
            dtype=float,
        )
        result = compute(empty)
        assert isinstance(result, pd.DataFrame)

    def test_single_symbol_panel(self):
        """Panel with only 1 symbol should still compute some factors."""
        panel = make_test_panel(100, 1)
        result = compute(panel)
        assert "ret" in result.columns
        # cross-sectional rank requires > 1 symbol
        # but all other factors should work
        assert "mom_20d" in result.columns

    def test_few_dates_panel(self):
        """Very few dates: most factors should be NaN, no crash."""
        panel = make_test_panel(10, 3)
        result = compute(panel)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 30  # 10 dates × 3 symbols
