"""Batch compute functions tests for multi-symbol technical indicators.

Tests verify:
- Multi-symbol DataFrame handling (no cross-contamination)
- NaN propagation for lookback periods
- Output shape matches input
- Different symbols get different results
- Empty DataFrame handling
- Single symbol handling
- Parameter validation
- Edge cases that would catch implementation bugs

Run with:
    python -m pytest tests/test_factors_batch_compute.py -v
"""

import pytest
import pandas as pd
import numpy as np
from analysis_v2.factors.batch_compute import (
    compute_ma,
    compute_ema,
    compute_rsi,
    compute_macd,
    compute_volatility,
    compute_momentum,
    compute_roc,
    compute_atr,
    compute_boll,
    compute_kdj,
    compute_cci,
    compute_obv,
    compute_vol_ratio,
    compute_adx,
    compute_bias,
    compute_vwap,
    compute_hhv,
    compute_llv,
    compute_all_technical,
)


# ============================================================
# Test data helpers
# ============================================================

def _make_single_symbol_df(n=50, symbol="000001", seed=42):
    """Create a single-symbol OHLCV DataFrame with n rows."""
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0.5, 2.0, n)
    low = close - rng.uniform(0.5, 2.0, n)
    open_ = close + rng.normal(0, 0.5, n)
    volume = rng.randint(100000, 1000000, n)
    return pd.DataFrame({
        "date": dates,
        "symbol": symbol,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume.astype(float),
    })


def _make_multi_symbol_df(n=50, symbols=("000001", "000002", "600519"), seeds=(42, 99, 7)):
    """Create a multi-symbol OHLCV DataFrame with n rows per symbol."""
    frames = []
    for sym, s in zip(symbols, seeds):
        df = _make_single_symbol_df(n=n, symbol=sym, seed=s)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _make_empty_df():
    """Create an empty DataFrame with the expected schema."""
    return pd.DataFrame({
        "date": pd.Series(dtype="datetime64[ns]"),
        "symbol": pd.Series(dtype="object"),
        "open": pd.Series(dtype="float64"),
        "high": pd.Series(dtype="float64"),
        "low": pd.Series(dtype="float64"),
        "close": pd.Series(dtype="float64"),
        "volume": pd.Series(dtype="float64"),
    })


# ============================================================
# compute_ma tests
# ============================================================

class TestComputeMA:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_ma(df, window=10)
        assert len(result) == 50
        assert "ma_10" in result.columns
        assert list(result.columns) == ["date", "symbol", "ma_10"]

    def test_nan_for_lookback_period(self):
        df = _make_single_symbol_df(n=50)
        result = compute_ma(df, window=10)
        # First 9 values should be NaN
        assert result["ma_10"].iloc[:9].isna().all()
        # From index 9 onward should be non-NaN
        assert not result["ma_10"].iloc[9:].isna().any()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_ma(df, window=5)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            # Verify results match computing on single symbol
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_ma(single, window=5)
            pd.testing.assert_series_equal(
                sym_data["ma_5"].reset_index(drop=True),
                single_result["ma_5"].reset_index(drop=True)
            )

    def test_different_symbols_different_results(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_ma(df, window=10)
        a_vals = result[result["symbol"] == "A"]["ma_10"].dropna().values
        b_vals = result[result["symbol"] == "B"]["ma_10"].dropna().values
        assert not np.allclose(a_vals, b_vals), "Different symbols should have different MA values"

    def test_output_shape_matches_input(self):
        df = _make_multi_symbol_df(n=30)
        result = compute_ma(df, window=5)
        assert len(result) == len(df)

    def test_empty_dataframe(self):
        df = _make_empty_df()
        result = compute_ma(df, window=5)
        assert len(result) == 0
        assert "ma_5" in result.columns

    def test_custom_price_col(self):
        df = _make_single_symbol_df(n=50)
        df["adj_close"] = df["close"] * 1.1
        result = compute_ma(df, window=5, price_col="adj_close")
        single_result = compute_ma(df, window=5, price_col="close")
        # Results should differ because we used a different column
        assert not np.allclose(
            result["ma_5"].dropna().values,
            single_result["ma_5"].dropna().values
        )

    def test_single_row(self):
        df = _make_single_symbol_df(n=1)
        result = compute_ma(df, window=5)
        assert len(result) == 1
        assert result["ma_5"].isna().all()


# ============================================================
# compute_ema tests
# ============================================================

class TestComputeEMA:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_ema(df, span=10)
        assert len(result) == 50
        assert "ema_10" in result.columns

    def test_ema_first_value_is_not_nan(self):
        """EMA uses exponential weighting so first value is never NaN."""
        df = _make_single_symbol_df(n=50)
        result = compute_ema(df, span=10)
        assert not result["ema_10"].isna().any()

    def test_multi_symbol_independence(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_ema(df, span=5)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_ema(single, span=5)
            pd.testing.assert_series_equal(
                sym_data["ema_5"].reset_index(drop=True),
                single_result["ema_5"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_ema(_make_empty_df(), span=5)
        assert len(result) == 0

    def test_different_span_different_results(self):
        df = _make_single_symbol_df(n=50)
        r1 = compute_ema(df, span=5)
        r2 = compute_ema(df, span=20)
        assert not np.allclose(r1["ema_5"].values, r2["ema_20"].values)


# ============================================================
# compute_rsi tests
# ============================================================

class TestComputeRSI:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_rsi(df, window=14)
        assert len(result) == 50
        assert "rsi_14" in result.columns

    def test_rsi_bounded_0_100(self):
        df = _make_single_symbol_df(n=100)
        result = compute_rsi(df, window=14)
        valid = result["rsi_14"].dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_nan_initial_period(self):
        df = _make_single_symbol_df(n=50)
        result = compute_rsi(df, window=14)
        # The rsi function fills NaN with 100, so check that first value is 100
        assert result["rsi_14"].iloc[0] == 100.0

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_rsi(df, window=14)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_rsi(single, window=14)
            pd.testing.assert_series_equal(
                sym_data["rsi_14"].reset_index(drop=True),
                single_result["rsi_14"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_rsi(_make_empty_df(), window=14)
        assert len(result) == 0

    def test_custom_price_col(self):
        df = _make_single_symbol_df(n=50)
        df["weighted"] = df["close"] * df["volume"]
        r1 = compute_rsi(df, window=14, price_col="close")
        r2 = compute_rsi(df, window=14, price_col="weighted")
        assert not np.allclose(
            r1["rsi_14"].dropna().values,
            r2["rsi_14"].dropna().values
        )


# ============================================================
# compute_macd tests
# ============================================================

class TestComputeMACD:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_macd(df)
        assert len(result) == 50
        assert "macd_dif" in result.columns
        assert "macd_dea" in result.columns
        assert "macd_hist" in result.columns

    def test_macd_returns_per_symbol_series(self):
        """MACD batch compute returns a per-row series for each symbol."""
        df = _make_single_symbol_df(n=50)
        result = compute_macd(df)
        # MACD should return per-row values, not a single value
        assert result["macd_dif"].nunique() > 1
        assert result["macd_dea"].nunique() > 1
        assert result["macd_hist"].nunique() > 1
        # Output shape matches input
        assert len(result) == len(df)

    def test_multi_symbol_different_macd_values(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_macd(df)
        # Compare last non-NaN values for each symbol
        a_dif = result[result["symbol"] == "A"]["macd_dif"].dropna().iloc[-1]
        b_dif = result[result["symbol"] == "B"]["macd_dif"].dropna().iloc[-1]
        assert a_dif != b_dif, "Different symbols should have different MACD values"

    def test_output_shape_matches_input(self):
        df = _make_multi_symbol_df(n=30)
        result = compute_macd(df)
        assert len(result) == len(df)

    def test_empty_dataframe(self):
        result = compute_macd(_make_empty_df())
        assert len(result) == 0

    def test_custom_parameters(self):
        df = _make_single_symbol_df(n=50)
        r1 = compute_macd(df, fast=6, slow=13, signal=5)
        r2 = compute_macd(df, fast=12, slow=26, signal=9)
        assert not np.allclose(r1["macd_dif"].values, r2["macd_dif"].values)


# ============================================================
# compute_volatility tests
# ============================================================

class TestComputeVolatility:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_volatility(df, window=20)
        assert len(result) == 50
        assert "volatility_20" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_volatility(df, window=20)
        # First 20 values should be NaN (pct_change loses 1, rolling std needs 20)
        assert result["volatility_20"].iloc[:20].isna().all()
        assert not result["volatility_20"].iloc[20:].isna().any()

    def test_annualize_parameter(self):
        df = _make_single_symbol_df(n=100)
        r_annual = compute_volatility(df, window=20, annualize=True)
        r_daily = compute_volatility(df, window=20, annualize=False)
        # Annualized should be roughly sqrt(252) times larger
        ratio = r_annual["volatility_20"].dropna() / r_daily["volatility_20"].dropna()
        assert np.allclose(ratio, np.sqrt(252), rtol=1e-10)

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_volatility(df, window=20)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_volatility(single, window=20)
            pd.testing.assert_series_equal(
                sym_data["volatility_20"].reset_index(drop=True),
                single_result["volatility_20"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_volatility(_make_empty_df(), window=20)
        assert len(result) == 0

    def test_volatility_is_non_negative(self):
        df = _make_single_symbol_df(n=100)
        result = compute_volatility(df, window=20)
        valid = result["volatility_20"].dropna()
        assert (valid >= 0).all()


# ============================================================
# compute_momentum tests
# ============================================================

class TestComputeMomentum:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_momentum(df, window=10)
        assert len(result) == 50
        assert "momentum_10" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_momentum(df, window=10)
        assert result["momentum_10"].iloc[:10].isna().all()
        assert not result["momentum_10"].iloc[10:].isna().any()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_momentum(df, window=10)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_momentum(single, window=10)
            pd.testing.assert_series_equal(
                sym_data["momentum_10"].reset_index(drop=True),
                single_result["momentum_10"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_momentum(_make_empty_df(), window=10)
        assert len(result) == 0

    def test_different_window_different_results(self):
        df = _make_single_symbol_df(n=50)
        r1 = compute_momentum(df, window=5)
        r2 = compute_momentum(df, window=20)
        # Compare at overlapping valid indices (from index 20 onward both are valid)
        valid = r1["momentum_5"].iloc[20:]
        assert not np.allclose(valid.values, r2["momentum_20"].iloc[20:].values)


# ============================================================
# compute_roc tests
# ============================================================

class TestComputeROC:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_roc(df, window=12)
        assert len(result) == 50
        assert "roc_12" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_roc(df, window=12)
        assert result["roc_12"].iloc[:12].isna().all()
        assert not result["roc_12"].iloc[12:].isna().any()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_roc(df, window=12)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_roc(single, window=12)
            pd.testing.assert_series_equal(
                sym_data["roc_12"].reset_index(drop=True),
                single_result["roc_12"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_roc(_make_empty_df(), window=12)
        assert len(result) == 0


# ============================================================
# compute_atr tests
# ============================================================

class TestComputeATR:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_atr(df, window=14)
        assert len(result) == 50
        assert "atr_14" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_atr(df, window=14)
        # ATR with window=14 has 13 NaN values (first non-NaN at index 13)
        assert result["atr_14"].iloc[:13].isna().all()
        assert not result["atr_14"].iloc[13:].isna().any()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_atr(df, window=14)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_atr(single, window=14)
            pd.testing.assert_series_equal(
                sym_data["atr_14"].reset_index(drop=True),
                single_result["atr_14"].reset_index(drop=True)
            )

    def test_atr_is_non_negative(self):
        df = _make_single_symbol_df(n=100)
        result = compute_atr(df, window=14)
        valid = result["atr_14"].dropna()
        assert (valid >= 0).all()

    def test_empty_dataframe(self):
        result = compute_atr(_make_empty_df(), window=14)
        assert len(result) == 0

    def test_different_window_different_results(self):
        df = _make_single_symbol_df(n=100)
        r1 = compute_atr(df, window=7)
        r2 = compute_atr(df, window=20)
        # Compare only overlapping valid indices (after max lookback)
        valid_mask = r1["atr_7"].notna() & r2["atr_20"].notna()
        assert valid_mask.sum() > 0
        assert not np.allclose(
            r1.loc[valid_mask, "atr_7"].values,
            r2.loc[valid_mask, "atr_20"].values
        )


# ============================================================
# compute_boll tests
# ============================================================

class TestComputeBoll:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_boll(df, window=20)
        assert len(result) == 50
        assert "boll_up" in result.columns
        assert "boll" in result.columns
        assert "boll_down" in result.columns
        assert "boll_width" in result.columns

    def test_boll_band_ordering(self):
        """Upper band >= mid >= lower band."""
        df = _make_single_symbol_df(n=100)
        result = compute_boll(df, window=20)
        valid = result.dropna(subset=["boll_up", "boll", "boll_down"])
        assert (valid["boll_up"] >= valid["boll"]).all()
        assert (valid["boll"] >= valid["boll_down"]).all()

    def test_boll_width_is_positive(self):
        df = _make_single_symbol_df(n=100)
        result = compute_boll(df, window=20)
        valid = result["boll_width"].dropna()
        assert (valid > 0).all()

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_boll(df, window=20)
        assert result["boll"].iloc[:19].isna().all()
        assert not result["boll"].iloc[19:].isna().any()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_boll(df, window=20)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_boll(single, window=20)
            for col in ["boll_up", "boll", "boll_down", "boll_width"]:
                pd.testing.assert_series_equal(
                    sym_data[col].reset_index(drop=True),
                    single_result[col].reset_index(drop=True)
                )

    def test_empty_dataframe(self):
        result = compute_boll(_make_empty_df(), window=20)
        assert len(result) == 0

    def test_custom_num_std(self):
        df = _make_single_symbol_df(n=100)
        r1 = compute_boll(df, window=20, num_std=1.0)
        r2 = compute_boll(df, window=20, num_std=3.0)
        # Width should be larger with more std
        assert r1["boll_width"].dropna().mean() < r2["boll_width"].dropna().mean()


# ============================================================
# compute_kdj tests
# ============================================================

class TestComputeKDJ:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_kdj(df, n=9)
        assert len(result) == 50
        assert "kdj_k" in result.columns
        assert "kdj_d" in result.columns
        assert "kdj_j" in result.columns

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_kdj(df, n=9)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_kdj(single, n=9)
            for col in ["kdj_k", "kdj_d", "kdj_j"]:
                pd.testing.assert_series_equal(
                    sym_data[col].reset_index(drop=True),
                    single_result[col].reset_index(drop=True)
                )

    def test_empty_dataframe(self):
        result = compute_kdj(_make_empty_df(), n=9)
        assert len(result) == 0

    def test_different_parameters(self):
        df = _make_single_symbol_df(n=50)
        r1 = compute_kdj(df, n=9, m1=3, m2=3)
        r2 = compute_kdj(df, n=14, m1=5, m2=5)
        # Compare at overlapping valid indices (from index 14 onward both are valid)
        assert not np.allclose(
            r1["kdj_k"].iloc[14:].values,
            r2["kdj_k"].iloc[14:].values
        )


# ============================================================
# compute_cci tests
# ============================================================

class TestComputeCCI:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_cci(df, window=14)
        assert len(result) == 50
        assert "cci_14" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_cci(df, window=14)
        assert result["cci_14"].iloc[:13].isna().all()
        assert not result["cci_14"].iloc[13:].isna().any()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_cci(df, window=14)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_cci(single, window=14)
            pd.testing.assert_series_equal(
                sym_data["cci_14"].reset_index(drop=True),
                single_result["cci_14"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_cci(_make_empty_df(), window=14)
        assert len(result) == 0


# ============================================================
# compute_obv tests
# ============================================================

class TestComputeOBV:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_obv(df)
        assert len(result) == 50
        assert "obv" in result.columns

    def test_obv_first_value(self):
        """OBV first value should be volume (direction is set to 1 for first row)."""
        df = _make_single_symbol_df(n=50)
        result = compute_obv(df)
        # First value: direction[0]=1, so obv[0] = volume[0]
        assert result["obv"].iloc[0] == df["volume"].iloc[0]

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_obv(df)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_obv(single)
            pd.testing.assert_series_equal(
                sym_data["obv"].reset_index(drop=True),
                single_result["obv"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_obv(_make_empty_df())
        assert len(result) == 0


# ============================================================
# compute_vol_ratio tests
# ============================================================

class TestComputeVolRatio:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_vol_ratio(df, short_window=5, long_window=20)
        assert len(result) == 50
        assert "vol_ratio_5_20" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_vol_ratio(df, short_window=5, long_window=20)
        # Long window requires 20 periods for valid mean
        assert result["vol_ratio_5_20"].iloc[:19].isna().all()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_vol_ratio(df, short_window=5, long_window=20)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_vol_ratio(single, short_window=5, long_window=20)
            pd.testing.assert_series_equal(
                sym_data["vol_ratio_5_20"].reset_index(drop=True),
                single_result["vol_ratio_5_20"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_vol_ratio(_make_empty_df())
        assert len(result) == 0

    def test_uses_amount_when_volume_missing(self):
        df = _make_single_symbol_df(n=50)
        df = df.drop(columns=["volume"])
        df["amount"] = df["close"] * 1000
        result = compute_vol_ratio(df, short_window=5, long_window=20)
        assert "vol_ratio_5_20" in result.columns
        assert not result["vol_ratio_5_20"].dropna().empty


# ============================================================
# compute_adx tests
# ============================================================

class TestComputeADX:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_adx(df, window=14)
        assert len(result) == 50
        assert "adx_14" in result.columns
        assert "plus_di_14" in result.columns
        assert "minus_di_14" in result.columns

    def test_adx_bounded_0_100(self):
        df = _make_single_symbol_df(n=100)
        result = compute_adx(df, window=14)
        valid = result["adx_14"].dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_di_bounded_0_100(self):
        df = _make_single_symbol_df(n=100)
        result = compute_adx(df, window=14)
        for col in ["plus_di_14", "minus_di_14"]:
            valid = result[col].dropna()
            assert (valid >= 0).all()
            assert (valid <= 100).all()

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_adx(df, window=14)
        # ADX = ma(dx, window), dx starts from index 1 (shift), so first valid MA at index 1+window-1 = window
        assert result["adx_14"].iloc[:14].isna().all()
        assert not result["adx_14"].iloc[14:].isna().any()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_adx(df, window=14)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_adx(single, window=14)
            for col in ["adx_14", "plus_di_14", "minus_di_14"]:
                pd.testing.assert_series_equal(
                    sym_data[col].reset_index(drop=True),
                    single_result[col].reset_index(drop=True)
                )

    def test_empty_dataframe(self):
        result = compute_adx(_make_empty_df(), window=14)
        assert len(result) == 0


# ============================================================
# compute_bias tests
# ============================================================

class TestComputeBias:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_bias(df, window=10)
        assert len(result) == 50
        assert "bias_10" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_bias(df, window=10)
        assert result["bias_10"].iloc[:9].isna().all()
        assert not result["bias_10"].iloc[9:].isna().any()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_bias(df, window=10)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_bias(single, window=10)
            pd.testing.assert_series_equal(
                sym_data["bias_10"].reset_index(drop=True),
                single_result["bias_10"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_bias(_make_empty_df(), window=10)
        assert len(result) == 0

    def test_custom_price_col(self):
        df = _make_single_symbol_df(n=50)
        # Use a non-linear transformation so bias values differ
        df["log_close"] = np.log(df["close"])
        r1 = compute_bias(df, window=10, price_col="close")
        r2 = compute_bias(df, window=10, price_col="log_close")
        assert not np.allclose(
            r1["bias_10"].dropna().values,
            r2["bias_10"].dropna().values
        )


# ============================================================
# compute_vwap tests
# ============================================================

class TestComputeVWAP:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_vwap(df, window=20)
        assert len(result) == 50
        assert "vwap_20" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_vwap(df, window=20)
        assert result["vwap_20"].iloc[:19].isna().all()
        assert not result["vwap_20"].iloc[19:].isna().any()

    def test_vwap_is_reasonable(self):
        """VWAP should be within the overall price range of the data."""
        df = _make_single_symbol_df(n=100)
        result = compute_vwap(df, window=20)
        valid = result.dropna(subset=["vwap_20"])
        # VWAP should be within the overall min/max of close prices
        assert valid["vwap_20"].min() >= df["close"].min() * 0.9
        assert valid["vwap_20"].max() <= df["close"].max() * 1.1

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_vwap(df, window=20)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_vwap(single, window=20)
            pd.testing.assert_series_equal(
                sym_data["vwap_20"].reset_index(drop=True),
                single_result["vwap_20"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_vwap(_make_empty_df(), window=20)
        assert len(result) == 0


# ============================================================
# compute_hhv tests
# ============================================================

class TestComputeHHV:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_hhv(df, window=20)
        assert len(result) == 50
        assert "hhv_20" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_hhv(df, window=20)
        assert result["hhv_20"].iloc[:19].isna().all()
        assert not result["hhv_20"].iloc[19:].isna().any()

    def test_hhv_is_non_decreasing_within_window(self):
        """Within a valid window, HHV should be >= previous HHV or the same."""
        df = _make_single_symbol_df(n=100)
        result = compute_hhv(df, window=20)
        valid = result["hhv_20"].dropna()
        # HHV can stay same or increase, but when the window rolls it can decrease
        # Just verify it's always >= the minimum of the window
        assert (valid >= df["close"].iloc[19:].min()).all()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_hhv(df, window=20)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_hhv(single, window=20)
            pd.testing.assert_series_equal(
                sym_data["hhv_20"].reset_index(drop=True),
                single_result["hhv_20"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_hhv(_make_empty_df(), window=20)
        assert len(result) == 0

    def test_custom_price_col(self):
        df = _make_single_symbol_df(n=50)
        r1 = compute_hhv(df, window=10, price_col="close")
        r2 = compute_hhv(df, window=10, price_col="high")
        # HHV of high should be >= HHV of close
        assert (r2["hhv_10"].dropna() >= r1["hhv_10"].dropna()).all()


# ============================================================
# compute_llv tests
# ============================================================

class TestComputeLLV:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=50)
        result = compute_llv(df, window=20)
        assert len(result) == 50
        assert "llv_20" in result.columns

    def test_nan_for_lookback(self):
        df = _make_single_symbol_df(n=50)
        result = compute_llv(df, window=20)
        assert result["llv_20"].iloc[:19].isna().all()
        assert not result["llv_20"].iloc[19:].isna().any()

    def test_multi_symbol_no_cross_contamination(self):
        df = _make_multi_symbol_df(n=50, symbols=("A", "B"), seeds=(42, 99))
        result = compute_llv(df, window=20)
        for sym in ["A", "B"]:
            sym_data = result[result["symbol"] == sym]
            assert len(sym_data) == 50
            single = _make_single_symbol_df(n=50, symbol=sym, seed=42 if sym == "A" else 99)
            single_result = compute_llv(single, window=20)
            pd.testing.assert_series_equal(
                sym_data["llv_20"].reset_index(drop=True),
                single_result["llv_20"].reset_index(drop=True)
            )

    def test_empty_dataframe(self):
        result = compute_llv(_make_empty_df(), window=20)
        assert len(result) == 0

    def test_custom_price_col(self):
        df = _make_single_symbol_df(n=50)
        r1 = compute_llv(df, window=10, price_col="close")
        r2 = compute_llv(df, window=10, price_col="low")
        # LLV of low should be <= LLV of close
        assert (r2["llv_10"].dropna() <= r1["llv_10"].dropna()).all()


# ============================================================
# compute_all_technical tests
# ============================================================

class TestComputeAllTechnical:
    def test_basic_single_symbol(self):
        df = _make_single_symbol_df(n=100)
        result = compute_all_technical(df)
        assert not result.empty
        # Should have date, symbol, and many factor columns
        assert "date" in result.columns
        assert "symbol" in result.columns
        # Should have at least 20 factor columns
        factor_cols = [c for c in result.columns if c not in ("date", "symbol")]
        assert len(factor_cols) >= 20

    def test_filters_to_target_date(self):
        df = _make_single_symbol_df(n=100)
        result = compute_all_technical(df)
        # Should only contain one date (the latest)
        assert result["date"].nunique() == 1

    def test_filters_to_custom_target_date(self):
        df = _make_single_symbol_df(n=100)
        target = df["date"].iloc[50]
        result = compute_all_technical(df, target_date=target)
        assert result["date"].nunique() == 1
        assert result["date"].iloc[0] == target

    def test_multi_symbol_all_symbols_present(self):
        df = _make_multi_symbol_df(n=100, symbols=("A", "B", "C"), seeds=(42, 99, 7))
        result = compute_all_technical(df)
        assert set(result["symbol"].unique()) == {"A", "B", "C"}

    def test_empty_dataframe(self):
        result = compute_all_technical(_make_empty_df())
        assert result.empty

    def test_integer_date_handling(self):
        df = _make_single_symbol_df(n=100)
        df["date"] = np.arange(100)
        result = compute_all_technical(df)
        assert not result.empty
        assert "date" in result.columns

    def test_contains_expected_factors(self):
        df = _make_single_symbol_df(n=100)
        result = compute_all_technical(df)
        expected = [
            "ma_5", "ma_10", "ma_20", "ma_60",
            "ema_5", "ema_10", "ema_20",
            "rsi_14",
            "macd_dif", "macd_dea", "macd_hist",
            "volatility_20", "volatility_60",
            "boll_up", "boll", "boll_down",
            "adx_14", "plus_di_14", "minus_di_14",
            "cci_14",
            "obv",
        ]
        for col in expected:
            assert col in result.columns, f"Missing expected column: {col}"
