"""
Integration tests for the batch factor computation pipeline

Tests end-to-end batch compute pipeline components:
MAC ratios, ATR raw values, alias mapping,
BATCH_ALIAS_MAP consistency, and full mock pipeline.
"""

import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)


import numpy as np
import pandas as pd
import pytest
from analysis_v2.factors.commercial.batch_extension import (
    BATCH_ALIAS_MAP,
    apply_alias_mapping,
    compute_atr_raw_batch,
    compute_mac_ratios,
)


def _make_daily_data(n=300, symbols=None, seed=42):
    """Create synthetic daily OHLCV data for testing."""
    if symbols is None:
        symbols = ["000001.SZ", "000002.SZ"]
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    rows = []
    for sym in symbols:
        close = np.cumsum(np.random.normal(0, 1, n)) + 20
        for i, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "close": close[i],
                    "high": close[i] + abs(np.random.normal(0, 0.5)),
                    "low": close[i] - abs(np.random.normal(0, 0.5)),
                    "open": close[i] + np.random.normal(0, 0.3),
                    "volume": np.random.randint(1e6, 1e7),
                    "amount": np.random.uniform(1e7, 1e8),
                }
            )
    return pd.DataFrame(rows)


class TestMACRatios:
    """Test batch MAC ratio computation."""

    def setup_method(self):
        self.daily = _make_daily_data(
            n=250, symbols=["000001.SZ", "000002.SZ", "000003.SZ"]
        )

    def test_all_mac_columns_exist(self):
        result = compute_mac_ratios(self.daily)
        for name in ["MAC5", "MAC10", "MAC20", "MAC60", "MAC120"]:
            assert name in result, f"Missing MAC column: {name}"
        assert len(result) == 5

    def test_mac_values_reasonable(self):
        result = compute_mac_ratios(self.daily)
        for name in ["MAC5", "MAC10", "MAC20"]:
            mean_val = result[name].mean()
            assert 0.8 < mean_val < 1.2, f"{name} mean={mean_val:.4f} out of range"

    def test_mac120_first_119_values_nan(self):
        result = compute_mac_ratios(self.daily)
        mac120 = result["MAC120"]
        assert pd.isna(mac120.iloc[0:119]).all(), "First 119 values should be NaN"
        assert not pd.isna(mac120.iloc[119]), "Index 119 should be first valid value"

    def test_mac5_first_4_values_nan(self):
        result = compute_mac_ratios(self.daily)
        mac5 = result["MAC5"]
        assert pd.isna(mac5.iloc[0:4]).all(), "First 4 values should be NaN"
        assert not pd.isna(mac5.iloc[4]), "Index 4 should be first valid value"

    def test_mac_ratio_vectorized_same_as_individual(self):
        """Batch MAC ratios should match individual MAC function results."""
        from analysis_v2.factors.commercial.mac_ratio import compute_MAC5, compute_MAC10

        daily = self.daily.sort_values(["symbol", "date"])
        batch = compute_mac_ratios(daily)
        individual_5 = daily.groupby("symbol")["close"].transform(
            lambda x: compute_MAC5(x)
        )
        individual_10 = daily.groupby("symbol")["close"].transform(
            lambda x: compute_MAC10(x)
        )
        pd.testing.assert_series_equal(
            batch["MAC5"].fillna(0), individual_5.fillna(0), check_names=False
        )
        pd.testing.assert_series_equal(
            batch["MAC10"].fillna(0), individual_10.fillna(0), check_names=False
        )


class TestATRRawBatch:
    """Test batch ATR raw value computation."""

    def setup_method(self):
        self.daily = _make_daily_data(
            n=200, symbols=["000001.SZ", "000002.SZ", "000003.SZ"]
        )

    def test_atr_raw_columns_exist(self):
        result = compute_atr_raw_batch(self.daily)
        assert "ATR6_raw" in result, "Missing ATR6_raw"
        assert "ATR14_raw" in result, "Missing ATR14_raw"
        assert len(result) == 2

    def test_atr_raw_values_positive(self):
        result = compute_atr_raw_batch(self.daily)
        for name in ["ATR6_raw", "ATR14_raw"]:
            assert (result[name].dropna() > 0).all(), f"{name} has non-positive values"

    def test_atr_raw_first_value_nan(self):
        result = compute_atr_raw_batch(self.daily)
        assert pd.isna(result["ATR6_raw"].iloc[0])
        assert pd.isna(result["ATR14_raw"].iloc[0])

    def test_atr_raw_consistency_across_symbols(self):
        """Both symbols should produce ATR with same basic properties."""
        result = compute_atr_raw_batch(self.daily)
        atr6 = result["ATR6_raw"]
        atr14 = result["ATR14_raw"]
        assert atr6.notna().sum() > 5, "Should have many non-NaN values"
        assert atr14.notna().sum() > 5, "Should have many non-NaN values"

    def test_atr_raw_batch_matches_individual(self):
        """Batch ATR should match individual compute_atr_raw results."""
        from analysis_v2.factors.commercial.atr_raw import compute_atr_raw

        daily = self.daily.sort_values(["symbol", "date"])
        batch = compute_atr_raw_batch(daily)
        individual_6 = compute_atr_raw(daily, window=6)
        individual_14 = compute_atr_raw(daily, window=14)
        pd.testing.assert_series_equal(
            batch["ATR6_raw"].fillna(0), individual_6.fillna(0), check_names=False
        )
        pd.testing.assert_series_equal(
            batch["ATR14_raw"].fillna(0), individual_14.fillna(0), check_names=False
        )


class TestAliasMapping:
    """Test apply_alias_mapping function."""

    def setup_method(self):
        n = 50
        np.random.seed(42)
        self.df = pd.DataFrame(
            {
                "date": ["2024-01-01"] * n,
                "symbol": [f"sym_{i:03d}" for i in range(n)],
                "vol_5": np.random.randn(n),
                "vol_10": np.random.randn(n) + 0.1,
                "bias_5": np.random.randn(n) * 0.5,
                "bias_10": np.random.randn(n) * 0.3,
                "roc_12": np.random.randn(n) * 0.3,
                "trend": np.random.randn(n) * 0.1,
            }
        )

    def test_alias_creates_commercial_columns(self):
        result = apply_alias_mapping(self.df.copy())
        assert "VOL5" in result.columns, "Missing VOL5"
        assert "VOL10" in result.columns, "Missing VOL10"
        assert "BIAS5" in result.columns, "Missing BIAS5"
        assert "BIAS10" in result.columns, "Missing BIAS10"
        assert "ROC12" in result.columns, "Missing ROC12"

    def test_alias_values_match_original(self):
        result = apply_alias_mapping(self.df.copy())
        for col in ["vol_5", "vol_10", "bias_5", "bias_10", "roc_12"]:
            comm_name = BATCH_ALIAS_MAP[col]
            pd.testing.assert_series_equal(
                result[comm_name],
                result[col],
                check_names=False,
            )

    def test_alias_does_not_overwrite_existing_columns(self):
        df = self.df.copy()
        df["VOL5"] = 999.0
        result = apply_alias_mapping(df)
        assert (result["VOL5"] == 999.0).all(), "Should not overwrite existing column"

    def test_alias_skips_missing_source_columns(self):
        df = self.df.copy()
        df = df.drop(columns=["roc_12"])
        result = apply_alias_mapping(df)
        assert "ROC12" not in result.columns, "Should skip missing source columns"

    def test_alias_with_identity_mapping(self):
        """Identity mappings (same name) should just copy."""
        df = self.df.copy()
        df["bear_power"] = np.random.randn(len(df))
        result = apply_alias_mapping(df)
        assert "bear_power" in result.columns


class TestBATCHALIASMAPConsistency:
    """Verify BATCH_ALIAS_MAP is consistent with _BATCH_COMPUTABLE_FACTORS."""

    def test_all_alias_keys_in_batch_computable(self):
        """Every non-identity key in BATCH_ALIAS_MAP must exist in _BATCH_COMPUTABLE_FACTORS."""
        from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS

        missing = []
        for our_name, comm_name in BATCH_ALIAS_MAP.items():
            if our_name == comm_name:
                continue
            if our_name not in _BATCH_COMPUTABLE_FACTORS:
                missing.append((our_name, comm_name))
        assert not missing, (
            f"BATCH_ALIAS_MAP keys not found in _BATCH_COMPUTABLE_FACTORS: {missing}"
        )

    def test_commercial_names_in_batch_computable(self):
        """Commercial name values should be in the computable set."""
        from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS

        missing = []
        for our_name, comm_name in BATCH_ALIAS_MAP.items():
            if our_name != comm_name and comm_name not in _BATCH_COMPUTABLE_FACTORS:
                missing.append((our_name, comm_name))
        assert not missing, (
            f"Commercial names not in _BATCH_COMPUTABLE_FACTORS: {missing}"
        )

    def test_batch_extra_factors_are_computable(self):
        """Every BATCH_EXTRA_FACTORS entry must be in _BATCH_COMPUTABLE_FACTORS."""
        from analysis_v2.factors.commercial.batch_extension import BATCH_EXTRA_FACTORS

        from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS

        missing = [f for f in BATCH_EXTRA_FACTORS if f not in _BATCH_COMPUTABLE_FACTORS]
        assert not missing, (
            f"BATCH_EXTRA_FACTORS missing from _BATCH_COMPUTABLE_FACTORS: {missing}"
        )

    def test_all_identity_mappings_have_commented_notes(self):
        """Identity keys not in _BATCH_COMPUTABLE_FACTORS should be known exceptions."""
        from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS

        identity_missing = []
        for our_name, comm_name in BATCH_ALIAS_MAP.items():
            if our_name == comm_name and our_name not in _BATCH_COMPUTABLE_FACTORS:
                identity_missing.append(our_name)
        known_exceptions = {
            "circulating_market_cap",
            "market_cap",
            "natural_log_of_market_cap",
            "cube_of_size",
            "price_no_fq",
        }
        unexpected = [f for f in identity_missing if f not in known_exceptions]
        assert not unexpected, (
            f"Unexpected identity mappings missing from _BATCH_COMPUTABLE_FACTORS: {unexpected}"
        )


class TestFullMockPipeline:
    """End-to-end mock pipeline test combining all components."""

    def setup_method(self):
        self.daily = _make_daily_data(n=300, symbols=["000001.SZ", "000002.SZ"])

    def test_full_pipeline_output(self):
        """Run full compute pipeline and verify output DataFrame."""
        mac_ratios = compute_mac_ratios(self.daily)
        atr_raw = compute_atr_raw_batch(self.daily)
        result = self.daily[["date", "symbol"]].copy()
        for col in ["MAC5", "MAC10", "MAC20", "MAC60", "MAC120"]:
            result[col] = mac_ratios[col].values
        for col in ["ATR6_raw", "ATR14_raw"]:
            result[col] = atr_raw[col].values
        result["vol_5"] = self.daily.groupby("symbol")["volume"].transform(
            lambda x: x.rolling(5, min_periods=1).mean()
        )
        result["bias_5"] = (
            self.daily["close"]
            / self.daily.groupby("symbol")["close"].transform(
                lambda x: x.rolling(5).mean()
            )
            - 1
        ) * 100
        result = apply_alias_mapping(result)
        expected = {
            "MAC5",
            "MAC10",
            "MAC20",
            "MAC60",
            "MAC120",
            "ATR6_raw",
            "ATR14_raw",
            "VOL5",
            "BIAS5",
            "date",
            "symbol",
            "vol_5",
            "bias_5",
        }
        actual = set(result.columns)
        for col in expected:
            assert col in actual, f"Missing column: {col}"
        assert result["MAC5"].notna().sum() > 0, "MAC5 should have non-NaN values"
        assert (result["ATR6_raw"].dropna() > 0).all(), "ATR6_raw should be positive"
        assert 0.8 < result["MAC5"].mean() < 1.2, "MAC5 mean out of range"

    def test_pipeline_returns_expected_row_count(self):
        """Each symbol should have one row per trading day."""
        mac_ratios = compute_mac_ratios(self.daily)
        result = self.daily[["date", "symbol"]].copy()
        result["MAC5"] = mac_ratios["MAC5"].values
        n_symbols = self.daily["symbol"].nunique()
        n_dates = self.daily["date"].nunique()
        assert len(result) == n_symbols * n_dates, (
            f"Expected {n_symbols * n_dates} rows, got {len(result)}"
        )


class TestEdgeCases:
    """Edge case tests for batch extension functions."""

    def test_single_symbol(self):
        daily = _make_daily_data(n=150, symbols=["000001.SZ"])
        mac = compute_mac_ratios(daily)
        assert "MAC5" in mac
        assert mac["MAC5"].notna().sum() > 0
        atr = compute_atr_raw_batch(daily)
        assert "ATR6_raw" in atr
        atr6 = atr["ATR6_raw"]
        if isinstance(atr6, pd.DataFrame):
            atr6 = atr6.iloc[0]
        assert (atr6.dropna() > 0).all()

    def test_empty_dataframe(self):
        empty = pd.DataFrame(
            columns=[
                "date",
                "symbol",
                "close",
                "high",
                "low",
                "open",
                "volume",
                "amount",
            ]
        )
        mac = compute_mac_ratios(empty)
        for name in ["MAC5", "MAC10", "MAC20", "MAC60", "MAC120"]:
            assert name in mac
            assert len(mac[name]) == 0

    def test_nan_close_values(self):
        daily = _make_daily_data(n=100, symbols=["000001.SZ", "000002.SZ"])
        daily.loc[daily["symbol"] == "000002.SZ", "close"] = np.nan
        mac = compute_mac_ratios(daily)
        mask_2 = daily["symbol"] == "000002.SZ"
        assert mac["MAC5"][mask_2].isna().all(), "MAC5 should be NaN when close is NaN"

    def test_insufficient_data_returns_all_nan_for_long_windows(self):
        daily = _make_daily_data(n=10, symbols=["000001.SZ"])
        result = compute_mac_ratios(daily)
        assert result["MAC120"].isna().all(), (
            "MAC120 should be all NaN with only 10 days"
        )
        assert result["MAC5"].iloc[4:].notna().any(), (
            "MAC5 should have values from day 5"
        )

    def test_apply_alias_mapping_with_empty_df(self):
        result = apply_alias_mapping(pd.DataFrame())
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_atr_with_constant_prices(self):
        """ATR should converge to the high-low spread."""
        n = 100
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        rows = []
        for sym in ["000001.SZ", "000002.SZ"]:
            for d in dates:
                rows.append(
                    {
                        "date": d,
                        "symbol": sym,
                        "close": 20.0,
                        "high": 21.0,
                        "low": 19.0,
                        "open": 20.0,
                        "volume": 1e6,
                        "amount": 2e7,
                    }
                )
        daily = pd.DataFrame(rows)
        result = compute_atr_raw_batch(daily)
        assert abs(result["ATR6_raw"].dropna().mean() - 2.0) < 0.5
        assert abs(result["ATR14_raw"].dropna().mean() - 2.0) < 0.5

    def test_missing_high_low_columns(self):
        daily = _make_daily_data(n=50, symbols=["000001.SZ"])
        daily = daily.drop(columns=["high", "low"])
        with pytest.raises(KeyError):
            compute_atr_raw_batch(daily)

    def test_alias_mapping_with_all_identity_columns(self):
        cols = {
            "date",
            "symbol",
            "bear_power",
            "bull_power",
            "boll_up",
            "boll_down",
            "macdc",
            "bbic",
        }
        n = 10
        data = {
            c: (
                ["2024-01-01"] * n
                if c == "date"
                else [f"sym_{i}" for i in range(n)]
                if c == "symbol"
                else np.random.randn(n)
            )
            for c in cols
        }
        df = pd.DataFrame(data)
        result = apply_alias_mapping(df)
        assert "bear_power" in result.columns
        assert "bull_power" in result.columns

    def test_atr_raw_returns_series_with_matching_index(self):
        daily = _make_daily_data(n=100, symbols=["000001.SZ"])
        result = compute_atr_raw_batch(daily)
        atr6 = result["ATR6_raw"]
        if isinstance(atr6, pd.DataFrame):
            atr6 = atr6.iloc[0]
        assert len(atr6) == len(daily)
        assert atr6.index.tolist() == daily.index.tolist()
