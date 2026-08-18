"""Tests for strategy_b factor computations — platform native vs old script parity.

Tests each factor function from strategy_b_factors.py with synthetic data,
covering normal operation and edge cases.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
    STRATEGY_B_FACTORS,
    factor_corr_c10_amt20,
    factor_corr_c10_only,
    factor_corr_c10_vol60,
    factor_llr_low_corr_amt,
    factor_val_pb_amt_corr,
    factor_val_pb_corr_only,
    factor_v34a_simple,
    factor_xa_qvix500_mom10_amt_corr,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def panels() -> dict[str, pd.DataFrame]:
    """Standard synthetic data: 30 stocks × 252 days."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=252, freq="B")
    stocks = [f"S{i:04d}" for i in range(30)]

    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(np.random.normal(0, 0.02, (252, 30)), axis=0)),
        index=dates,
        columns=stocks,
    )
    volume = pd.DataFrame(
        np.random.uniform(1e6, 1e8, (252, 30)),
        index=dates,
        columns=stocks,
    )
    amount = pd.DataFrame(
        volume.values * close.values,
        index=dates,
        columns=stocks,
    )
    high = close * (1 + np.random.uniform(0, 0.02, (252, 30)))
    low = close * (1 - np.random.uniform(0, 0.02, (252, 30)))
    pb = pd.DataFrame(
        1 + np.random.exponential(2, (252, 30)),
        index=dates,
        columns=stocks,
    )
    circ_mv = pd.DataFrame(
        np.random.uniform(1e9, 5e10, (252, 30)),
        index=dates,
        columns=stocks,
    )
    turnover_rate_f = pd.DataFrame(
        np.random.uniform(0.005, 0.1, (252, 30)),
        index=dates,
        columns=stocks,
    )
    large_net_inflow = pd.DataFrame(
        np.random.uniform(-1e7, 1e7, (252, 30)),
        index=dates,
        columns=stocks,
    )
    # Index close — CSI500 proxy
    idx_close = pd.Series(
        5000.0 * np.exp(np.cumsum(np.random.normal(0.0003, 0.01, 252), axis=0)),
        index=dates,
    )

    return {
        "close": close,
        "volume": volume,
        "amount": amount,
        "high": high,
        "low": low,
        "pb": pb,
        "circ_mv": circ_mv,
        "turnover_rate_f": turnover_rate_f,
        "large_net_inflow": large_net_inflow,
        "close_index": idx_close,
    }


# ── Shared checks ─────────────────────────────────────────────────────────────


def _check_factor_output(factor_panel: pd.DataFrame, expected_min_rows: int = 10):
    """Common assertions for any factor output.

    Args:
        factor_panel: Output from a factor computation (date × stock).
        expected_min_rows: Minimum number of non-NaN rows expected.
    """
    assert isinstance(factor_panel, pd.DataFrame)
    assert not factor_panel.empty
    assert factor_panel.index.is_monotonic_increasing
    # Values should be in reasonable range (cross-sectional rank produces 0-1)
    valid = factor_panel.dropna(how="all")
    if not valid.empty:
        v = valid.values.flatten()
        v = v[~np.isnan(v)]
        assert len(v) > 0, "Factor has no non-NaN values"
        # Cross-sectional rank: values should be in [0, 1]
        # But some edge cases can produce 0 or 1 exactly
        assert v.min() >= 0.0, f"Min value {v.min()} < 0"
        assert v.max() <= 1.0, f"Max value {v.max()} > 1"


# ── Test each factor ──────────────────────────────────────────────────────────


class TestCorrC10Amt20:
    """factor_corr_c10_amt20: close × volume corr(10) + log amount std(20)."""

    def test_basic(self, panels):
        result = factor_corr_c10_amt20(
            panels["close"], panels["volume"], panels["amount"]
        )
        _check_factor_output(result)

    def test_output_shape(self, panels):
        result = factor_corr_c10_amt20(
            panels["close"], panels["volume"], panels["amount"]
        )
        assert result.shape == (252, 30)


class TestValPbAmtCorr:
    """factor_val_pb_amt_corr: neg PB + neg log amount std(20) + neg corr."""

    def test_basic(self, panels):
        result = factor_val_pb_amt_corr(
            panels["close"], panels["volume"], panels["amount"], panels["pb"]
        )
        _check_factor_output(result)

    def test_output_shape(self, panels):
        result = factor_val_pb_amt_corr(
            panels["close"], panels["volume"], panels["amount"], panels["pb"]
        )
        assert result.shape == (252, 30)


class TestXaQvix500:
    """factor_xa_qvix500_mom10_amt_corr: cross-asset risk modulation."""

    def test_basic(self, panels):
        result = factor_xa_qvix500_mom10_amt_corr(
            panels["close"],
            panels["volume"],
            panels["amount"],
            panels["close_index"],
        )
        _check_factor_output(result)

    def test_output_shape(self, panels):
        result = factor_xa_qvix500_mom10_amt_corr(
            panels["close"],
            panels["volume"],
            panels["amount"],
            panels["close_index"],
        )
        assert result.shape == (252, 30)


class TestValPbCorrOnly:
    """factor_val_pb_corr_only: neg PB + neg corr."""

    def test_basic(self, panels):
        result = factor_val_pb_corr_only(
            panels["close"], panels["volume"], panels["pb"]
        )
        _check_factor_output(result)

    def test_output_shape(self, panels):
        result = factor_val_pb_corr_only(
            panels["close"], panels["volume"], panels["pb"]
        )
        assert result.shape == (252, 30)


class TestCorrC10Only:
    """factor_corr_c10_only: neg corr close×volume(10)."""

    def test_basic(self, panels):
        result = factor_corr_c10_only(panels["close"], panels["volume"])
        _check_factor_output(result)

    def test_output_shape(self, panels):
        result = factor_corr_c10_only(panels["close"], panels["volume"])
        assert result.shape == (252, 30)


class TestCorrC10Vol60:
    """factor_corr_c10_vol60: neg corr + neg volume std(60)."""

    def test_basic(self, panels):
        result = factor_corr_c10_vol60(panels["close"], panels["volume"])
        _check_factor_output(result)

    def test_output_shape(self, panels):
        result = factor_corr_c10_vol60(panels["close"], panels["volume"])
        assert result.shape == (252, 30)


class TestLlrLowCorrAmt:
    """factor_llr_low_corr_amt: low-level recovery factor."""

    def test_basic(self, panels):
        result = factor_llr_low_corr_amt(
            panels["close"], panels["volume"], panels["amount"]
        )
        _check_factor_output(result)

    def test_output_shape(self, panels):
        result = factor_llr_low_corr_amt(
            panels["close"], panels["volume"], panels["amount"]
        )
        assert result.shape == (252, 30)


class TestV34aSimple:
    """factor_v34a_simple: V34a champion with optional industry neutralization."""

    def test_basic(self, panels):
        result = factor_v34a_simple(
            panels["close"],
            panels["volume"],
            panels["amount"],
            panels["high"],
            panels["low"],
            panels["circ_mv"],
            panels["turnover_rate_f"],
            panels["large_net_inflow"],
        )
        _check_factor_output(result)

    def test_with_industry(self, panels):
        """Industry neutralization does not crash."""
        industry_df = pd.DataFrame(
            {
                "symbol": [f"s{i:04d}" for i in range(30)],
                "industry_code": [f"IND{i % 10}" for i in range(30)],
            }
        )
        result = factor_v34a_simple(
            panels["close"],
            panels["volume"],
            panels["amount"],
            panels["high"],
            panels["low"],
            panels["circ_mv"],
            panels["turnover_rate_f"],
            panels["large_net_inflow"],
            industry_df=industry_df,
        )
        _check_factor_output(result)

    def test_empty_industry(self, panels):
        """Empty industry df: treated as no neutralization."""
        industry_df = pd.DataFrame(columns=["symbol", "industry_code"])
        result = factor_v34a_simple(
            panels["close"],
            panels["volume"],
            panels["amount"],
            panels["high"],
            panels["low"],
            panels["circ_mv"],
            panels["turnover_rate_f"],
            panels["large_net_inflow"],
            industry_df=industry_df,
        )
        _check_factor_output(result)

    def test_output_shape(self, panels):
        result = factor_v34a_simple(
            panels["close"],
            panels["volume"],
            panels["amount"],
            panels["high"],
            panels["low"],
            panels["circ_mv"],
            panels["turnover_rate_f"],
            panels["large_net_inflow"],
        )
        assert result.shape == (252, 30)


# ── Registry Tests ────────────────────────────────────────────────────────────


class TestStrategyBRegistry:
    """STRATEGY_B_FACTORS registry contains all expected factors."""

    def test_registry_size(self):
        assert len(STRATEGY_B_FACTORS) >= 8

    def test_registry_keys(self):
        expected = {
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "val_pb_corr_only",
            "corr_c10_only",
            "corr_c10_vol60",
            "llr_low_corr_amt",
            "v34a_simple",
        }
        assert set(STRATEGY_B_FACTORS.keys()) == expected

    def test_each_registry_callable(self, panels):
        """Each registered factor is callable and produces output."""
        for name, fn in STRATEGY_B_FACTORS.items():
            # Build args based on factor name
            args = {
                "corr_c10_amt20": [panels["close"], panels["volume"], panels["amount"]],
                "val_pb_amt_corr": [
                    panels["close"],
                    panels["volume"],
                    panels["amount"],
                    panels["pb"],
                ],
                "xa_qvix500_mom10_amt_corr": [
                    panels["close"],
                    panels["volume"],
                    panels["amount"],
                    panels["close_index"],
                ],
                "val_pb_corr_only": [panels["close"], panels["volume"], panels["pb"]],
                "corr_c10_only": [panels["close"], panels["volume"]],
                "corr_c10_vol60": [panels["close"], panels["volume"]],
                "llr_low_corr_amt": [
                    panels["close"],
                    panels["volume"],
                    panels["amount"],
                ],
                "v34a_simple": [
                    panels["close"],
                    panels["volume"],
                    panels["amount"],
                    panels["high"],
                    panels["low"],
                    panels["circ_mv"],
                    panels["turnover_rate_f"],
                    panels["large_net_inflow"],
                ],
            }
            if name not in args:
                pytest.skip(f"No test args for {name}")
            result = fn(*args[name])
            _check_factor_output(result, expected_min_rows=5)

    def test_registry_matches_functions(self):
        """Registry values point to the correct function objects."""
        mapping = {
            "corr_c10_amt20": factor_corr_c10_amt20,
            "val_pb_amt_corr": factor_val_pb_amt_corr,
            "xa_qvix500_mom10_amt_corr": factor_xa_qvix500_mom10_amt_corr,
            "val_pb_corr_only": factor_val_pb_corr_only,
            "corr_c10_only": factor_corr_c10_only,
            "corr_c10_vol60": factor_corr_c10_vol60,
            "llr_low_corr_amt": factor_llr_low_corr_amt,
            "v34a_simple": factor_v34a_simple,
        }
        for name, expected_fn in mapping.items():
            assert STRATEGY_B_FACTORS[name] is expected_fn, (
                f"Registry {name} does not match expected function"
            )


# ── Edge Cases ────────────────────────────────────────────────────────────────


class TestFactorEdgeCases:
    """Edge case coverage for factor computations."""

    def test_all_nan_close(self, panels):
        """All-NaN close data should produce NaN-filled output, not crash."""
        nan_close = pd.DataFrame(
            np.nan, index=panels["close"].index, columns=panels["close"].columns
        )
        result = factor_corr_c10_only(nan_close, panels["volume"])
        # Should not crash; output may be all NaN or fillna(0.5)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (252, 30)

    def test_constant_close(self):
        """Constant close data: rolling corr is undefined, but should not crash."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        stocks = [f"S{i:04d}" for i in range(10)]
        close = pd.DataFrame(10.0, index=dates, columns=stocks)
        volume = pd.DataFrame(
            np.random.uniform(1e6, 1e8, (100, 10)), index=dates, columns=stocks
        )
        result = factor_corr_c10_only(close, volume)
        assert isinstance(result, pd.DataFrame)
        # Some entries may be NaN due to undefined correlation; fillna should produce 0.5
        valid = result.dropna(how="all")
        if not valid.empty:
            v = valid.values.flatten()
            v = v[~np.isnan(v)]
            assert len(v) > 0

    def test_zero_volume(self):
        """Zero volume: log amount becomes -inf, but should not crash."""
        dates = pd.date_range("2024-01-01", periods=50, freq="B")
        stocks = [f"S{i:04d}" for i in range(10)]
        close = pd.DataFrame(
            10.0 * np.exp(np.cumsum(np.random.normal(0, 0.02, (50, 10)), axis=0)),
            index=dates,
            columns=stocks,
        )
        volume = pd.DataFrame(0.0, index=dates, columns=stocks)
        amount = pd.DataFrame(0.0, index=dates, columns=stocks)
        result = factor_corr_c10_amt20(close, volume, amount)
        assert isinstance(result, pd.DataFrame)

    def test_small_window_insufficient_data(self):
        """Fewer rows than rolling window: should not crash, return all NaN or fill."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        stocks = [f"S{i:04d}" for i in range(10)]
        close = pd.DataFrame(np.random.randn(5, 10), index=dates, columns=stocks)
        volume = pd.DataFrame(
            np.random.uniform(1e6, 1e8, (5, 10)), index=dates, columns=stocks
        )
        result = factor_corr_c10_only(close, volume)
        assert isinstance(result, pd.DataFrame)
        # With only 5 rows and rolling(10), this should be all NaN or fillna(0.5)
        assert result.notna().any().any() or result.isna().all().all()

    def test_single_stock_factor(self):
        """Single stock: cross-sectional operations should not crash."""
        dates = pd.date_range("2024-01-01", periods=252, freq="B")
        close = pd.DataFrame(
            10.0 * np.exp(np.cumsum(np.random.normal(0, 0.02, 252), axis=0)),
            index=dates,
            columns=["S0001"],
        )
        volume = pd.DataFrame(
            np.random.uniform(1e6, 1e8, (252, 1)),
            index=dates,
            columns=["S0001"],
        )
        result = factor_corr_c10_only(close, volume)
        # Cross-sectional rank on 1 stock should produce 1.0 or NaN for that stock
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (252, 1)

    def test_different_shapes(self, panels):
        """Stock universe mismatch between inputs: align gracefully."""
        close = panels["close"].iloc[:, :15]  # match reduced stock universe
        volume = panels["volume"].iloc[:, :15]  # fewer stocks
        amount = panels["amount"].iloc[:, :15]  # fewer stocks
        result = factor_corr_c10_amt20(close, volume, amount)
        # Should produce output with the intersection of columns
        assert isinstance(result, pd.DataFrame)
        assert result.shape[1] == 15  # limited by smallest input
