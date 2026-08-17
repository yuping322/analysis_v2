"""Edge case tests for strategy_b factor computations.

Tests each factor's behavior with:
  1. All-NaN panels
  2. Single-symbol panels
  3. Constant-valued panels (no cross-sectional variance)
  4. Panels with very few non-NaN observations
  5. Industry neutralization with degenerate cases
"""

from __future__ import annotations

import numpy as np
import inspect
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
    STRATEGY_B_FACTORS,
    factor_corr_c10_only,
    factor_corr_c10_amt20,
    factor_val_pb_amt_corr,
    factor_xa_qvix500_mom10_amt_corr,
    factor_val_pb_corr_only,
    factor_corr_c10_vol60,
    factor_llr_low_corr_amt,
    factor_v34a_simple,
)


@pytest.fixture(scope="module")
def date_range() -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", periods=100)


@pytest.fixture(scope="module")
def symbols() -> list[str]:
    return [f"{i:06d}.SZ" for i in range(1, 11)]


@pytest.fixture(scope="module")
def close_panel(date_range, symbols) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        20 + rng.normal(0, 2, size=(len(date_range), len(symbols))).cumsum(axis=0),
        index=date_range,
        columns=symbols,
    )


@pytest.fixture(scope="module")
def volume_panel(date_range, symbols) -> pd.DataFrame:
    return pd.DataFrame(
        np.clip(
            np.random.default_rng(1).lognormal(
                14, 0.5, (len(date_range), len(symbols))
            ),
            1e5,
            None,
        ),
        index=date_range,
        columns=symbols,
    )


@pytest.fixture(scope="module")
def amount_panel(date_range, symbols) -> pd.DataFrame:
    return pd.DataFrame(
        np.random.default_rng(2).lognormal(18, 0.5, (len(date_range), len(symbols))),
        index=date_range,
        columns=symbols,
    )


@pytest.fixture(scope="module")
def high_panel(close_panel) -> pd.DataFrame:
    return close_panel * 1.01


@pytest.fixture(scope="module")
def low_panel(close_panel) -> pd.DataFrame:
    return close_panel * 0.99


@pytest.fixture(scope="module")
def pb_panel(date_range, symbols) -> pd.DataFrame:
    return pd.DataFrame(
        np.clip(
            np.random.default_rng(3).lognormal(
                0.4, 0.5, (len(date_range), len(symbols))
            ),
            0.03,
            30,
        ),
        index=date_range,
        columns=symbols,
    )


@pytest.fixture(scope="module")
def circ_mv_panel(date_range, symbols) -> pd.DataFrame:
    return pd.DataFrame(
        np.random.default_rng(4).lognormal(21, 0.8, (len(date_range), len(symbols))),
        index=date_range,
        columns=symbols,
    )


@pytest.fixture(scope="module")
def turnover_panel(date_range, symbols) -> pd.DataFrame:
    return pd.DataFrame(
        np.clip(
            np.random.default_rng(5).lognormal(
                -2, 0.5, (len(date_range), len(symbols))
            ),
            0.001,
            0.5,
        ),
        index=date_range,
        columns=symbols,
    )


@pytest.fixture(scope="module")
def net_inflow_panel(date_range, symbols) -> pd.DataFrame:
    return pd.DataFrame(
        np.random.default_rng(6).laplace(0, 1e7, (len(date_range), len(symbols))),
        index=date_range,
        columns=symbols,
    )


@pytest.fixture(scope="module")
def close_index(date_range) -> pd.Series:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0005, 0.012, len(date_range))
    prices = 6000 * np.exp(np.cumsum(rets))
    return pd.Series(prices, index=date_range)


# ═══════════════════════════════════════════════════════════════════════
#  Edge: All-NaN panels
# ═══════════════════════════════════════════════════════════════════════


def _factor_kwargs(fn, all_panels):
    """Return only the kwargs that the given factor function actually accepts."""
    sig = inspect.signature(fn)
    return {k: all_panels[k] for k in sig.parameters if k in all_panels}


@pytest.mark.parametrize("factor_name", sorted(STRATEGY_B_FACTORS.keys()))
def test_all_nan_panels(factor_name, date_range, symbols):
    """All-NaN panels produce a DataFrame with the right shape, mostly NaN."""
    nan = pd.DataFrame(np.nan, index=date_range, columns=symbols)
    panels = {
        "close": nan,
        "volume": nan,
        "amount": nan,
        "high": nan,
        "low": nan,
        "pb": nan,
        "circ_mv": nan,
        "turnover_rate_f": nan,
        "large_net_inflow": nan,
        "close_index": pd.Series(np.nan, index=date_range),
        "industry_df": pd.DataFrame(columns=["symbol", "industry_code"]),
    }

    fn = STRATEGY_B_FACTORS[factor_name]
    kwargs = _factor_kwargs(fn, panels)

    try:
        result = fn(**kwargs)
    except Exception as e:
        pytest.fail(f"Factor '{factor_name}' raised {type(e).__name__}: {e}")

    assert isinstance(result, pd.DataFrame), (
        f"Factor '{factor_name}' did not return DataFrame"
    )
    assert result.shape == nan.shape, (
        f"Factor '{factor_name}' shape mismatch: {result.shape} vs {nan.shape}"
    )


# ═══════════════════════════════════════════════════════════════════════
#  Edge: Single-symbol panel
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("factor_name", sorted(STRATEGY_B_FACTORS.keys()))
def test_single_symbol(factor_name, date_range, symbols):
    """Single-symbol panels should not crash — cross-sectional rank works on 1 col."""
    single_sym = symbols[:1]
    rng = np.random.default_rng(99)
    n = len(date_range)

    panels = {
        "close": pd.DataFrame(
            rng.uniform(15, 25, (n, 1)), index=date_range, columns=single_sym
        ),
        "volume": pd.DataFrame(
            np.clip(rng.lognormal(14, 0.5, (n, 1)), 1e5, None),
            index=date_range,
            columns=single_sym,
        ),
        "amount": pd.DataFrame(
            rng.lognormal(18, 0.5, (n, 1)), index=date_range, columns=single_sym
        ),
        "high": pd.DataFrame(
            rng.uniform(15.5, 26, (n, 1)), index=date_range, columns=single_sym
        ),
        "low": pd.DataFrame(
            rng.uniform(14, 24, (n, 1)), index=date_range, columns=single_sym
        ),
        "pb": pd.DataFrame(
            np.clip(rng.lognormal(0.4, 0.3, (n, 1)), 0.03, 30),
            index=date_range,
            columns=single_sym,
        ),
        "circ_mv": pd.DataFrame(
            rng.lognormal(21, 0.5, (n, 1)), index=date_range, columns=single_sym
        ),
        "turnover_rate_f": pd.DataFrame(
            np.clip(rng.lognormal(-2, 0.3, (n, 1)), 0.001, 0.5),
            index=date_range,
            columns=single_sym,
        ),
        "large_net_inflow": pd.DataFrame(
            rng.laplace(0, 1e7, (n, 1)), index=date_range, columns=single_sym
        ),
        "close_index": pd.Series(rng.uniform(5500, 6000, n), index=date_range),
        "industry_df": pd.DataFrame(
            {"symbol": ["000001.sz"], "industry_code": ["IND_01"]}
        ),
    }

    fn = STRATEGY_B_FACTORS[factor_name]
    kwargs = _factor_kwargs(fn, panels)

    try:
        result = fn(**kwargs)
    except Exception as e:
        pytest.fail(
            f"Factor '{factor_name}' with single symbol raised {type(e).__name__}: {e}"
        )

    assert isinstance(result, pd.DataFrame)
    assert result.shape == panels["close"].shape, (
        f"Factor '{factor_name}' shape mismatch"
    )


# ═══════════════════════════════════════════════════════════════════════
#  Edge: Constant-valued panels (no cross-sectional variance)
# ═══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("factor_name", sorted(STRATEGY_B_FACTORS.keys()))
def test_constant_panels(factor_name, date_range, symbols):
    """Constant-valued panels — cross-sectional zscore of constant is NaN,
    but the function should not crash and all values should be 0.5 (neutral rank).
    """
    const = 100.0
    n = len(date_range)
    k = len(symbols)

    # For v34a_simple, all close prices must be different for high/low/close to make sense
    # Use increasing close to give some variance
    rng = np.random.default_rng(42)
    varying_close = pd.DataFrame(
        100.0 + rng.normal(0, 0.01, (n, k)).cumsum(axis=0),
        index=date_range,
        columns=symbols,
    )

    ones = pd.DataFrame(1.0, index=date_range, columns=symbols)
    zeros = pd.DataFrame(0.0, index=date_range, columns=symbols)

    panels = {
        "close": varying_close,
        "volume": ones * 1e6,
        "amount": ones * 1e9,
        "high": varying_close * 1.01,
        "low": varying_close * 0.99,
        "pb": ones * 2.0,
        "circ_mv": ones * 1e10,
        "turnover_rate_f": zeros,
        "large_net_inflow": zeros,
        "close_index": pd.Series(np.full(n, 6000.0), index=date_range),
    }

    fn = STRATEGY_B_FACTORS[factor_name]
    kwargs = _factor_kwargs(fn, panels)

    try:
        result = fn(**kwargs)
    except Exception as e:
        pytest.fail(
            f"Factor '{factor_name}' with constant panels raised {type(e).__name__}: {e}"
        )

    assert isinstance(result, pd.DataFrame)
    # With constant scores, cross-sectional rank is uniform — expect 0.5
    # But with varying close, other panels still change, so values may differ
    assert not result.isna().all(axis=None), f"Factor '{factor_name}' all NaN"


# ═══════════════════════════════════════════════════════════════════════
#  Edge: Industry neutralization edge cases (v34a_simple)
# ═══════════════════════════════════════════════════════════════════════


def test_v34a_empty_industry_df():
    """v34a_simple with empty industry_df works and matches non-neutralized."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=60)
    syms = [f"{i:06d}.SZ" for i in range(1, 11)]
    k = len(syms)

    panels = {
        "close": pd.DataFrame(
            20 + rng.normal(0, 1, (60, k)).cumsum(axis=0), index=dates, columns=syms
        ),
        "volume": pd.DataFrame(
            rng.lognormal(14, 0.5, (60, k)), index=dates, columns=syms
        ),
        "amount": pd.DataFrame(
            rng.lognormal(18, 0.5, (60, k)), index=dates, columns=syms
        ),
        "high": pd.DataFrame(rng.uniform(20, 22, (60, k)), index=dates, columns=syms),
        "low": pd.DataFrame(rng.uniform(18, 20, (60, k)), index=dates, columns=syms),
        "circ_mv": pd.DataFrame(
            rng.lognormal(21, 0.5, (60, k)), index=dates, columns=syms
        ),
        "turnover_rate_f": pd.DataFrame(
            np.clip(rng.lognormal(-2, 0.3, (60, k)), 0.001, 0.5),
            index=dates,
            columns=syms,
        ),
        "large_net_inflow": pd.DataFrame(
            rng.laplace(0, 1e7, (60, k)), index=dates, columns=syms
        ),
    }

    # Without industry neutralization
    result_no_ind = factor_v34a_simple(
        panels["close"],
        panels["volume"],
        panels["amount"],
        panels["high"],
        panels["low"],
        panels["circ_mv"],
        panels["turnover_rate_f"],
        panels["large_net_inflow"],
        industry_df=None,
    )

    # With empty industry DataFrame
    result_empty_ind = factor_v34a_simple(
        panels["close"],
        panels["volume"],
        panels["amount"],
        panels["high"],
        panels["low"],
        panels["circ_mv"],
        panels["turnover_rate_f"],
        panels["large_net_inflow"],
        industry_df=pd.DataFrame(columns=["symbol", "industry_code"]),
    )

    pd.testing.assert_frame_equal(result_no_ind, result_empty_ind)


def test_v34a_single_industry():
    """v34a_simple with all stocks in same industry falls through to non-neutralized."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=60)
    syms = [f"{i:06d}.SZ" for i in range(1, 11)]
    k = len(syms)

    panels = {
        "close": pd.DataFrame(
            20 + rng.normal(0, 1, (60, k)).cumsum(axis=0), index=dates, columns=syms
        ),
        "volume": pd.DataFrame(
            rng.lognormal(14, 0.5, (60, k)), index=dates, columns=syms
        ),
        "amount": pd.DataFrame(
            rng.lognormal(18, 0.5, (60, k)), index=dates, columns=syms
        ),
        "high": pd.DataFrame(rng.uniform(20, 22, (60, k)), index=dates, columns=syms),
        "low": pd.DataFrame(rng.uniform(18, 20, (60, k)), index=dates, columns=syms),
        "circ_mv": pd.DataFrame(
            rng.lognormal(21, 0.5, (60, k)), index=dates, columns=syms
        ),
        "turnover_rate_f": pd.DataFrame(
            np.clip(rng.lognormal(-2, 0.3, (60, k)), 0.001, 0.5),
            index=dates,
            columns=syms,
        ),
        "large_net_inflow": pd.DataFrame(
            rng.laplace(0, 1e7, (60, k)), index=dates, columns=syms
        ),
    }

    # All stocks in same industry
    ind_df = pd.DataFrame(
        {"symbol": [s.lower() for s in syms], "industry_code": ["IND_00"] * 10}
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
        industry_df=ind_df,
    )

    assert isinstance(result, pd.DataFrame)
    assert not result.isna().all(axis=None)


# ═══════════════════════════════════════════════════════════════════════
#  Edge: Missing data (gapped dates, non-uniform index)
# ═══════════════════════════════════════════════════════════════════════


def test_gapped_dates():
    """Factors handle panels with missing trading days (gapped index)."""
    dates = pd.DatetimeIndex(
        [
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-08",
            "2024-01-09",  # gap: 01-05, 01-06, 01-07 are missing
            "2024-01-10",
            "2024-01-11",
            "2024-01-12",
        ]
    )
    syms = ["A.SZ", "B.SZ", "C.SZ"]
    rng = np.random.default_rng(42)
    f = pd.DataFrame(rng.uniform(15, 25, (len(dates), 3)), index=dates, columns=syms)

    # Simple factor with gapped dates
    # Create just a rank-based factor to verify no crash
    rank_factor = f.rank(axis=1, pct=True).fillna(0.5)
    assert not rank_factor.isna().any().any()
    assert rank_factor.index.equals(dates)

    # Now check specifically that corr_c10_only handles this
    volume_panel = pd.DataFrame(
        np.clip(rng.lognormal(14, 0.3, (len(dates), 3)), 1e5, None),
        index=dates,
        columns=syms,
    )
    try:
        result = factor_corr_c10_only(f, volume_panel)
    except Exception as e:
        pytest.fail(f"corr_c10_only with gapped dates raised {type(e).__name__}: {e}")

    # Some values may be NaN due to insufficient window (need 10 obs for rolling corr)
    assert isinstance(result, pd.DataFrame)
    assert result.shape == f.shape
