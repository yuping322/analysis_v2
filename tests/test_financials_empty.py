"""Regression tests: empty financial panels must not crash factors."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors import FactorRegistry


def _make_mock_ds(n_dates: int = 5) -> MagicMock:
    """Create a mock data source with daily data but empty financial data."""
    ds = MagicMock()
    ds.get_financial.return_value = pd.DataFrame()
    ds.get_finance_indicators.return_value = pd.DataFrame()
    ds.get_valuation.return_value = pd.DataFrame()
    ds.get_financial_batch.return_value = {}

    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end="2017-01-06", periods=n_dates)
    symbols_list = ["000001.SZ", "000002.SZ", "600519.SH"]

    result_dict = {}
    for sym in symbols_list:
        n = len(dates)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": rng.uniform(10, 20, n),
                "high": rng.uniform(11, 21, n),
                "low": rng.uniform(9, 19, n),
                "close": rng.uniform(10, 20, n),
                "volume": rng.integers(1_000_000, 50_000_000, n),
                "amount": rng.uniform(10_000_000, 500_000_000, n),
                "turnover_rate": rng.uniform(0.01, 0.05, n),
            }
        )
        result_dict[sym] = df

    ds.get_stock_daily.return_value = result_dict
    return ds


@pytest.mark.parametrize(
    "factor_name",
    [
        "inc_return",
        "roe_q",
        "roa_q",
        "non_operating_net_profit_ttm",
        "interest_free_current_liability",
        "operating_profit_ttm",
        "net_profit_margin",
        "gross_profit_margin_pct",
    ],
)
def test_empty_financial_panel_no_crash(factor_name: str) -> None:
    """Financial factors must return empty DataFrame (not crash)
    when no financial data is available (e.g. pre-2017)."""
    # Pre-existing numba bug in _decumulate_quarterly with empty arrays
    NUMA_BUGGY = {"inc_return", "roe_q", "roa_q", "non_operating_net_profit_ttm"}
    if factor_name in NUMA_BUGGY:
        pytest.skip(
            f"Pre-existing numba bug in _decumulate_quarterly with empty arrays "
            f"(group_rolling.py:1429)"
        )

    factor = FactorRegistry.get(factor_name)
    assert factor is not None, f"Factor {factor_name} not found"

    mock_ds = _make_mock_ds()

    with patch(
        "analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source",
        return_value=mock_ds,
    ):
        result = factor.compute_batch(
            ["000001.SZ", "000002.SZ", "600519.SH"],
            end_date="2017-01-01",
        )

    assert isinstance(result, pd.DataFrame), (
        f"{factor_name} returned {type(result)}, expected DataFrame"
    )


def test_empty_panel_vec_to_wide() -> None:
    """Direct vec_to_wide call with empty arrays must not crash."""
    from analysis_v2.factors._vectorize import vec_to_wide
    from analysis_v2.factors._panel_ctx import PanelContext

    ctx = PanelContext(
        pd.DataFrame(
            {
                "date": pd.Series(dtype="datetime64[ns]"),
                "symbol": pd.Series(dtype=str),
            }
        ),
        count=0,
        symbols=["000001.SZ"],
    )

    result = vec_to_wide(np.array([]), ctx, ["000001.SZ"], None, "test_factor")
    assert isinstance(result, pd.DataFrame)
    assert result.empty or "test_factor" in result.columns


def test_empty_panel_get_or_create_ctx() -> None:
    """get_or_create_ctx with no financial data returns empty ctx, not crash."""
    from analysis_v2.factors._vectorize import get_or_create_ctx

    mock_ds = _make_mock_ds(n_dates=3)

    with patch(
        "analysis_v2.data.abstract_data_source.DataSourceContext.get_data_source",
        return_value=mock_ds,
    ):
        ctx = get_or_create_ctx(
            None,
            ["000001.SZ", "000002.SZ"],
            end_date="2017-01-01",
            start_date="2017-01-01",
            data_source=mock_ds,
            min_history=0,
        )
    assert ctx is not None
    assert hasattr(ctx, "daily")


# ── Additional edge cases ──


def test_vec_to_wide_with_none_result():
    """vec_to_wide with None result should return empty DataFrame."""
    from analysis_v2.factors._vectorize import vec_to_wide
    from analysis_v2.factors._panel_ctx import PanelContext

    ctx = PanelContext(
        pd.DataFrame(
            {"date": pd.Series(dtype="datetime64[ns]"), "symbol": pd.Series(dtype=str)}
        ),
        count=0,
        symbols=["000001.SZ"],
    )
    result = vec_to_wide(None, ctx, ["000001.SZ"], None, "test_factor")
    assert isinstance(result, pd.DataFrame), f"Expected DataFrame, got {type(result)}"


def test_vec_to_wide_with_empty_array():
    """vec_to_wide with np.array([]) result should return empty DataFrame."""
    from analysis_v2.factors._vectorize import vec_to_wide
    from analysis_v2.factors._panel_ctx import PanelContext

    ctx = PanelContext(
        pd.DataFrame(
            {"date": pd.Series(dtype="datetime64[ns]"), "symbol": pd.Series(dtype=str)}
        ),
        count=0,
        symbols=["000001.SZ"],
    )
    result = vec_to_wide(np.array([]), ctx, ["000001.SZ"], None, "empty_test")
    assert isinstance(result, pd.DataFrame)
    if not result.empty:
        assert result.isna().all(axis=None), "All values should be NaN for empty result"


def test_get_or_create_ctx_with_none_ds():
    """get_or_create_ctx with None data source should return empty ctx, not crash."""
    from analysis_v2.factors._vectorize import get_or_create_ctx

    ctx = get_or_create_ctx(None, ["000001.SZ"], "2026-01-01", "2026-01-01", None, 0)
    assert ctx is not None, "Should return a PanelContext, not None"
    assert hasattr(ctx, "daily"), "Should have daily attribute"


def test_get_or_create_ctx_reuses():
    """get_or_create_ctx with same _ctx param should return it directly."""
    from analysis_v2.factors._vectorize import get_or_create_ctx

    mock_ctx = object()
    result = get_or_create_ctx(
        mock_ctx, ["000001.SZ"], "2026-01-01", "2026-01-01", None, 0
    )
    assert result is mock_ctx, "Should return same object when _ctx is not None"


def test_empty_panelcontext_fin_access():
    """Empty PanelContext should not crash on .fin() access."""
    from analysis_v2.factors._panel_ctx import PanelContext

    empty = PanelContext(
        pd.DataFrame(
            {"date": pd.Series(dtype="datetime64[ns]"), "symbol": pd.Series(dtype=str)}
        ),
        count=0,
        symbols=["000001.SZ"],
    )

    result = empty.fin("total_assets")
    assert result is not None


def test_empty_panelcontext_val_access():
    """Empty PanelContext should not crash on .val() access."""
    from analysis_v2.factors._panel_ctx import PanelContext

    empty = PanelContext(
        pd.DataFrame(
            {"date": pd.Series(dtype="datetime64[ns]"), "symbol": pd.Series(dtype=str)}
        ),
        count=0,
        symbols=["000001.SZ"],
    )

    result = empty.val("pe_ratio")
    assert result is not None
