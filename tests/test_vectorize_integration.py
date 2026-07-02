"""Integration tests: _data_loaders -> PanelContext -> accessors -> vec_to_wide."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch._panel_context import PanelContext


@pytest.fixture
def two_stock_panel():
    """10 trading days, 2 symbols OHLCV panel."""
    symbols = ["000001.SZ", "600000.SH"]
    dates = pd.bdate_range("2024-01-02", "2024-01-15")[:10]
    rows = []
    for sym in symbols:
        for d in dates:
            np.random.seed(42)
            base = 10.0 + (0 if sym == "000001.SZ" else 2.0)
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": base,
                    "high": base + 0.5,
                    "low": base - 0.5,
                    "close": base + np.random.randn() * 0.2,
                    "volume": 1000000,
                }
            )
    df = pd.DataFrame(rows)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


@pytest.fixture
def mock_data_source():
    """Mock data source returning empty data for all methods."""
    ds = MagicMock()
    ds.get_financial_batch.return_value = {}
    ds.get_valuation.return_value = pd.DataFrame()
    for method in [
        "get_stock_daily",
        "get_financial",
        "get_valuation",
        "get_macro",
        "get_index_data",
        "get_news_sentiment",
    ]:
        getattr(ds, method).return_value = pd.DataFrame()
    return ds


# ── Test 1: PanelContext with include_financial flag ──


def test_panel_context_with_financial_flag(two_stock_panel, mock_data_source):
    """PanelContext with include_financial=True should not crash
    and should expose fin() accessor returning NaN arrays."""
    from analysis_v2.factor_batch._panel_context import PanelContext

    ctx = PanelContext(
        two_stock_panel,
        count=10,
        include_financial=True,
        symbols=["000001.SZ", "600000.SH"],
        start_dt=pd.Timestamp("2024-01-01"),
        end_dt=pd.Timestamp("2024-01-15"),
        data_source=mock_data_source,
    )
    result = ctx.fin("net_profit")
    assert len(result) == len(two_stock_panel)
    assert np.all(np.isnan(result))


# ── Test 2: PanelContext with valuation flag ──


def test_panel_context_with_valuation_flag(two_stock_panel, mock_data_source):
    """PanelContext with include_valuation=True -> val() returns NaN."""
    from analysis_v2.factor_batch._panel_context import PanelContext

    ctx = PanelContext(
        two_stock_panel,
        count=10,
        include_valuation=True,
        symbols=["000001.SZ", "600000.SH"],
        start_dt=pd.Timestamp("2024-01-01"),
        end_dt=pd.Timestamp("2024-01-15"),
        data_source=mock_data_source,
    )
    result = ctx.val("pe_ratio")
    assert len(result) == len(two_stock_panel)
    assert np.all(np.isnan(result))


# ── Test 3: vec_to_wide with NaN fin data ──


def test_vec_to_wide_with_nan_fin_data(two_stock_panel):
    """vec_to_wide should handle all-NaN fin data gracefully."""
    from analysis_v2.factor_batch._panel_context import PanelContext
    from analysis_v2.factors._vectorize import vec_to_wide

    ctx = PanelContext(two_stock_panel, count=10)
    result_np = np.full(len(two_stock_panel), np.nan)
    df = vec_to_wide(
        result_np,
        ctx,
        ["000001.SZ", "600000.SH"],
        start_date="2024-01-02",
        name="test_factor",
        count=10,
    )
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["000001.SZ", "600000.SH"]
    assert df.isna().all().all()


# ── Test 4: vec_to_wide with valid fin-like data ──


def test_vec_to_wide_with_fin_data(two_stock_panel):
    """vec_to_wide should correctly distribute per-symbol arrays."""
    from analysis_v2.factor_batch._panel_context import PanelContext
    from analysis_v2.factors._vectorize import vec_to_wide

    ctx = PanelContext(two_stock_panel, count=10)
    n = len(two_stock_panel)
    half = n // 2
    fin_result = np.zeros(n)
    fin_result[:half] = 1.0
    fin_result[half:] = 2.0

    df = vec_to_wide(
        fin_result,
        ctx,
        ["000001.SZ", "600000.SH"],
        start_date="2024-01-02",
        name="fake_fin",
        count=10,
    )
    sym1 = df["000001.SZ"].dropna()
    assert len(sym1) > 0
    assert np.allclose(sym1.values, 1.0)
    sym2 = df["600000.SH"].dropna()
    assert len(sym2) > 0
    assert np.allclose(sym2.values, 2.0)


# ── Test 5: load_financial_columns with mock financial data ──


def test_load_financial_columns_with_mock(two_stock_panel):
    """load_financial_columns processes mock data and returns aligned arrays.

    Note: _merge_financial_tables prefixes income columns with ``income_``.
    """
    from analysis_v2.factor_batch._data_loaders import load_financial_columns

    mock_ds = MagicMock()
    mock_income = pd.DataFrame(
        {
            "pub_date": pd.to_datetime(["2024-01-05", "2024-01-12"]),
            "net_profit": [100.0, 200.0],
            "total_revenue": [1000.0, 2000.0],
        }
    )

    def side_effect(symbols, table, period="quarterly"):
        if table == "income":
            return {"000001.SZ": mock_income}
        return {}

    mock_ds.get_financial_batch.side_effect = side_effect

    result = load_financial_columns(
        ["000001.SZ", "600000.SH"],
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-15"),
        mock_ds,
        two_stock_panel,
        fields={"net_profit", "total_revenue"},
        period="quarterly",
    )
    assert isinstance(result, dict)
    # _merge_financial_tables prefixes income columns with "income_"
    assert "income_net_profit" in result
    assert len(result["income_net_profit"]) == len(two_stock_panel)


# ── Test 6: financial_ops ttm with synthetic series data ──


def test_financial_ops_ttm_ndarray():
    """Test ttm_ndarray with synthetic cumulative quarterly ndarray data."""
    from analysis_v2.indicators.kernels.financial_ops import ttm_ndarray

    values = np.array([10.0, 25.0, 45.0, 80.0])
    gl = np.array([0, 0, 0, 0], dtype=np.int64)
    months = np.array([3.0, 6.0, 9.0, 12.0])
    result = ttm_ndarray(values, gl, months)
    assert len(result) == 4
    discrete_q = [10.0, 15.0, 20.0, 35.0]
    expected_ttm_q4 = sum(discrete_q)
    assert np.isclose(result[-1], expected_ttm_q4, atol=1e-6)


# ── Test 7: PanelContext fin() with mocked cache ──


def test_panel_context_fin_with_mocked_cache(two_stock_panel):
    """PanelContext.fin() returns cached data or NaN fallback."""
    from analysis_v2.factor_batch._panel_context import PanelContext

    ctx = PanelContext(two_stock_panel, count=10)
    result = ctx.fin("net_profit")
    assert len(result) == len(two_stock_panel)
    assert np.all(np.isnan(result))

    n = len(two_stock_panel)
    ctx._fin_cache["net_profit"] = np.full(n, 42.0)
    result = ctx.fin("net_profit")
    assert np.allclose(result, 42.0)


# ═══════════════════════════════════════════════════════════════
# 边界条件测试
# ═══════════════════════════════════════════════════════════════


class TestComputeBatchEdgeCases:
    """compute_batch 的边界条件与参数验证。"""

    @pytest.fixture
    def panel(self):
        symbols = ["000001.SZ", "600000.SH"]
        dates = pd.bdate_range("2026-05-01", "2026-05-15")
        rows = []
        for sym in symbols:
            base = 10.0 if sym == "000001.SZ" else 20.0
            for d in dates:
                rows.append(
                    {
                        "date": d,
                        "symbol": sym,
                        "open": base,
                        "high": base + 0.5,
                        "low": base - 0.5,
                        "close": base,
                        "volume": 1_000_000,
                    }
                )
        return pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)

    def test_count_truncation_consistency(self, panel):
        from analysis_v2.factors._vectorize import vec_to_wide

        symbols = ["000001.SZ", "600000.SH"]
        ctx = PanelContext(panel, count=20, start_date=None)
        close = ctx.close
        batch5 = vec_to_wide(
            close, ctx, symbols, start_date=None, name="test", count=5
        )
        batch20 = vec_to_wide(
            close, ctx, symbols, start_date=None, name="test", count=20
        )
        assert len(batch5) == 5
        assert len(batch20) == 11  # panel has 11 trading days (2026-05-01 to 2026-05-15)
        assert batch5.index.equals(batch20.index[-5:])

    def test_single_symbol(self, panel):
        """单符号返回 1 列 DataFrame。"""
        ctx = PanelContext(panel, count=10)
        from analysis_v2.factors._vectorize import vec_to_wide

        df = vec_to_wide(
            ctx.close, ctx, ["000001.SZ"], start_date=None, name="test", count=10
        )
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["000001.SZ"]

    def test_empty_symbols(self, panel):
        """空符号列表返回空 DataFrame。"""
        ctx = PanelContext(panel, count=10)
        from analysis_v2.factors._vectorize import vec_to_wide

        df = vec_to_wide(np.array([]), ctx, [], start_date=None, name="test", count=10)
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_start_date_filter(self, panel):
        """start_date 过滤日期 >= start_date 的行。"""
        ctx = PanelContext(panel, count=20)
        from analysis_v2.factors._vectorize import vec_to_wide

        start = "2026-05-08"
        df = vec_to_wide(
            ctx.close,
            ctx,
            ["000001.SZ", "600000.SH"],
            start_date=start,
            name="test",
            count=20,
        )
        assert (df.index >= pd.Timestamp(start)).all()

    def test_all_nan_result(self, panel):
        """全部为 NaN 的结果向量不崩溃。"""
        ctx = PanelContext(panel, count=10)
        from analysis_v2.factors._vectorize import vec_to_wide

        nan_vec = np.full(len(panel), np.nan)
        df = vec_to_wide(
            nan_vec,
            ctx,
            ["000001.SZ", "600000.SH"],
            start_date=None,
            name="test",
            count=10,
        )
        assert isinstance(df, pd.DataFrame)
        assert df.isna().all().all()

    def test_unknown_symbol(self, panel):
        """不存在于 panel 的符号返回 NaN 列。"""
        ctx = PanelContext(panel, count=10)
        from analysis_v2.factors._vectorize import vec_to_wide

        df = vec_to_wide(
            ctx.close,
            ctx,
            ["UNKNOWN.SZ", "000001.SZ"],
            start_date=None,
            name="test",
            count=10,
        )
        assert "UNKNOWN.SZ" in df.columns
        assert df["UNKNOWN.SZ"].isna().all()
        assert df["000001.SZ"].notna().any()
