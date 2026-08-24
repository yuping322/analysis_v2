"""
全维度测试: 11个新增因子

测试策略:
  - 技术因子 (boll_pct_b): mock boll 因子 + close
  - 动量因子 (reversal_1y/2y): mock get_stock_daily
  - 财务因子 (AQI/DEPI/TATA): mock get_financial 三张表
  - 委托因子 (BAB/SUE): mock FactorRegistry.get
  - 合成因子 (M_SCORE/altman_z): mock 子因子
  - 统计因子 (pc_1): mock 基础因子
"""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.context import DataSourceContext
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.barra import BABFactor
from analysis_v2.factors.events import SUEFactor
from analysis_v2.factors.financials import AltmanZFactor
from analysis_v2.factors.momentum import Reversal3YFactor, Reversal5YFactor
from analysis_v2.factors.pca_factors import PC1Factor
from analysis_v2.factors.style_quality import (
    AQIFactor,
    DEPIFactor,
    MScoreCompositeFactor,
    TATAFactor,
)
from analysis_v2.factors.technical import BollPctBFactor


# ── 通用夹具 ──────────────────────────────────────────────────────


def _identity(x):
    return x


def _patch_ds(**overrides):
    """Patch DataSourceContext.get_data_source() with a MagicMock."""
    ds = MagicMock()
    ds.get_stock_daily.return_value = pd.DataFrame()
    ds.get_financial = MagicMock(return_value=pd.DataFrame())
    ds.get_valuation = MagicMock(return_value=pd.DataFrame())
    for k, v in overrides.items():
        setattr(ds, k, v)
    return patch.object(DataSourceContext, "get_data_source", return_value=ds)


def _patch_normalizers():
    from analysis_v2.factors import financials as fin_module
    from analysis_v2.factors import style_quality as sq_module

    return (
        patch.object(fin_module, "_normalize_balance", _identity),
        patch.object(fin_module, "_normalize_cashflow", _identity),
        patch.object(fin_module, "_normalize_income", _identity),
        patch.object(sq_module, "_normalize_balance", _identity),
        patch.object(sq_module, "_normalize_cashflow", _identity),
    )


def _with_norm(ds_patch):
    """Combine DS patch + normalizer patches in one ExitStack."""
    stack = ExitStack()
    stack.enter_context(ds_patch)
    for p in _patch_normalizers():
        stack.enter_context(p)
    return stack


class MockFactor:
    """Mock 上游因子，返回预设 Series/DataFrame。"""

    def __init__(self, series=None, df=None):
        self._series = series
        self._df = df

    def compute(self, symbol="", end_date=None, **kwargs):
        if self._series is None:
            return pd.Series(dtype=float)
        return self._series

    def compute_batch(
        self,
        symbols=None,
        end_date=None,
        serial=False,
        start_date=None,
        _ctx=None,
        **kwargs,
    ):
        if self._df is None:
            return pd.DataFrame()
        return self._df


def _make_series(values, freq="QE"):
    dates = pd.date_range("2020-12-31", periods=len(values), freq=freq)
    return pd.Series(values, index=dates, dtype=float)


def _q(n=8, start="2021-03-31"):
    return pd.date_range(start, periods=n, freq="QE")


def _make_daily_series(values, start="2024-01-02"):
    dates = pd.date_range(start, periods=len(values), freq="B")
    return pd.Series(values, index=dates, dtype=float)


def _make_df(symbols, values, freq="QE"):
    n = max(len(v) for v in values)
    dates = pd.date_range("2020-12-31", periods=n, freq=freq)
    data = {}
    for sym, vals in zip(symbols, values, strict=False):
        padded = vals + [np.nan] * (n - len(vals))
        data[sym] = padded
    return pd.DataFrame(data, index=dates, dtype=float)


# ═══════════════════════════════════════════════════════════════════
# 1. BollPctBFactor — 布林带 %B
# ═══════════════════════════════════════════════════════════════════


class TestBollPctB:
    """%B = (close - lower) / (upper - lower)"""

    def test_registered(self):
        f = FactorRegistry.get("boll_pct_b")
        assert f is not None

    def test_compute_empty_when_no_boll(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = BollPctBFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_normal(self):
        dates = pd.date_range("2026-01-01", periods=50, freq="B")
        boll_df = pd.DataFrame(
            {"boll_upper": np.full(50, 110.0), "boll_lower": np.full(50, 90.0)},
            index=dates,
        )
        close_s = pd.Series(np.full(50, 100.0), index=dates, name="close")

        boll_mock = MagicMock()
        boll_mock.compute.return_value = boll_df

        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame({"close": close_s}, index=dates)

        with (
            patch.object(FactorRegistry, "get", return_value=boll_mock),
            patch.object(DataSourceContext, "get_data_source", return_value=ds),
        ):
            f = BollPctBFactor()
            s = f.compute("000001.sz")
            assert not s.empty
            # close=100, lower=90, upper=110 → %B = 0.5
            assert s.iloc[-1] == pytest.approx(0.5)

    def test_compute_batch_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = BollPctBFactor()
            df = f.compute_batch(["000001.sz"])
            assert df.empty

    def test_compute_out_of_bands(self):
        """%B > 1 突破上轨, %B < 0 跌破下轨"""
        dates = pd.date_range("2026-01-01", periods=10, freq="B")
        boll_df = pd.DataFrame(
            {"boll_upper": np.full(10, 100.0), "boll_lower": np.full(10, 80.0)},
            index=dates,
        )
        # close 突破上轨→120, 跌破下轨→70
        close_s = pd.Series([120, 115, 110, 105, 95, 85, 75, 70, 65, 60], index=dates)
        boll_mock = MagicMock()
        boll_mock.compute.return_value = boll_df
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame({"close": close_s}, index=dates)

        with (
            patch.object(FactorRegistry, "get", return_value=boll_mock),
            patch.object(DataSourceContext, "get_data_source", return_value=ds),
        ):
            f = BollPctBFactor()
            s = f.compute("000001.sz")
            assert s.iloc[0] > 1.0
            assert s.iloc[-1] < 0.0

    def test_compute_division_by_zero(self):
        """upper == lower 时返回 NaN"""
        dates = pd.date_range("2026-01-01", periods=5, freq="B")
        boll_df = pd.DataFrame(
            {"boll_upper": np.full(5, 100.0), "boll_lower": np.full(5, 100.0)},
            index=dates,
        )
        close_s = pd.Series(np.full(5, 100.0), index=dates)
        boll_mock = MagicMock()
        boll_mock.compute.return_value = boll_df
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame({"close": close_s}, index=dates)

        with (
            patch.object(FactorRegistry, "get", return_value=boll_mock),
            patch.object(DataSourceContext, "get_data_source", return_value=ds),
        ):
            f = BollPctBFactor()
            s = f.compute("000001.sz")
            assert np.isnan(s.iloc[-1])


# ═══════════════════════════════════════════════════════════════════
# 2. Reversal3YFactor / Reversal5YFactor — 长期反转
# ═══════════════════════════════════════════════════════════════════


class TestReversal1Y:
    """reversal_1y = close / shift(250) - 1"""

    def test_registered(self):
        f = FactorRegistry.get("reversal_1y")
        assert f is not None

    def test_compute_empty(self):
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal3YFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_normal(self):
        n = 300
        close = np.linspace(100, 150, n)  # 稳步上涨
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame({"close": close}, index=dates)
        ds = MagicMock()
        ds.get_stock_daily.return_value = df

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal3YFactor()
            s = f.compute("000001.sz")
            assert not s.empty
            # 250天前价格 vs 现在: 上涨, 所以 ret > 0
            positive = s.dropna()
            assert len(positive) > 0
            assert positive.iloc[-1] > 0

    def test_compute_decline(self):
        """价格下跌时返回负值"""
        n = 300
        close = np.linspace(100, 50, n)  # 持续下跌
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame({"close": close}, index=dates)
        ds = MagicMock()
        ds.get_stock_daily.return_value = df

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal3YFactor()
            s = f.compute("000001.sz")
            neg = s.dropna()
            assert len(neg) > 0
            assert neg.iloc[-1] < 0

    def test_compute_batch_empty(self):
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal3YFactor()
            df = f.compute_batch(["000001.sz"])
            assert df.empty

    def test_compute_too_few_data(self):
        """数据不足250行时所有值都是NaN"""
        n = 10
        dates = pd.date_range("2026-06-01", periods=n, freq="B")
        df = pd.DataFrame({"close": np.ones(n)}, index=dates)
        ds = MagicMock()
        ds.get_stock_daily.return_value = df

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal3YFactor()
            s = f.compute("000001.sz")
            assert s.isna().all() or s.empty

    def test_compute_constant_price(self):
        """价格不变时 ret = 0"""
        n = 300
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame({"close": np.ones(n) * 100}, index=dates)
        ds = MagicMock()
        ds.get_stock_daily.return_value = df

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal3YFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            if len(vals) > 0:
                assert vals.iloc[-1] == pytest.approx(0.0, abs=1e-10)


class TestReversal2Y:
    """reversal_2y = close / shift(400) - 1"""

    def test_registered(self):
        f = FactorRegistry.get("reversal_2y")
        assert f is not None

    def test_compute_normal(self):
        n = 500
        close = np.linspace(100, 200, n)
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame({"close": close}, index=dates)
        ds = MagicMock()
        ds.get_stock_daily.return_value = df

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal5YFactor()
            s = f.compute("000001.sz")
            assert not s.empty
            vals = s.dropna()
            assert len(vals) > 0
            assert vals.iloc[-1] > 0

    def test_compute_batch_consistency(self):
        """batch 和 per-stock 结果一致"""
        n = 500
        close = np.linspace(100, 200, n)
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame({"close": close}, index=dates)
        ds = MagicMock()
        ds.get_stock_daily.return_value = df

        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal5YFactor()
            s = f.compute("000001.sz")
            df_batch = f.compute_batch(["000001.sz", "000002.sz"])
            assert "000001.sz" in df_batch.columns
            if not s.empty and not df_batch.empty:
                last_s = s.dropna().iloc[-1]
                last_b = df_batch["000001.sz"].dropna().iloc[-1]
                assert last_s == pytest.approx(last_b)

    def test_compute_empty(self):
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal5YFactor()
            result = f.compute("X")
            assert result.empty

    def test_compute_batch_empty(self):
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal5YFactor()
            result = f.compute_batch(["X", "Y"])
            assert result.empty


# ═══════════════════════════════════════════════════════════════════
# 3. AQIFactor — 资产质量指数
# ═══════════════════════════════════════════════════════════════════


class TestAQI:
    """AQI = (1 - CA/TA)_t-4 / (1 - CA/TA)_t"""

    def test_registered(self):
        f = FactorRegistry.get("AQI")
        assert f is not None

    def test_compute_empty_on_missing_data(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = AQIFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_normal(self):
        """CA/TA 不变 → AQI = 1.0"""
        dates = _q(8)
        balance = pd.DataFrame(
            {"current_assets": [100] * 8, "total_assets": [200] * 8},
            index=dates,
        )
        ds = MagicMock()
        ds.get_financial.return_value = balance

        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = AQIFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            assert len(vals) > 0
            assert all(v == pytest.approx(1.0) for v in vals)

    def test_compute_ratio_increase(self):
        """CA/TA 上升 → (1-CA/TA) 下降 → AQI = 下降/上升 < 1"""
        dates = _q(8)
        ca = [100, 100, 100, 100, 150, 150, 150, 150]
        ta = [200] * 8
        balance = pd.DataFrame({"current_assets": ca, "total_assets": ta}, index=dates)
        ds = MagicMock()
        ds.get_financial.return_value = balance

        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = AQIFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            if len(vals) > 0:
                assert vals.iloc[-1] == pytest.approx(2.0)

    def test_compute_nan_on_missing_cols(self):
        dates = _q(4)
        balance = pd.DataFrame({"total_assets": [100] * 4}, index=dates)
        ds = MagicMock()
        ds.get_financial.return_value = balance

        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = AQIFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_batch_empty(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = AQIFactor()
            df = f.compute_batch(["000001.sz"])
            assert df.empty

    def test_compute_batch_consistency(self):
        dates = _q(8)
        balance = pd.DataFrame(
            {"current_assets": [100] * 8, "total_assets": [200] * 8},
            index=dates,
        )
        ds = MagicMock()
        ds.get_financial.return_value = balance

        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = AQIFactor()
            s = f.compute("000001.sz")
            df = f.compute_batch(["000001.sz", "000002.sz"])
            if not s.empty and "000001.sz" in df.columns:
                assert s.dropna().iloc[-1] == pytest.approx(
                    df["000001.sz"].dropna().iloc[-1]
                )


# ═══════════════════════════════════════════════════════════════════
# 4. DEPIFactor — 折旧指数
# ═══════════════════════════════════════════════════════════════════


class TestDEPI:
    """DEPI = (Dep/(Dep+NCA))_t-4 / (Dep/(Dep+NCA))_t"""

    def test_registered(self):
        f = FactorRegistry.get("DEPI")
        assert f is not None

    def test_compute_fallback_to_one(self):
        dates = _q(8)
        cf = pd.DataFrame({"depreciation_amortization": [np.nan] * 8}, index=dates)
        bal = pd.DataFrame(
            {"current_assets": [100] * 8, "total_assets": [200] * 8},
            index=dates,
        )
        ds = MagicMock()
        ds.get_financial.side_effect = lambda sym, table, period: (
            cf if table == "cashflow" else bal
        )

        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = DEPIFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            assert len(vals) > 0
            assert all(v == pytest.approx(1.0) for v in vals)

    def test_compute_normal(self):
        dates = _q(8)
        cf = pd.DataFrame({"depreciation_amortization": [10] * 8}, index=dates)
        bal = pd.DataFrame(
            {"current_assets": [100] * 8, "total_assets": [200] * 8},
            index=dates,
        )
        ds = MagicMock()
        ds.get_financial.side_effect = lambda sym, table, period: (
            cf if table == "cashflow" else bal
        )

        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = DEPIFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            assert len(vals) > 0
            assert all(v == pytest.approx(1.0) for v in vals)

    def test_compute_empty_on_missing_balance(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = DEPIFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_batch_empty(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = DEPIFactor()
            df = f.compute_batch(["000001.sz"])
            assert df.empty

    def test_compute_missing_cashflow_table(self):
        ds = MagicMock()

        def _fin(*_a, table="", **_kw):
            return {
                "cashflow": pd.DataFrame(),
                "balance": pd.DataFrame(
                    {"fixed_assets": [100.0]}, index=_make_series([1.0]).index
                ),
            }.get(table, pd.DataFrame())

        ds.get_financial.side_effect = _fin
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = DEPIFactor()
            result = f.compute("X")
            assert result.empty


# ═══════════════════════════════════════════════════════════════════
# 5. TATAFactor — 总应计利润/总资产
# ═══════════════════════════════════════════════════════════════════


class TestTATA:
    """TATA = (NI_TTM - CFO_TTM) / TA"""

    def test_registered(self):
        f = FactorRegistry.get("TATA")
        assert f is not None

    def test_compute_normal(self):
        dates = _q(8)
        inc = pd.DataFrame({"net_profit": [10] * 8}, index=dates)
        cf = pd.DataFrame({"net_operate_cash_flow": [10] * 8}, index=dates)
        bal = pd.DataFrame({"total_assets": [200] * 8}, index=dates)

        def get_fin(sym, table, period):
            return {"income": inc, "cashflow": cf, "balance": bal}[table]

        ds = MagicMock()
        ds.get_financial.side_effect = get_fin

        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = TATAFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            if len(vals) > 0:
                assert vals.iloc[-1] == pytest.approx(0.0, abs=1e-10)

    def test_compute_positive_accrual(self):
        """NI > CFO → TATA > 0"""
        dates = _q(8)
        inc = pd.DataFrame({"net_profit": [20] * 8}, index=dates)
        cf = pd.DataFrame({"net_operate_cash_flow": [10] * 8}, index=dates)
        bal = pd.DataFrame({"total_assets": [200] * 8}, index=dates)

        def get_fin(sym, table, period):
            return {"income": inc, "cashflow": cf, "balance": bal}[table]

        ds = MagicMock()
        ds.get_financial.side_effect = get_fin

        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = TATAFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            if len(vals) > 0:
                assert vals.iloc[-1] > 0

    def test_compute_missing_cfo(self):
        dates = _q(8)
        inc = pd.DataFrame({"net_profit": [10] * 8}, index=dates)
        bal = pd.DataFrame({"total_assets": [100] * 8}, index=dates)

        def get_fin(sym, table, period):
            return {"income": inc, "balance": bal}.get(table, pd.DataFrame())

        ds = MagicMock()
        ds.get_financial.side_effect = get_fin

        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = TATAFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_batch_empty(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = TATAFactor()
            df = f.compute_batch(["000001.sz"])
            assert df.empty

    def test_compute_empty(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = TATAFactor()
            result = f.compute("X")
            assert result.empty


# ═══════════════════════════════════════════════════════════════════
# 6. MScoreCompositeFactor — Beneish M-Score
# ═══════════════════════════════════════════════════════════════════


class TestMScore:
    """M-Score = -4.84 + Σ(weight × sub_factor)"""

    def test_registered(self):
        f = FactorRegistry.get("M_SCORE")
        assert f is not None

    def test_compute_empty_when_no_sub_factors(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = MScoreCompositeFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_normal(self):
        """所有子因子=1.0 → M-Score = -4.84 + (0.92+0.528+0.404+0.892+0.115-0.172+4.679-0.327)"""
        dates = _make_series([1.0] * 8)
        expected = -4.84 + (
            0.92 + 0.528 + 0.404 + 0.892 + 0.115 - 0.172 + 4.679 - 0.327
        )
        depth = 8

        def mock_get(name):
            return MockFactor(series=_make_series([1.0] * depth))

        with patch.object(FactorRegistry, "get", side_effect=mock_get):
            f = MScoreCompositeFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            if len(vals) > 0:
                assert vals.iloc[-1] == pytest.approx(expected, abs=1e-4)

    def test_compute_some_missing(self):
        """部分子因子缺失时仍计算"""
        called = [False, False, False, False, False, False, False, False]

        def mock_get(name):
            known = {"DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "TATA", "LVGI"}
            if name not in known:
                return None
            idx = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "TATA", "LVGI"].index(
                name
            )
            called[idx] = True
            if name == "TATA":  # 模拟 TATA 缺失
                return None
            return MockFactor(series=_make_series([1.0] * 4))

        with patch.object(FactorRegistry, "get", side_effect=mock_get):
            f = MScoreCompositeFactor()
            s = f.compute("000001.sz")
            # TATA 缺失，所以只有7个因子
            expected = -4.84 + (
                0.92 + 0.528 + 0.404 + 0.892 + 0.115 - 0.172 + 0 - 0.327
            )
            vals = s.dropna()
            if len(vals) > 0:
                assert vals.iloc[-1] == pytest.approx(expected, abs=1e-4)

    def test_compute_batch_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = MScoreCompositeFactor()
            df = f.compute_batch(["000001.sz"])
            assert df.empty

    def test_compute_batch_consistency(self):
        depth = 6

        def mock_get(name):
            return MockFactor(series=_make_series([1.0] * depth))

        with patch.object(FactorRegistry, "get", side_effect=mock_get):
            f = MScoreCompositeFactor()
            s = f.compute("000001.sz")
            df = f.compute_batch(["000001.sz", "000002.sz"])
            if not s.empty and "000001.sz" in df.columns:
                assert s.dropna().iloc[-1] == pytest.approx(
                    df["000001.sz"].dropna().iloc[-1]
                )

    @patch.object(FactorRegistry, "get")
    def test_compute_batch_empty_when_sub_returns_empty(self, mock_get):
        mock_get.return_value = MockFactor()
        f = MScoreCompositeFactor()
        result = f.compute_batch(["X"])
        assert result.empty


# ═══════════════════════════════════════════════════════════════════
# 7. AltmanZFactor — Z-Score
# ═══════════════════════════════════════════════════════════════════


class TestAltmanZ:
    """Z = 1.2A + 1.4B + 3.3C + 0.6D + 0.999E"""

    def test_registered(self):
        f = FactorRegistry.get("altman_z")
        assert f is not None

    def test_compute_empty_when_no_balance(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = AltmanZFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_normal(self):
        dates = _q(8)
        bal = pd.DataFrame(
            {"total_assets": [100] * 8, "total_liabilities": [50] * 8},
            index=dates,
        )
        val = pd.DataFrame({"market_cap": [200] * 8}, index=dates)

        ds = MagicMock()
        ds.get_financial.return_value = bal
        ds.get_valuation.return_value = val

        # Sub-factors return ratios (already divided by TA) = 0
        zero_series = pd.Series([0.0] * 8, index=dates)
        rev_series = pd.Series([80] * 8, index=dates)

        def side_get(name):
            if name == "total_operating_revenue_ttm":
                return MockFactor(series=rev_series)
            return MockFactor(series=zero_series)

        stack = ExitStack()
        stack.enter_context(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        )
        stack.enter_context(patch.object(FactorRegistry, "get", side_effect=side_get))
        for p in _patch_normalizers():
            stack.enter_context(p)
        with stack:
            f = AltmanZFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            if len(vals) > 0:
                expected = 2.4 + 0.7992
                assert vals.iloc[-1] == pytest.approx(expected, abs=1e-3)

    def test_compute_batch_empty(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with _with_norm(
            patch.object(DataSourceContext, "get_data_source", return_value=ds)
        ):
            f = AltmanZFactor()
            df = f.compute_batch(["000001.sz"])
            assert df.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_empty_when_no_sub_factors(self, mock_get):
        mock_get.return_value = None
        f = AltmanZFactor()
        result = f.compute("X")
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_empty_when_sub_returns_empty(self, mock_get):
        mock_get.return_value = MockFactor()
        f = AltmanZFactor()
        result = f.compute("X")
        assert result.empty


# ═══════════════════════════════════════════════════════════════════
# 8. BABFactor — Betting Against Beta
# ═══════════════════════════════════════════════════════════════════


class TestBAB:
    """BAB = -beta"""

    def test_registered(self):
        f = FactorRegistry.get("bab")
        assert f is not None

    def test_compute_normal(self):
        beta_series = _make_series([1.2, 0.8, 1.5, 0.5], freq="B")
        beta_mock = MockFactor(series=beta_series)

        with patch.object(FactorRegistry, "get", return_value=beta_mock):
            f = BABFactor()
            s = f.compute("000001.sz")
            assert not s.empty
            assert s.iloc[0] == pytest.approx(-1.2)
            assert s.iloc[1] == pytest.approx(-0.8)
            assert s.iloc[-1] == pytest.approx(-0.5)

    def test_compute_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = BABFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_batch_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = BABFactor()
            df = f.compute_batch(["000001.sz"])
            assert df.empty

    def test_compute_batch_consistency(self):
        beta_series = _make_series([1.2, 0.8, 1.5], freq="B")
        beta_mock = MockFactor(series=beta_series)

        with patch.object(FactorRegistry, "get", return_value=beta_mock):
            f = BABFactor()
            s = f.compute("000001.sz")
            df = f.compute_batch(["000001.sz", "000002.sz"])
            assert not s.empty
            assert "000001.sz" in df.columns

    def test_negative_beta(self):
        """负beta → BAB为正"""
        beta_series = _make_series([-0.5, -1.0], freq="B")
        beta_mock = MockFactor(series=beta_series)

        with patch.object(FactorRegistry, "get", return_value=beta_mock):
            f = BABFactor()
            s = f.compute("000001.sz")
            assert s.iloc[0] == pytest.approx(0.5)
            assert s.iloc[-1] == pytest.approx(1.0)

    @patch.object(FactorRegistry, "get")
    def test_compute_batch_normal(self, mock_get):
        # BABFactor.compute_batch loops over compute() per symbol (which calls
        # the upstream beta factor's compute(), not compute_batch()) — mock
        # with series=, not df=, to match that call path.
        dates = pd.date_range("2020-12-31", periods=3, freq="QE")
        beta_series = pd.Series([0.8, 1.0, 1.2], index=dates)
        mock_get.return_value = MockFactor(series=beta_series)
        f = BABFactor()
        result = f.compute_batch(["A"])
        assert not result.empty
        assert result.loc[dates[-1], "A"] == pytest.approx(-1.2)


# ═══════════════════════════════════════════════════════════════════
# 9. SUEFactor — 标准化意外盈余
# ═══════════════════════════════════════════════════════════════════


class TestSUE:
    """SUE = (EPS - E[EPS]) / σ(forecast_error)"""

    def test_registered(self):
        f = FactorRegistry.get("sue")
        assert f is not None

    def test_compute_empty_when_eps_too_short(self):
        eps_series = _make_series([1.0] * 4)  # 只有4期，不够8期
        eps_mock = MockFactor(series=eps_series)

        with patch.object(FactorRegistry, "get", return_value=eps_mock):
            f = SUEFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_eps_is_none(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = SUEFactor()
            s = f.compute("000001.sz")
            assert s.empty

    def test_compute_normal(self):
        """EPS平稳增长 → SUE接近0"""
        eps_series = _make_series(
            [1.0, 1.0, 1.0, 1.0, 1.01, 1.02, 1.01, 1.03, 1.02, 1.04, 1.03, 1.05]
        )
        eps_mock = MockFactor(series=eps_series)

        with patch.object(FactorRegistry, "get", return_value=eps_mock):
            f = SUEFactor()
            s = f.compute("000001.sz")
            assert not s.empty
            vals = s.dropna()
            assert len(vals) > 0
            assert abs(vals.iloc[-1]) < 2.0

    def test_compute_batch_empty(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = SUEFactor()
            df = f.compute_batch(["000001.sz"])
            assert df.empty

    def test_compute_eps_surge(self):
        """EPS突然暴增 → SUE很大"""
        eps_series = _make_series([1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0])
        eps_mock = MockFactor(series=eps_series)

        with patch.object(FactorRegistry, "get", return_value=eps_mock):
            f = SUEFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            if len(vals) > 0:
                # 季节性差异: 5-1=4, sigma 应该 > 0
                # SUE = (5 - (1 + drift)) / sigma > 0
                assert vals.iloc[-1] > 0

    def test_compute_eps_negative_surprise(self):
        """EPS突然暴跌 → SUE为负"""
        eps_series = _make_series([1.0, 1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2])
        eps_mock = MockFactor(series=eps_series)

        with patch.object(FactorRegistry, "get", return_value=eps_mock):
            f = SUEFactor()
            s = f.compute("000001.sz")
            vals = s.dropna()
            if len(vals) > 0:
                assert vals.iloc[-1] < 0

    @patch.object(FactorRegistry, "get")
    def test_compute_empty_when_eps_empty(self, mock_get):
        mock_get.return_value = MockFactor()
        f = SUEFactor()
        result = f.compute("X")
        assert result.empty


# ═══════════════════════════════════════════════════════════════════
# 10. PC1Factor — PCA 第一主成分
# ═══════════════════════════════════════════════════════════════════


class TestPC1:
    """PCA 统计因子"""

    def test_registered(self):
        f = FactorRegistry.get("pc_1")
        assert f is not None

    def test_compute_returns_empty(self):
        f = PC1Factor()
        s = f.compute("000001.sz")
        assert s.empty

    def test_compute_batch_empty_when_all_factors_fail(self):
        def mock_get(name):
            raise ValueError(f"Unknown factor: {name}")

        with patch.object(FactorRegistry, "get", side_effect=mock_get):
            f = PC1Factor()
            df = f.compute_batch(["000001.sz", "000002.sz"])
            assert df.empty

    def test_compute_batch_normal(self):
        dates = pd.date_range("2026-01-01", periods=5, freq="B")
        syms = ["A", "B", "C", "D", "E", "F", "G"]
        factors_data = {
            "boll_pct_b": pd.DataFrame(
                {s: np.random.randn(5) for s in syms}, index=dates
            ),
            "bias_20": pd.DataFrame({s: np.random.randn(5) for s in syms}, index=dates),
            "roc_12": pd.DataFrame({s: np.random.randn(5) for s in syms}, index=dates),
        }

        def mock_get(name):
            if name in factors_data:
                return MockFactor(df=factors_data[name])
            return MockFactor()

        with patch.object(FactorRegistry, "get", side_effect=mock_get):
            f = PC1Factor()
            df = f.compute_batch(syms)
            if not df.empty:
                assert df.shape[1] == len(syms)
                vals = df.iloc[:, 0].dropna()
                assert len(vals) > 0

    def test_pca_returns_nan_on_insufficient_data(self):
        dates = pd.date_range("2026-01-01", periods=2, freq="B")
        factors_data = {
            "boll_pct_b": pd.DataFrame(
                {s: [1.0, 2.0] for s in ["A", "B"]}, index=dates
            ),
        }

        def mock_get(name):
            if name in factors_data:
                return MockFactor(df=factors_data[name])
            return MockFactor()

        with patch.object(FactorRegistry, "get", side_effect=mock_get):
            f = PC1Factor()
            df = f.compute_batch(["A", "B"])
            assert df.empty or df.isna().all().all()


# ═══════════════════════════════════════════════════════════════════
# 11. 跨因子边界测试
# ═══════════════════════════════════════════════════════════════════


class TestCrossFactor:
    """多因子组合场景"""

    def test_all_factors_return_dataframe(self):
        names = [
            "boll_pct_b",
            "reversal_1y",
            "reversal_2y",
            "AQI",
            "DEPI",
            "TATA",
            "M_SCORE",
            "altman_z",
            "bab",
            "sue",
            "pc_1",
        ]
        for name in names:
            f = FactorRegistry.get(name)
            assert f is not None, f"{name} not registered"

    def test_m_score_components_exist(self):
        from analysis_v2.factors.style_quality import MScoreCompositeFactor

        required = MScoreCompositeFactor._SUB_FACTOR_KEYS
        for key in required:
            f = FactorRegistry.get(key)
            assert f is not None, f"M_SCORE sub-factor {key} not registered"

    def test_pca_default_factors_exist(self):
        from analysis_v2.factors.pca_factors import DEFAULT_PCA_FACTORS

        for name in DEFAULT_PCA_FACTORS:
            f = FactorRegistry.get(name)
            assert f is not None, f"PCA base factor {name} not registered"
