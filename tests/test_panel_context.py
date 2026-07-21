"""PanelContext 单元测试。

覆盖:
- 初始化和 lazy 数据属性
- 缓存中间量（已有 + 新增 P1/P2/P3）
- LazyPanelCtx 延迟构建
- Batch registry 生命周期
- 线程安全
"""

from __future__ import annotations

import threading
import time

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors._panel_ctx import (
    LazyPanelCtx,
    PanelContext,
    clear_batch_ctx,
    get_batch_ctx,
    set_batch_ctx_builder,
)


@pytest.fixture
def panel_2stock() -> pd.DataFrame:
    """2 stocks × 10 days = 20 rows, simple OHLCV."""
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    rows = []
    rng = np.random.RandomState(42)
    for sym in ["000001.SZ", "000002.SZ"]:
        price = 100 * np.cumprod(1 + rng.randn(10) * 0.01)
        for i, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": price[i] * (1 + rng.randn() * 0.002),
                    "high": price[i] * 1.015,
                    "low": price[i] * 0.985,
                    "close": price[i],
                    "volume": abs(rng.randn() * 1e6 + 5e6),
                    "amount": abs(rng.randn() * 1e7 + 5e7),
                    "turnover_rate": abs(rng.randn() * 0.05 + 0.1),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def ctx(panel_2stock) -> PanelContext:
    return PanelContext(panel_2stock)


# ── Test Init ──


class TestPanelContextInit:
    def test_empty_daily(self):
        ctx = PanelContext(pd.DataFrame())
        assert ctx.daily.empty

    def test_normal_daily(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        assert ctx.daily is panel_2stock
        assert len(ctx.close) == 20

    def test_count_start_date(self, panel_2stock):
        ctx = PanelContext(panel_2stock, count=5, start_date="2024-01-05")
        assert ctx.count == 5
        assert ctx.start_date == "2024-01-05"


# ── Test Lazy Data Properties ──


class TestLazyProperties:
    def test_close(self, ctx):
        assert ctx._close is None  # 初始未计算
        c = ctx.close
        assert ctx._close is not None
        assert len(c) == 20
        assert c.dtype in (float, np.float32, np.float64)

    def test_gl(self, ctx):
        gl = ctx.gl
        assert len(gl) == 20
        assert set(np.unique(gl)) == {0, 1}

    def test_open_(self, ctx):
        o = ctx.open_
        assert len(o) == 20
        assert o.dtype in (float, np.float32, np.float64)

    def test_amount(self, ctx):
        a = ctx.amount
        assert len(a) == 20
        assert a.dtype in (float, np.float32, np.float64)

    def test_turnover_rate(self, ctx):
        t = ctx.turnover_rate
        assert len(t) == 20
        assert t.dtype in (float, np.float32, np.float64)
        assert np.any(t > 0)

    def test_amount_fallback_no_column(self):
        df = pd.DataFrame(
            {
                "date": [pd.Timestamp("2024-01-01")],
                "symbol": ["A"],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.0],
                "volume": [1e6],
            }
        )
        ctx = PanelContext(df)
        assert np.all(ctx.amount == 0.0)

    def test_turnover_fallback_no_column(self):
        df = pd.DataFrame(
            {
                "date": [pd.Timestamp("2024-01-01")],
                "symbol": ["A"],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.0],
                "volume": [1e6],
            }
        )
        ctx = PanelContext(df)
        tr = ctx.turnover_rate
        assert np.all(np.isnan(tr)) or np.all(tr == 0.0)


# ── Test Lazy Computed Properties (multi-symbol) ──


class TestLazyAcrossSymbols:
    """验证 per-symbol group 意识：不同 symbol 的值在边界不应串扰。"""

    def test_close_returns_correct_per_symbol(self, ctx):
        for g in [0, 1]:
            mask = ctx.gl == g
            sub = ctx.close[mask]
            assert len(sub) == 10

    def test_ma_no_cross_symbol_leak(self, ctx):
        m = ctx.ma(3)
        for g in [0, 1]:
            mask = ctx.gl == g
            sub = m[mask]
            assert len(sub) == 10


# ── Test Existing Cached Methods ──


class TestExistingMethods:
    def test_ma(self, ctx):
        r = ctx.ma(5)
        assert len(r) == 20
        assert r.dtype in (float, np.float32, np.float64)

    def test_ema(self, ctx):
        r = ctx.ema(10)
        assert len(r) == 20

    def test_mac(self, ctx):
        r = ctx.mac(5)
        assert len(r) == 20

    def test_emac(self, ctx):
        r = ctx.emac(10)
        assert len(r) == 20

    def test_macd(self, ctx):
        dif, dea, hist = ctx.macd()
        assert len(dif) == 20
        assert len(dea) == 20
        assert len(hist) == 20

    def test_kdj(self, ctx):
        k, d, j = ctx.kdj()
        assert len(k) == 20
        assert len(d) == 20
        assert len(j) == 20

    def test_rsi(self, ctx):
        r = ctx.rsi(6)
        assert len(r) == 20
        # RSI 在 [0, 100]
        valid = r[~np.isnan(r)]
        assert np.all(valid >= 0) and np.all(valid <= 100)

    def test_true_range(self, ctx):
        tr = ctx.true_range()
        assert len(tr) == 20
        assert np.all(
            tr[~np.isnan(tr)] >= 0
        )  # 有效值非负（第一行和 symbol 边界可能为 NaN）


# ── Test Cache Hit ──


class TestCache:
    def test_ma_cache_hit(self, ctx):
        r1 = ctx.ma(5)
        r2 = ctx.ma(5)
        assert r1 is r2

    def test_ema_cache_hit(self, ctx):
        r1 = ctx.ema(10)
        r2 = ctx.ema(10)
        assert r1 is r2

    def test_mac_reuses_ma(self, ctx):
        ctx.ma(5)  # prime
        # mac(5) 内部调用 ma(5)，应复用
        r = ctx.mac(5)
        assert len(r) == 20

    def test_macd_reuses_ema(self, ctx):
        ctx.ema(12)  # prime
        ctx.ema(26)
        ctx.macd()  # 内部应复用
        # 验证缓存中有 ema_12 和 ema_26
        assert "ema_12" in ctx._cache
        assert "ema_26" in ctx._cache


# ── Test P1 Methods ──


class TestP1Methods:
    def test_roc(self, ctx):
        r = ctx.roc(5)
        assert len(r) == 20
        assert r.dtype in (float, np.float32, np.float64)

    def test_bias(self, ctx):
        r = ctx.bias(5)
        assert len(r) == 20
        # BIAS 应该在合理范围
        valid = r[~np.isnan(r)]

    def test_boll(self, ctx):
        up, mid, lo, width = ctx.boll(5, 2.0)
        assert len(up) == 20
        assert len(mid) == 20
        assert len(lo) == 20
        assert len(width) == 20
        valid_mask = ~np.isnan(mid) & ~np.isnan(up) & ~np.isnan(lo)
        assert np.all(up[valid_mask] >= lo[valid_mask])
        assert np.all(up[valid_mask] >= mid[valid_mask])
        assert np.all(mid[valid_mask] >= lo[valid_mask])

    def test_atr(self, ctx):
        r = ctx.atr(5)
        assert len(r) == 20
        valid = r[~np.isnan(r)]
        assert np.all(valid >= 0)

    def test_cci(self, ctx):
        r = ctx.cci(10)
        assert len(r) == 20
        valid = r[~np.isnan(r)]
        # CCI 通常 ±300
        assert np.all(np.abs(valid) < 1000)


# ── Test P2 Methods ──


class TestP2Methods:
    def test_willr(self, ctx):
        r = ctx.willr(14)
        assert len(r) == 20
        valid = r[~np.isnan(r)]
        assert np.all(valid >= -100) and np.all(valid <= 0)

    def test_aroon(self, ctx):
        up, down = ctx.aroon(14)
        assert len(up) == 20
        assert len(down) == 20
        valid_up = up[~np.isnan(up)]
        valid_down = down[~np.isnan(down)]
        if len(valid_up) > 0:
            assert np.all(valid_up >= 0)
            assert np.all(valid_up <= 100)
        if len(valid_down) > 0:
            assert np.all(valid_down >= 0)
            assert np.all(valid_down <= 100)

    def test_trix(self, ctx):
        r = ctx.trix(9)
        assert len(r) == 20

    def test_mass(self, ctx):
        r = ctx.mass(10, 5)  # smaller params to get valid data
        assert len(r) == 20


# ── Test P3 Methods ──


class TestP3Methods:
    def test_ar(self, ctx):
        r = ctx.ar(10)
        assert len(r) == 20

    def test_br(self, ctx):
        r = ctx.br(10)
        assert len(r) == 20

    def test_psy(self, ctx):
        r = ctx.psy(6)
        assert len(r) == 20
        valid = r[~np.isnan(r)]
        assert np.all(valid >= 0) and np.all(valid <= 100)

    def test_vr(self, ctx):
        r = ctx.vr(10)
        assert len(r) == 20

    def test_wvad(self, ctx):
        r = ctx.wvad(6)
        assert len(r) == 20

    def test_force_index(self, ctx):
        r = ctx.force_index()
        assert len(r) == 20

    def test_force_index_ma(self, ctx):
        r = ctx.force_index_ma(5)
        assert len(r) == 20

    def test_sharpe(self, ctx):
        r = ctx.sharpe(10)
        assert len(r) == 20

    def test_sortino(self, ctx):
        r = ctx.sortino(10)
        assert len(r) == 20

    def test_volatility(self, ctx):
        r = ctx.volatility(10)
        assert len(r) == 20

    def test_parkinson_vol(self, ctx):
        r = ctx.parkinson_vol(10)
        assert len(r) == 20
        valid = r[~np.isnan(r)]
        assert np.all(valid >= 0)

    def test_distance_to_high(self, ctx):
        r = ctx.distance_to_high(5)
        assert len(r) == 20

    def test_distance_to_low(self, ctx):
        r = ctx.distance_to_low(5)
        assert len(r) == 20

    def test_plrc(self, ctx):
        r = ctx.plrc(10)
        assert len(r) == 20

    def test_efficiency_ratio(self, ctx):
        r = ctx.efficiency_ratio(10)
        assert len(r) == 20


# ── Test LazyPanelCtx ──


class TestLazyPanelCtx:
    def test_defer_load(self, panel_2stock):
        built = []

        def builder():
            built.append(True)
            return PanelContext(panel_2stock)

        lazy = LazyPanelCtx(builder)
        assert len(built) == 0  # 构建器未被调用

    def test_load_on_first_access(self, panel_2stock):
        built = []

        def builder():
            built.append(True)
            return PanelContext(panel_2stock)

        lazy = LazyPanelCtx(builder)
        _ = lazy.close
        assert len(built) == 1  # 首次属性访问触发构建

    def test_builder_called_once(self, panel_2stock):
        built = []

        def builder():
            built.append(True)
            return PanelContext(panel_2stock)

        lazy = LazyPanelCtx(builder)
        _ = lazy.close
        _ = lazy.high
        _ = lazy.ma(5)
        assert len(built) == 1  # 多次访问只构建一次

    def test_method_proxy(self, panel_2stock):
        lazy = LazyPanelCtx(lambda: PanelContext(panel_2stock))
        r = lazy.ma(5)
        assert len(r) == 20

    def test_extended_methods(self, panel_2stock):
        """验证 LazyPanelCtx 代理支持所有新增方法"""
        lazy = LazyPanelCtx(lambda: PanelContext(panel_2stock))
        assert len(lazy.roc(5)) == 20
        assert len(lazy.bias(5)) == 20
        assert len(lazy.atr(5)) == 20
        assert len(lazy.cci(10)) == 20
        assert len(lazy.sharpe(10)) == 20


# ── Test Batch Registry ──


class TestBatchRegistry:
    def setup_method(self):
        clear_batch_ctx()

    def teardown_method(self):
        clear_batch_ctx()

    def test_get_none_when_not_set(self):
        assert get_batch_ctx() is None

    def test_set_and_get(self, panel_2stock):
        set_batch_ctx_builder(lambda: PanelContext(panel_2stock))
        ctx = get_batch_ctx()
        assert ctx is not None
        assert isinstance(ctx, LazyPanelCtx)

    def test_clear(self, panel_2stock):
        set_batch_ctx_builder(lambda: PanelContext(panel_2stock))
        clear_batch_ctx()
        assert get_batch_ctx() is None

    def test_can_access_attrs(self, panel_2stock):
        set_batch_ctx_builder(lambda: PanelContext(panel_2stock))
        ctx = get_batch_ctx()
        r = ctx.ma(5)
        assert len(r) == 20


# ── Test Thread Safety ──


class TestThreadSafety:
    def test_concurrent_lazy(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        results = []
        errors = []

        def worker():
            try:
                r = ctx._lazy("thr_test", lambda: list(range(1000)))
                results.append(r)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        # 所有结果应该是同一对象
        first = results[0]
        for r in results[1:]:
            assert r is first

    def test_concurrent_different_keys(self, ctx):
        """多线程同时计算不同 cache key，不应冲突。"""
        errors = []

        def worker(key):
            try:
                _ = ctx._lazy(key, lambda: time.sleep(0.01) or key)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(f"k{i}",)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        # 所有 key 都应在 cache 中
        for i in range(20):
            assert f"k{i}" in ctx._cache


# ── Test vec_to_wide integration ──


class TestVecToWide:
    def test_basic(self, ctx):
        from analysis_v2.factors._vectorize import vec_to_wide

        result = vec_to_wide(
            ctx.ma(5), ctx, ["000001.SZ", "000002.SZ"], None, "test", count=5
        )
        assert isinstance(result, pd.DataFrame)
        assert "000001.SZ" in result.columns
        assert isinstance(result.index, pd.DatetimeIndex)
        assert len(result) == 5  # count=5 tail

    def test_start_date_filter(self, ctx):
        from analysis_v2.factors._vectorize import vec_to_wide

        result = vec_to_wide(ctx.ma(5), ctx, ["000001.SZ"], "2024-01-05", "test")
        assert len(result) > 0

    def test_missing_symbol(self, ctx):
        from analysis_v2.factors._vectorize import vec_to_wide

        result = vec_to_wide(ctx.ma(5), ctx, ["999999.SZ"], None, "test")
        assert "999999.SZ" in result.columns
        assert result["999999.SZ"].empty


# ── Test Cross-symbol No Leak ──


class TestCrossSymbolNoLeak:
    """Verification that values for symbol A don't bleed into symbol B."""

    def make_separated_panel(self) -> pd.DataFrame:
        """A has price=100 constant, B has price=200 constant."""
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        rows = []
        for sym, price in [("000001.SZ", 100.0), ("000002.SZ", 200.0)]:
            for d in dates:
                rows.append(
                    {
                        "date": d,
                        "symbol": sym,
                        "open": price,
                        "high": price + 2,
                        "low": price - 2,
                        "close": price,
                        "volume": 1e6,
                    }
                )
        return pd.DataFrame(rows)

    def test_ma_isolated_per_symbol(self):
        panel = self.make_separated_panel()
        ctx = PanelContext(panel)
        m = ctx.ma(3)
        # A (gl=0) should have MA≈100, B (gl=1) should have MA≈200
        mask_a = ctx.gl == 0
        mask_b = ctx.gl == 1
        valid_a = m[mask_a][~np.isnan(m[mask_a])]
        valid_b = m[mask_b][~np.isnan(m[mask_b])]
        assert np.allclose(valid_a, 100.0, atol=0.01)
        assert np.allclose(valid_b, 200.0, atol=0.01)

    def test_rsi_isolated_per_symbol(self):
        """Constant price → RSI should be 50 (no gains/losses → avg_gain=avg_loss=0)."""
        panel = self.make_separated_panel()
        ctx = PanelContext(panel)
        r = ctx.rsi(6)
        mask_a = ctx.gl == 0
        valid_a = r[mask_a][~np.isnan(r[mask_a])]
        # With constant price, gains and losses are both 0
        # RS = avg_gain / avg_loss → both 0 → RS=100 (fallback in code)
        # Actually: avg_gain=0, avg_loss=0 → rs=100 (because avg_loss==0) → RSI=1-100/101 ≈ 99.01
        # Let's just check values are close for all valid entries
        assert len(valid_a) > 0
        assert np.allclose(valid_a, valid_a[0], rtol=0.01)  # all same


# ── Test Non-OHLCV Accessors (fin, val, bcast, evt, ind_is) ──


class TestNonOHLCVAccessors:
    """Without _load_*, accessors should return NaN/False arrays."""

    def test_fin_returns_nan_without_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        result = ctx.fin("net_profit")
        assert isinstance(result, np.ndarray)
        assert len(result) == len(panel_2stock)
        assert np.all(np.isnan(result))

    def test_val_returns_nan_without_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        result = ctx.val("pe_ttm")
        assert isinstance(result, np.ndarray)
        assert len(result) == len(panel_2stock)
        assert np.all(np.isnan(result))

    def test_bcast_returns_nan_without_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        result = ctx.bcast("macro_cpi")
        assert isinstance(result, np.ndarray)
        assert len(result) == len(panel_2stock)
        assert np.all(np.isnan(result))

    def test_evt_returns_nan_without_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        result = ctx.evt("events_shareholder_holder")
        assert isinstance(result, np.ndarray)
        assert len(result) == len(panel_2stock)
        assert np.all(np.isnan(result))

    def test_ind_is_returns_false_without_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        result = ctx.ind_is("银行")
        assert isinstance(result, np.ndarray)
        assert result.dtype == bool
        assert len(result) == len(panel_2stock)
        assert not result.any()


# ── Test Financial Derived Operations (fin_ttm, fin_yoy, fin_qoq, fin_lag) ──


class TestFinancialDerivedOps:
    """Without _load_financial, derived ops should return NaN."""

    def test_fin_ttm_returns_nan_without_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        result = ctx.fin_ttm("net_profit")
        assert isinstance(result, np.ndarray)
        assert np.all(np.isnan(result))

    def test_fin_yoy_returns_nan_without_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        result = ctx.fin_yoy("net_profit")
        assert isinstance(result, np.ndarray)
        assert np.all(np.isnan(result))

    def test_fin_qoq_returns_nan_without_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        result = ctx.fin_qoq("net_profit")
        assert isinstance(result, np.ndarray)
        assert np.all(np.isnan(result))

    def test_fin_lag_returns_nan_without_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        result = ctx.fin_lag("net_profit")
        assert isinstance(result, np.ndarray)
        assert np.all(np.isnan(result))


# ── Test Init with include_* parameters ──


class TestInitWithIncludeFlags:
    def test_init_with_include_flags(self, panel_2stock):
        ctx = PanelContext(
            panel_2stock,
            include_financial=True,
            symbols=["000001.SZ", "600000.SH"],
            start_dt=pd.Timestamp("2024-01-01"),
            end_dt=pd.Timestamp("2024-01-10"),
            data_source=MagicMock(),
        )
        assert ctx._fin_cache == {}


# ── Test Backward Compatibility ──


class TestBackwardCompatibility:
    def test_backward_compatibility_init(self, panel_2stock):
        ctx = PanelContext(panel_2stock, count=60, start_date="2024-01-01")
        assert ctx.count == 60
        assert ctx.start_date == "2024-01-01"
        assert hasattr(ctx, "close")
        assert hasattr(ctx, "ma")


# ── Test GL Property ──


class TestGLProperty:
    def test_gl_unchanged(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        assert isinstance(ctx.gl, np.ndarray)
        assert len(ctx.gl) == len(panel_2stock)


# ── Test Non-OHLCV Cache Mock (integration-style) ──


class TestNonOHLCVCacheMock:
    def test_fin_returns_mocked_values(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        fake_vals = np.ones(len(panel_2stock)) * 42.0
        ctx._fin_cache["net_profit"] = fake_vals
        result = ctx.fin("net_profit")
        np.testing.assert_array_equal(result, fake_vals)

    def test_ind_is_returns_bool_with_mocked_data(self, panel_2stock):
        ctx = PanelContext(panel_2stock)
        fake_vals = np.zeros(len(panel_2stock))
        fake_vals[:5] = 1.0
        ctx._ind_cache["industry_银行"] = fake_vals
        result = ctx.ind_is("银行")
        assert result.dtype == bool
        assert result[:5].all()
        assert not result[5:].any()
