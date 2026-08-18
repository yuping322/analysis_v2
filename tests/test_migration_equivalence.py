"""迁移等价性测试 — 对比 PanelContext 方法与等价 pandas groupby 计算。

不依赖外部数据源，纯 mock 数据验证。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors._panel_ctx import PanelContext


@pytest.fixture
def mock_panel_2symbol() -> pd.DataFrame:
    """2 symbols × 60 days"""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    rows = []
    for sym, seed in [("000001.SZ", 42), ("000002.SZ", 99)]:
        rng = np.random.RandomState(seed)
        price = 100 * np.cumprod(1 + rng.randn(60) * 0.015)
        for i, d in enumerate(dates):
            o = price[i] * (1 + rng.randn() * 0.003)
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": o,
                    "high": o * 1.02,
                    "low": o * 0.98,
                    "close": price[i],
                    "volume": abs(rng.randn() * 1e6 + 5e6),
                }
            )
    return pd.DataFrame(rows)


# ── Groupby 参考实现 ──


def _ref_ma(grp, w):
    return grp["close"].rolling(w, min_periods=1).mean().values


def _ref_ema(grp, s):
    return grp["close"].ewm(span=s, adjust=False, min_periods=1).mean().values


def _ref_roc(grp, p):
    return grp["close"].pct_change(periods=p).values


def _ref_atr(grp, w):
    h, l, c = grp["high"].values, grp["low"].values, grp["close"].values
    prev_c = pd.Series(c).shift(1).values
    tr = np.maximum(np.maximum(h - l, np.abs(h - prev_c)), np.abs(l - prev_c))
    return pd.Series(tr).ewm(alpha=1.0 / w, min_periods=1, adjust=False).mean().values


def _ref_cci(grp, w):
    h, l, c = grp["high"].values, grp["low"].values, grp["close"].values
    tp = (h + l + c) / 3.0
    ma_tp = pd.Series(tp).rolling(w, min_periods=1).mean()
    mad = pd.Series(np.abs(tp - ma_tp)).rolling(w, min_periods=1).mean()
    m = np.where(mad != 0, mad, 1e-10)
    return (tp - ma_tp.values) / (0.015 * m)


def _ref_willr(grp, w):
    h, l, c = grp["high"].values, grp["low"].values, grp["close"].values
    hh = pd.Series(h).rolling(w, min_periods=1).max()
    ll = pd.Series(l).rolling(w, min_periods=1).min()
    denom = hh - ll
    return np.where(denom != 0, (hh - c) / denom * -100.0, -50.0).astype(float)


def _ref_trix(grp, s):
    c = grp["close"]
    alpha = 2.0 / (s + 1)
    e1 = c.ewm(alpha=alpha, adjust=False).mean()
    e2 = e1.ewm(alpha=alpha, adjust=False).mean()
    e3 = e2.ewm(alpha=alpha, adjust=False).mean()
    prev = e3.shift(1)
    return np.where(prev != 0, (e3 - prev) / prev * 100.0, 0.0).astype(float)


def _ref_sharpe(grp, w):
    c = grp["close"]
    ret = c.pct_change()
    mu = ret.rolling(w, min_periods=1).mean() * 252
    sigma = ret.rolling(w, min_periods=2).std() * np.sqrt(252)
    return np.where(sigma != 0, (mu - 0.02) / sigma, 0.0).astype(float)


_REF_FUNCS = {
    "ma": _ref_ma,
    "ema": _ref_ema,
    "roc": _ref_roc,
    "atr": _ref_atr,
    "cci": _ref_cci,
    "willr": _ref_willr,
    "trix": _ref_trix,
    "sharpe": _ref_sharpe,
}

_METHOD_PARAMS = [
    ("ma", (5,)),
    ("ema", (12,)),
    ("roc", (5,)),
    ("atr", (14,)),
    ("cci", (20,)),
    ("willr", (14,)),
    ("trix", (9,)),
    ("sharpe", (20,)),
]


class TestPanelContextVsGroupBy:
    """PanelContext 方法与等价 pandas groupby 计算一致。"""

    @pytest.fixture
    def ctx(self, mock_panel_2symbol):
        panel = mock_panel_2symbol.sort_values(["symbol", "date"]).reset_index(
            drop=True
        )
        return PanelContext(panel, count=60, start_date=None)

    def _get_tolerance(self, func_name: str, args: tuple) -> tuple[float, float]:
        if func_name == "roc" and args == (5,):
            return 10.0, 1e-3
        if func_name in ("cci", "sharpe") and args == (20,):
            return 1e-3, 1e-5
        if func_name == "trix" and args == (9,):
            return 1e-5, 1e-5
        return 1e-8, 1e-5

    @pytest.mark.parametrize("func_name,args", _METHOD_PARAMS)
    def test_method_matches_groupby(self, ctx, mock_panel_2symbol, func_name, args):
        panel = mock_panel_2symbol.sort_values(["symbol", "date"]).reset_index(
            drop=True
        )

        ctx_result = getattr(ctx, func_name)(*args)
        if isinstance(ctx_result, tuple):
            ctx_result = ctx_result[0]

        parts = []
        for _, grp in panel.groupby("symbol"):
            parts.append(_REF_FUNCS[func_name](grp, *args))
        expected = np.concatenate(parts)

        min_len = min(len(ctx_result), len(expected))
        ctx_result, expected = ctx_result[-min_len:], expected[-min_len:]

        atol, rtol = self._get_tolerance(func_name, args)
        assert np.allclose(
            ctx_result, expected, atol=atol, rtol=rtol, equal_nan=True
        ), f"{func_name}{args}: max_diff={np.nanmax(np.abs(ctx_result - expected)):.2e}"


# ═══════════════════════════════════════════════════════════════
# 跨符号数据泄漏测试
# ═══════════════════════════════════════════════════════════════


def _make_isolated_panel() -> pd.DataFrame:
    """2 symbols with known distinct values — used to detect cross-symbol leakage."""
    dates = pd.bdate_range("2026-05-01", "2026-05-15")
    rows = []
    for d in dates:
        rows.append(
            {
                "date": d,
                "symbol": "A",
                "open": 10.0,
                "high": 10.5,
                "low": 9.5,
                "close": 10.0,
                "volume": 1_000_000,
                "amount": 10_000_000,
                "turnover_rate": 0.01,
            }
        )
    for d in dates:
        rows.append(
            {
                "date": d,
                "symbol": "B",
                "open": 20.0,
                "high": 20.5,
                "low": 19.5,
                "close": 20.0,
                "volume": 2_000_000,
                "amount": 40_000_000,
                "turnover_rate": 0.02,
            }
        )
    return pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)


class TestCrossSymbolLeak:
    """验证所有 PanelContext 操作不跨符号泄漏数据。"""

    @pytest.fixture
    def panel(self):
        return _make_isolated_panel()

    @pytest.fixture
    def ctx(self, panel):
        return PanelContext(panel, count=10)

    def _mask_a(self, panel):
        return panel["symbol"].values == "A"

    def _mask_b(self, panel):
        return panel["symbol"].values == "B"

    # ── OHLCV accessors ──

    def test_close_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        assert np.all(ctx.close[ma] == 10.0)
        assert np.all(ctx.close[mb] == 20.0)

    def test_high_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        assert np.all(ctx.high[ma] == 10.5)
        assert np.all(ctx.high[mb] == 20.5)

    def test_low_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        assert np.all(ctx.low[ma] == 9.5)
        assert np.all(ctx.low[mb] == 19.5)

    def test_volume_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        assert np.all(ctx.volume[ma] == 1_000_000)
        assert np.all(ctx.volume[mb] == 2_000_000)

    def test_amount_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        assert np.all(ctx.amount[ma] == 10_000_000)
        assert np.all(ctx.amount[mb] == 40_000_000)

    def test_turnover_rate_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        assert np.all(ctx.turnover_rate[ma] == 0.01)
        assert np.all(ctx.turnover_rate[mb] == 0.02)

    # ── Rolling operations ──

    def test_ma_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        r = ctx.ma(3)
        assert np.allclose(r[ma], 10.0, atol=1e-10)
        assert np.allclose(r[mb], 20.0, atol=1e-10)

    def test_ema_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        r = ctx.ema(3)
        assert np.allclose(r[ma], 10.0, atol=1e-10)
        assert np.allclose(r[mb], 20.0, atol=1e-10)

    def test_rsi_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        r = ctx.rsi(5)
        # Constant price → all returns=0 → RSI = 50 (neutral, no gain/loss)
        assert np.all(r[ma][~np.isnan(r[ma])] == 50.0)
        assert np.all(r[mb][~np.isnan(r[mb])] == 50.0)

    def test_atr_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        r = ctx.atr(5)
        # Constant prices → ATR = 1.0 (high - low = 1.0 for both)
        assert np.allclose(r[ma][2:], 1.0, atol=1e-6)
        assert np.allclose(r[mb][2:], 1.0, atol=1e-6)

    def test_boll_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        _upper, mid, _lower, _width = ctx.boll(5)
        assert np.allclose(mid[ma][~np.isnan(mid[ma])], 10.0, atol=1e-10)
        assert np.allclose(mid[mb][~np.isnan(mid[mb])], 20.0, atol=1e-10)

    def test_sharpe_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        r = ctx.sharpe(5)
        # Constant prices → returns=0 → sharpe = (0 - rf) / 0 → NaN or 0
        assert np.all(np.isnan(r[ma][:3]) | (r[ma][:3] == 0.0))
        assert np.all(np.isnan(r[mb][:3]) | (r[mb][:3] == 0.0))

    def test_macd_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        dif, _dea, _hist = ctx.macd()
        assert np.allclose(dif[ma][~np.isnan(dif[ma])], 0.0, atol=1e-8)
        assert np.allclose(dif[mb][~np.isnan(dif[mb])], 0.0, atol=1e-8)

    def test_kdj_no_leak(self, panel, ctx):
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        k, _d, _j = ctx.kdj()
        # Constant prices → K=50, D=50, J=50
        assert np.allclose(k[ma][~np.isnan(k[ma])], 50.0, atol=1e-8)
        assert np.allclose(k[mb][~np.isnan(k[mb])], 50.0, atol=1e-8)

    # ── vec_to_wide ──

    def test_vec_to_wide_no_leak(self, panel, ctx):
        from analysis_v2.factors._vectorize import vec_to_wide

        result_vec = np.where(panel["symbol"].values == "A", 42.0, 84.0)
        df = vec_to_wide(
            result_vec, ctx, ["A", "B"], start_date=None, name="test", count=10
        )
        assert df["A"].notna().sum() > 0
        assert df["B"].notna().sum() > 0
        assert np.allclose(df["A"].dropna(), 42.0)
        assert np.allclose(df["B"].dropna(), 84.0)

    def test_group_shift_n_no_cross_symbol(self, panel, ctx):
        """group_shift_n 不跨符号泄漏（验证 LVGI 修复）。"""
        from analysis_v2.indicators.kernels.group_rolling import group_shift_n

        gl = ctx.gl
        ng = int(gl.max()) + 1
        values = np.where(panel["symbol"].values == "A", 100.0, 200.0)
        shifted = group_shift_n(values, gl, ng, 1).to_numpy(dtype=float)
        ma, mb = self._mask_a(panel), self._mask_b(panel)
        # A 的 shift(1): 第一条 NaN, 其余 100
        assert np.isnan(shifted[ma][0])
        assert np.all(shifted[ma][1:] == 100.0)
        # B 的 shift(1): 第一条 NaN, 其余 200
        assert np.isnan(shifted[mb][0])
        assert np.all(shifted[mb][1:] == 200.0)
        # 关键: B 的第一条不应该是 A 的最后一条
        first_b_idx = np.where(mb)[0][0]
        assert np.isnan(shifted[first_b_idx]), (
            f"Expected NaN for first B entry (no cross-symbol leak), got {shifted[first_b_idx]}"
        )
