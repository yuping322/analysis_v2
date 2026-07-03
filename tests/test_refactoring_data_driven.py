"""
因子引擎合并重构 — 数据驱动综合验证 (P0/P1)

用构造的合成数据从多角度验证重构后无回归：
  1. 表达式运算符矩阵 — 40+ 运算符/函数用合成时序数据逐项验证
  2. 面板工具 roundtrip — build_factor_panel → panel_to_multiindex → multiindex_to_panel
  3. mining/factor_panel → data/panel_loader 转发
  4. 评估管线全路径 — FactorReport 走通新路径
  5. 删除模块存量引用扫描
"""

from __future__ import annotations

import importlib
import pathlib
import re
import warnings

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════
# 共享辅助函数
# ═══════════════════════════════════════════════════════════════════

def _make_panel(
    n_dates: int = 60,
    n_stocks: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic date x stock panel."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    return pd.DataFrame(
        rng.random((n_dates, n_stocks)) * 100,
        index=dates,
        columns=symbols,
    )


def _make_ohlcv(n_dates: int = 60, n_stocks: int = 10, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Create synthetic OHLCV data dict."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    base = 100.0 + rng.random((n_dates, n_stocks)) * 10
    return {
        "open": pd.DataFrame(base - rng.random((n_dates, n_stocks)), index=dates, columns=symbols),
        "high": pd.DataFrame(base + rng.random((n_dates, n_stocks)) * 2, index=dates, columns=symbols),
        "low": pd.DataFrame(base - rng.random((n_dates, n_stocks)) * 2, index=dates, columns=symbols),
        "close": pd.DataFrame(base, index=dates, columns=symbols),
        "volume": pd.DataFrame(rng.integers(1e5, 1e7, (n_dates, n_stocks)), index=dates, columns=symbols),
    }


def _expression_result(expr: str, panel: pd.DataFrame, raw: dict | None = None) -> pd.Series | None:
    """Helper to evaluate an expression and return result."""
    from analysis_v2.factors.expression.evaluator import evaluate_panel_expression
    try:
        return evaluate_panel_expression(expr, panel, raw_columns=raw)
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════
# 1. 表达式运算符矩阵 — 40+ 运算符用合成数据逐项验证
# ═══════════════════════════════════════════════════════════════════

class TestExpressionOperatorMatrix:
    """40+ 表达式运算符/函数逐项验证。"""

    def _eval(self, expr: str, panel: pd.DataFrame, raw: dict | None = None) -> pd.Series:
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression
        r = evaluate_panel_expression(expr, panel, raw_columns=raw)
        assert r is not None, f"Expression '{expr}' returned None"
        assert isinstance(r, pd.Series), f"Expression '{expr}' returned {type(r)}"
        return r

    # ── 1a: Basic arithmetic ──

    def test_add(self):
        p = _make_panel(seed=10)
        r = self._eval("S0000 + S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] + p["S0001"])

    def test_sub(self):
        p = _make_panel(seed=11)
        r = self._eval("S0000 - S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] - p["S0001"])

    def test_mul(self):
        p = _make_panel(seed=12)
        r = self._eval("S0000 * S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] * p["S0001"])

    def test_div(self):
        p = _make_panel(seed=13)
        p["S0001"] = p["S0001"] + 0.1  # ensure no zeros
        r = self._eval("S0000 / S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] / p["S0001"])

    def test_pow(self):
        p = _make_panel(seed=14)
        r = self._eval("S0000 ** 2", p)
        pd.testing.assert_series_equal(r, p["S0000"] ** 2)

    def test_negate(self):
        p = _make_panel(seed=15)
        r = self._eval("-S0000", p)
        pd.testing.assert_series_equal(r, -p["S0000"])

    # ── 1b: Comparison ──

    def test_gt(self):
        p = _make_panel(seed=20)
        r = self._eval("S0000 > S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] > p["S0001"])

    def test_lt(self):
        p = _make_panel(seed=21)
        r = self._eval("S0000 < S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] < p["S0001"])

    def test_ge(self):
        p = _make_panel(seed=22)
        r = self._eval("S0000 >= S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] >= p["S0001"])

    def test_le(self):
        p = _make_panel(seed=23)
        r = self._eval("S0000 <= S0001", p)
        pd.testing.assert_series_equal(r, p["S0000"] <= p["S0001"])

    # ── 1c: Unary & math functions ──

    def test_abs(self):
        p = pd.DataFrame({"A": [-5.0, 3.0, -2.0, 0.0, 7.0]}, index=pd.date_range("2026-01-01", periods=5, freq="D"))
        r = self._eval("abs(A)", p)
        pd.testing.assert_series_equal(r, p["A"].abs())

    def test_sqrt(self):
        p = pd.DataFrame({"A": [4.0, 9.0, 16.0, 1.0, 0.0]}, index=pd.date_range("2026-01-01", periods=5, freq="D"))
        r = self._eval("sqrt(A)", p)
        pd.testing.assert_series_equal(r, np.sqrt(p["A"]))

    def test_log(self):
        p = pd.DataFrame({"A": [1.0, 2.0, 5.0, 10.0, 100.0]}, index=pd.date_range("2026-01-01", periods=5, freq="D"))
        r = self._eval("log(A)", p)
        pd.testing.assert_series_equal(r, np.log(p["A"]))

    def test_sign(self):
        p = pd.DataFrame({"A": [-3.0, 0.0, 5.0, -1.5, 2.0]}, index=pd.date_range("2026-01-01", periods=5, freq="D"))
        r = self._eval("sign(A)", p)
        pd.testing.assert_series_equal(r, np.sign(p["A"]))

    # ── 1d: Rolling window (functions.py) ──

    def test_sma(self):
        p = _make_panel(n_dates=30, seed=30)
        r = self._eval("SMA(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).mean())

    def test_ema(self):
        p = _make_panel(n_dates=30, seed=31)
        r = self._eval("EMA(S0000, 10)", p)
        pd.testing.assert_series_equal(r, p["S0000"].ewm(span=10, min_periods=5).mean())

    def test_sum(self):
        p = _make_panel(n_dates=30, seed=32)
        r = self._eval("SUM(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).sum())

    def test_std(self):
        p = _make_panel(n_dates=30, seed=33)
        r = self._eval("STD(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=1).std())

    def test_hhv(self):
        p = _make_panel(n_dates=30, seed=34)
        r = self._eval("HHV(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).max())

    def test_llv(self):
        p = _make_panel(n_dates=30, seed=35)
        r = self._eval("LLV(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).min())

    def test_ave(self):
        p = _make_panel(n_dates=30, seed=36)
        r = self._eval("AVE(S0000, 5)", p)
        pd.testing.assert_series_equal(r, p["S0000"].rolling(5, min_periods=2).mean())

    # ── 1e: Phase 2 time-series operators ──

    def test_ts_sum(self):
        p = _make_panel(n_dates=30, seed=40)
        r = self._eval("ts_sum(close, 5)", p, raw=_make_ohlcv(seed=40))
        assert not r.isna().all()

    def test_ts_mean(self):
        p = _make_panel(n_dates=30, seed=41)
        r = self._eval("ts_mean(close, 5)", p, raw=_make_ohlcv(seed=41))
        assert not r.isna().all()

    def test_ts_max(self):
        p = _make_panel(n_dates=30, seed=42)
        r = self._eval("ts_max(close, 5)", p, raw=_make_ohlcv(seed=42))
        assert not r.isna().all()

    def test_ts_min(self):
        p = _make_panel(n_dates=30, seed=43)
        r = self._eval("ts_min(close, 5)", p, raw=_make_ohlcv(seed=43))
        assert not r.isna().all()

    def test_ts_rank(self):
        p = _make_panel(n_dates=30, seed=44)
        r = self._eval("ts_rank(close, 10)", p, raw=_make_ohlcv(seed=44))
        assert not r.isna().all()

    def test_ts_skewness(self):
        p = _make_panel(n_dates=30, seed=45)
        r = self._eval("ts_skewness(close, 5)", p, raw=_make_ohlcv(seed=45))
        assert not r.isna().all()

    def test_ts_kurtosis(self):
        p = _make_panel(n_dates=30, seed=46)
        r = self._eval("ts_kurtosis(close, 5)", p, raw=_make_ohlcv(seed=46))
        assert not r.isna().all()

    def test_ts_ir(self):
        p = _make_panel(n_dates=30, seed=47)
        r = self._eval("ts_ir(close, 5)", p, raw=_make_ohlcv(seed=47))
        assert not r.isna().all()

    def test_ts_std(self):
        p = _make_panel(n_dates=30, seed=48)
        r = self._eval("ts_std(close, 5)", p, raw=_make_ohlcv(seed=48))
        assert not r.isna().all()

    def test_ts_product(self):
        p = _make_panel(n_dates=30, seed=49)
        r = self._eval("ts_product(close, 5)", p, raw=_make_ohlcv(seed=49))
        assert not r.isna().all()

    def test_ts_corr(self):
        raw = _make_ohlcv(seed=50)
        p = _make_panel(n_dates=30, seed=50)
        r = self._eval("ts_corr(close, volume, 5)", p, raw=raw)
        assert not r.isna().all()

    def test_ts_cov(self):
        raw = _make_ohlcv(seed=51)
        p = _make_panel(n_dates=30, seed=51)
        r = self._eval("ts_cov(close, volume, 5)", p, raw=raw)
        assert not r.isna().all()

    def test_ts_argmax(self):
        p = _make_panel(n_dates=30, seed=52)
        r = self._eval("ts_argmax(close, 5)", p, raw=_make_ohlcv(seed=52))
        assert not r.isna().all()

    def test_ts_argmin(self):
        p = _make_panel(n_dates=30, seed=53)
        r = self._eval("ts_argmin(close, 5)", p, raw=_make_ohlcv(seed=53))
        assert not r.isna().all()

    # ── 1f: Boolean / state operators ──

    def test_cross(self):
        p = _make_panel(n_dates=30, seed=60)
        r = self._eval("cross(S0000, S0001)", p)
        assert isinstance(r, pd.Series)

    def test_every(self):
        p = _make_panel(n_dates=30, seed=61)
        r = self._eval("every(S0000 > 50, 3)", p)
        assert isinstance(r, pd.Series)

    def test_exist(self):
        p = _make_panel(n_dates=30, seed=62)
        r = self._eval("exist(S0000 > 50, 3)", p)
        assert isinstance(r, pd.Series)

    def test_count(self):
        p = _make_panel(n_dates=30, seed=63)
        r = self._eval("count(S0000 > 50, 5)", p)
        assert isinstance(r, pd.Series)

    def test_barslast(self):
        p = _make_panel(n_dates=30, seed=64)
        r = self._eval("barslast(S0000 > 50)", p)
        assert isinstance(r, pd.Series)

    def test_barslastcount(self):
        p = _make_panel(n_dates=30, seed=65)
        r = self._eval("barslastcount(S0000 > 50)", p)
        assert isinstance(r, pd.Series)

    def test_between(self):
        p = _make_panel(n_dates=30, seed=66)
        r = self._eval("between(S0000, 30, 70)", p)
        pd.testing.assert_series_equal(r, (p["S0000"] >= 30) & (p["S0000"] <= 70))

    def test_where(self):
        p = _make_panel(n_dates=30, seed=67)
        r = self._eval("where(S0000 > 50, S0001, 0)", p)
        pd.testing.assert_series_equal(r, p["S0001"].where(p["S0000"] > 50, 0))

    def test_slope(self):
        p = _make_panel(n_dates=30, seed=68)
        r = self._eval("slope(close, 5)", p, raw=_make_ohlcv(seed=68))
        assert not r.isna().all()

    # ── 1g: Cross-sectional operators ──

    def test_cs_std(self):
        p = _make_panel(n_dates=10, n_stocks=8, seed=70)
        r = self._eval("cs_std(S0000)", p)
        cs = p.std(axis=1)
        assert np.isclose(r.iloc[0], cs.iloc[0], rtol=1e-5)

    def test_cs_skew(self):
        p = _make_panel(n_dates=10, n_stocks=8, seed=71)
        r = self._eval("cs_skew(S0000)", p)
        cs = p.skew(axis=1)
        assert not r.isna().all()

    def test_cs_quantile(self):
        p = _make_panel(n_dates=10, n_stocks=8, seed=72)
        r = self._eval("cs_quantile(S0000, 0.5)", p)
        cs = p.quantile(0.5, axis=1)
        assert not r.isna().all()

    # ── 1h: Other utilities ──

    def test_normalize(self):
        p = _make_panel(n_dates=15, n_stocks=5, seed=80)
        r = self._eval("normalize(S0000)", p)
        assert not r.isna().all()

    def test_pasteurize(self):
        p = _make_panel(n_dates=15, n_stocks=5, seed=81)
        r = self._eval("pasteurize(S0000)", p)
        assert not r.isna().all()

    def test_bucket(self):
        p = _make_panel(n_dates=15, n_stocks=5, seed=82)
        r = self._eval("bucket(S0000, 5)", p)
        assert not r.isna().all()

    def test_humpdecay(self):
        p = _make_panel(n_dates=30, n_stocks=5, seed=83)
        r = self._eval("humpdecay(close, 0.01)", p, raw=_make_ohlcv(seed=83))
        assert not r.isna().all()

    def test_days_from_last_change(self):
        p = _make_panel(n_dates=30, n_stocks=5, seed=84)
        r = self._eval("days_from_last_change(S0000)", p)
        assert not r.isna().all()

    # ── 1i: Compound / nested expressions ──

    def test_nested_arithmetic(self):
        p = _make_panel(seed=90)
        r = self._eval("(S0000 + S0001) * S0002 - S0003 / (S0004 + 0.1)", p)
        expected = (p["S0000"] + p["S0001"]) * p["S0002"] - p["S0003"] / (p["S0004"] + 0.1)
        pd.testing.assert_series_equal(r, expected)

    def test_mixed_phase1_phase2(self):
        raw = _make_ohlcv(seed=91)
        p = _make_panel(n_dates=30, seed=91)
        r = self._eval("SMA(close, 5) + ts_rank(close, 10)", p, raw=raw)
        assert not r.isna().all()

    def test_nested_ts_functions(self):
        raw = _make_ohlcv(seed=92)
        p = _make_panel(n_dates=30, seed=92)
        r = self._eval("ts_rank(ts_sum(close, 5), 10)", p, raw=raw)
        assert not r.isna().all()

    # ── 1j: Edge cases ──

    def test_all_nan_input(self):
        p = pd.DataFrame({"A": np.nan, "B": np.nan}, index=pd.date_range("2026-01-01", periods=5, freq="D"))
        r = _expression_result("A + B", p)
        assert r is not None and r.isna().all()

    def test_inf_input(self):
        p = pd.DataFrame({"A": [1.0, np.inf, 3.0, -np.inf, 5.0]}, index=pd.date_range("2026-01-01", periods=5, freq="D"))
        r = _expression_result("A + 1", p)
        assert r is not None

    def test_unsafe_expression_returns_nan(self):
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression
        p = _make_panel(seed=99)
        r = evaluate_panel_expression("eval('print(1)')", p)
        assert r.isna().all(), "Unsafe expression should return NaN"

    def test_missing_column(self):
        p = _make_panel(seed=100)
        r = _expression_result("NONEXISTENT + S0001", p)
        assert r is not None

    def test_raw_columns_none(self):
        p = _make_panel(seed=101)
        r = self._eval("S0000 + S0001", p, raw=None)
        pd.testing.assert_series_equal(r, p["S0000"] + p["S0001"])

    def test_division_by_scalar(self):
        p = _make_panel(seed=102)
        r = self._eval("S0000 / 2", p)
        pd.testing.assert_series_equal(r, p["S0000"] / 2)


# ═══════════════════════════════════════════════════════════════════
# 2. 面板工具 roundtrip
# ═══════════════════════════════════════════════════════════════════

class TestPanelUtilsDataDriven:
    """所有 5 个面板工具函数的功能验证。"""

    def test_build_factor_panel_from_dict(self):
        from analysis_v2.core.panel import build_factor_panel
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C"]
        d = {
            "mom": pd.DataFrame(np.random.randn(10, 3), index=dates, columns=symbols),
            "vol": pd.DataFrame(np.random.randn(10, 3), index=dates, columns=symbols),
        }
        r = build_factor_panel(d, "mom")
        pd.testing.assert_frame_equal(r, d["mom"])

    def test_build_factor_panel_from_dict_missing_key(self):
        from analysis_v2.core.panel import build_factor_panel
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C"]
        d = {"mom": pd.DataFrame(np.random.randn(10, 3), index=dates, columns=symbols)}
        with pytest.raises(KeyError):
            build_factor_panel(d, "nonexistent")

    def test_build_factor_panel_from_dict_no_name(self):
        from analysis_v2.core.panel import build_factor_panel
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C"]
        d = {"mom": pd.DataFrame(np.random.randn(10, 3), index=dates, columns=symbols)}
        with pytest.raises(ValueError):
            build_factor_panel(d, None)

    def test_build_factor_panel_from_series(self):
        from analysis_v2.core.panel import build_factor_panel
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = ["A", "B"]
        s = pd.Series(
            np.random.randn(10),
            index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]),
        )
        r = build_factor_panel(s)
        assert isinstance(r, pd.DataFrame)
        assert r.shape == (5, 2)

    def test_build_factor_panel_from_series_all_nan(self):
        from analysis_v2.core.panel import build_factor_panel
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        symbols = ["A", "B"]
        s = pd.Series(
            np.nan,
            index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]),
        )
        r = build_factor_panel(s)
        assert r.isna().all().all()

    def test_build_factor_panel_invalid_type(self):
        from analysis_v2.core.panel import build_factor_panel
        with pytest.raises(TypeError):
            build_factor_panel(42)  # type: ignore[arg-type]

    def test_build_returns_panel_basic(self):
        from analysis_v2.core.panel import build_returns_panel
        dates = pd.date_range("2026-01-01", periods=20, freq="D")
        close = pd.DataFrame(
            100.0 * np.exp(np.cumsum(np.random.randn(20, 5) * 0.01, axis=0)),
            index=dates,
            columns=[f"S{i}" for i in range(5)],
        )
        rp = build_returns_panel(close, periods=[1, 5, 10])
        assert set(rp.keys()) == {1, 5, 10}
        assert rp[1].shape == (19, 5)
        assert rp[5].shape == (15, 5)

    def test_build_returns_panel_empty(self):
        from analysis_v2.core.panel import build_returns_panel
        close = pd.DataFrame(index=pd.DatetimeIndex([]))
        rp = build_returns_panel(close, periods=[1])
        assert all(v.empty for v in rp.values())
        assert len(rp) == 1

    def test_build_returns_panel_single_stock(self):
        from analysis_v2.core.panel import build_returns_panel
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        close = pd.DataFrame(
            {"A": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0]},
            index=dates,
        )
        rp = build_returns_panel(close, periods=[1])
        assert 1 in rp
        expected = close.pct_change().shift(-1).iloc[:-1]
        pd.testing.assert_frame_equal(rp[1], expected)

    def test_align_panels_basic(self):
        from analysis_v2.core.panel import align_panels, build_returns_panel
        dates = pd.date_range("2026-01-01", periods=30, freq="D")
        close = pd.DataFrame(
            100.0 * np.exp(np.cumsum(np.random.randn(30, 5) * 0.01, axis=0)),
            index=dates,
            columns=[f"S{i}" for i in range(5)],
        )
        factor = pd.DataFrame(np.random.randn(30, 5), index=dates, columns=[f"S{i}" for i in range(5)])
        rp = build_returns_panel(close, periods=[1, 5])
        ff, rr = align_panels(factor, rp, min_stocks=2, min_dates=5)
        assert ff is not None
        assert rr is not None
        assert ff.shape[0] == rr[1].shape[0]
        pd.testing.assert_index_equal(ff.index, rr[1].index)
        pd.testing.assert_index_equal(ff.index, rr[5].index)

    def test_panel_to_multiindex_roundtrip(self):
        from analysis_v2.core.panel import panel_to_multiindex, multiindex_to_panel
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C"]
        rng = np.random.default_rng(55)
        panel = pd.DataFrame(rng.random((10, 3)), index=dates, columns=symbols)
        s = panel_to_multiindex(panel, "test_factor")
        assert isinstance(s, pd.Series)
        assert s.index.names == ["date", "symbol"]
        panel_back = multiindex_to_panel(s)
        # panel_to_multiindex sets index name "date"; roundtrip preserves it
        panel_back.index.name = panel.index.name
        panel_back.columns.name = panel.columns.name
        pd.testing.assert_frame_equal(panel, panel_back)

    def test_panel_to_multiindex_nan_handling(self):
        from analysis_v2.core.panel import panel_to_multiindex
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        panel = pd.DataFrame(np.nan, index=dates, columns=["A", "B"])
        s = panel_to_multiindex(panel, "test")
        assert s.empty

    def test_multiindex_to_panel_empty(self):
        from analysis_v2.core.panel import multiindex_to_panel
        s = pd.Series(dtype=float)
        r = multiindex_to_panel(s)
        assert isinstance(r, pd.DataFrame)
        assert r.empty


# ═══════════════════════════════════════════════════════════════════
# 3. mining/factor_panel -> data/panel_loader 转发
# ═══════════════════════════════════════════════════════════════════

class TestMiningFactorPanelForwarding:
    """mining/factor_panel.py 是 data/panel_loader 的转发层。"""

    def test_mining_factor_panel_is_thin_wrapper(self):
        import analysis_v2.mining.factor_panel as mfp
        import analysis_v2.data.panel_loader as dpl
        assert mfp.build_factor_panel is dpl.build_factor_panel
        assert mfp.FACTORS_TO_EXCLUDE is dpl.FACTORS_TO_EXCLUDE
        assert callable(mfp.list_available_factors_in_range)

    def test_mining_factor_panel_no_duplicate_code(self):
        src = pathlib.Path("analysis_v2/mining/factor_panel.py").read_text()
        assert "from analysis_v2.data.panel_loader import" in src

    def test_data_panel_loader_importable(self):
        mod = importlib.import_module("analysis_v2.data.panel_loader")
        assert hasattr(mod, "build_factor_panel")
        assert hasattr(mod, "FACTORS_TO_EXCLUDE")


# ═══════════════════════════════════════════════════════════════════
# 4. 评估管线完整性 — 导入+构造数据验证
# ═══════════════════════════════════════════════════════════════════

class TestEvaluationPipelineFullPath:
    """通过 reporting/ 路径的评估管线，用合成数据验证。"""

    def test_factor_report_importable(self):
        from analysis_v2.evaluation.reporting.factor_report import FactorReport
        assert FactorReport is not None

    def test_statistics_submodule_import_paths(self):
        from analysis_v2.evaluation.statistics.ic_stability import run_stability_audit
        from analysis_v2.evaluation.statistics.fdr import FDRController
        from analysis_v2.evaluation.statistics.dsr import compute_dsr
        from analysis_v2.evaluation.statistics.orthogonality import compute_orthogonality
        from analysis_v2.evaluation.statistics.quality_gate import QualityGate
        assert callable(run_stability_audit)
        assert callable(compute_dsr)
        assert callable(compute_orthogonality)

    def test_statistics_ic_path_works(self):
        from analysis_v2.evaluation.statistics import QualityGate
        from analysis_v2.evaluation.statistics._types import ICResult
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        symbols = [f"S{i:04d}" for i in range(30)]
        rng = np.random.default_rng(110)
        factor = pd.DataFrame(rng.random((60, 30)), index=dates, columns=symbols)
        fwd_ret = pd.DataFrame(rng.random((60, 30)) * 0.1 - 0.05, index=dates, columns=symbols)
        qg = QualityGate(config={"min_periods": 10})
        ic = qg._analyze_ic(factor, fwd_ret)
        assert isinstance(ic, ICResult)
        assert abs(ic.ic_mean) < 0.5
        assert isinstance(ic.rolling_ic, pd.Series)
        assert len(ic.rolling_ic) <= 60

    def test_reporting_paths(self):
        from analysis_v2.evaluation.reporting import (
            UnifiedEvaluator, OOSCertificate,
        )
        assert UnifiedEvaluator is not None
        assert OOSCertificate is not None

    def test_gate_paths(self):
        from analysis_v2.evaluation.gates import (
            Gate, GateRegistry, FDRGate, DSRGate, QualityGateWrapper,
        )
        assert Gate is not None
        assert FDRGate is not None
        assert issubclass(QualityGateWrapper, Gate)

    def test_backward_compat_public_api(self):
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            from analysis_v2.evaluation import (
                QualityGate, FactorMonitor, FDRController,
                UnifiedEvaluator, OOSCertificate,
            )
            assert QualityGate is not None
            assert UnifiedEvaluator is not None


# ═══════════════════════════════════════════════════════════════════
# 5. 全部删除模块不可达 + 无存量引用
# ═══════════════════════════════════════════════════════════════════

class TestDeletedModulesAudit:
    """所有重构中已删除的模块不可达，无存量引用。"""

    DELETED_MODULES = [
        "analysis_v2.core.expr_eval",
        "analysis_v2.factor_batch.expr_evaluator",
        "analysis_v2.evaluation.core",
        "analysis_v2.evaluation._report_enhancer",
    ]

    DELETED_PACKAGES = [
        "analysis_v2.evaluation.data",
    ]

    def test_deleted_modules_import_fails(self):
        for mod_name in self.DELETED_MODULES:
            with pytest.raises((ModuleNotFoundError, ImportError)):
                importlib.import_module(mod_name)

    def test_deleted_packages_import_fails(self):
        for pkg_name in self.DELETED_PACKAGES:
            with pytest.raises((ModuleNotFoundError, ImportError)):
                importlib.import_module(pkg_name)

    def test_no_stale_references_to_deleted(self):
        stale_patterns = [
            "analysis_v2.core.expr_eval",
            "analysis_v2.factor_batch.expr_evaluator",
            "analysis_v2.evaluation.core",
            "analysis_v2.evaluation.data",
            "from analysis_v2.evaluation import core",
            "from analysis_v2.evaluation import data",
            "analysis_v2.evaluation._report_enhancer",
            "evaluation._report_enhancer",
        ]
        root = pathlib.Path("analysis_v2")
        violators = []
        for pyfile in sorted(root.rglob("*.py")):
            try:
                text = pyfile.read_text()
            except Exception:
                continue
            for pattern in stale_patterns:
                if re.search(r"" + re.escape(pattern) + r"", text):
                    line_num = next(
                        (i + 1 for i, line in enumerate(text.splitlines()) if pattern in line),
                        None,
                    )
                    violators.append(f"{pyfile.relative_to(root)}:{line_num}: {pattern}")
        assert not violators, (
            f"{len(violators)} stale reference(s) to deleted modules:\n"
            + "\n".join(f"  {v}" for v in violators)
        )

    def test_old_files_not_on_disk(self):
        assert not pathlib.Path("analysis_v2/core/expr_eval.py").exists()
        assert not pathlib.Path("analysis_v2/factor_batch/expr_evaluator.py").exists()
        assert not pathlib.Path("analysis_v2/evaluation/core.py").exists()
        assert not pathlib.Path("analysis_v2/evaluation/_report_enhancer.py").exists()
        assert not pathlib.Path("analysis_v2/evaluation/data/__init__.py").exists()
        assert not pathlib.Path("analysis_v2/evaluation/data/alignment.py").exists()
        assert not pathlib.Path("analysis_v2/evaluation/data/neutralization.py").exists()
        assert not pathlib.Path("analysis_v2/evaluation/data/pit.py").exists()

    def test_evaluation_panel_utils_no_functions(self):
        import ast
        tree = ast.parse(pathlib.Path("analysis_v2/evaluation/panel_utils.py").read_text())
        definitions = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        assert not definitions, (
            f"panel_utils.py should have 0 function defs, got: {definitions}"
        )
