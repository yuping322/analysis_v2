"""CGO 因子（capital_gain_overhang / cgo_120 / cgo_250 / cgo_twap）回归测试。

锁定本次修复（2026-07-30）：

1. ``_cgo_core`` 函数定义存在且可被 ``cgo_120`` / ``cgo_250`` 调用 ——
   修复前 ``_cgo_core`` 全仓零定义，单股 ``compute()`` 抛 ``NameError``，
   被 ``error_policy="tolerant"`` 静默吞掉 → 因子在 batch 流水线里消失。
2. 三个因子 ``compute_batch`` 不再因 ImportError/NameError 静默失败。
3. ``FactorBase.compute_batch`` 默认实现（循环 ``compute``）的输出与
   逐 symbol ``compute`` 完全等价（max_diff = 0）。
4. 数值合理性：CGO = close/ref_price - 1，落在合适区间，NaN 行为正确。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.capital_gain_overhang import (
    _calc_reference_price,
    _cgo_core,
)

_FACTORS = ["cgo_120", "cgo_250", "cgo_twap"]
_WINDOWS = {"cgo_120": 120, "cgo_250": 250, "cgo_twap": 250}


# ── Mock data source ──────────────────────────────────────────────


class _MockDataSource:
    """给 factor 注入确定性的日线数据，绕开 ``DataSourceContext`` 全局初始化
    （其内部依赖 ``core.symbols.get_stock_pool`` 在 DataFrame 上做 ``if raw:``
    的预存 bug，会触发 ValueError 而阻断测试）。

    数据语义与 ``analysis_v2.data.get_stock_daily`` 对齐：返回宽表，索引是
    DatetimeIndex，列含 close/amount/volume/turnover_rate。
    """

    def __init__(self, close_panel: dict[str, np.ndarray], dates: pd.DatetimeIndex):
        self._close = close_panel
        self._dates = dates

    def get_stock_daily(self, symbol, end_date=None, count=None, adjust="qfq"):
        n = min(count or len(self._dates), len(self._dates))
        if end_date is None:
            end_idx = len(self._dates)
        else:
            idx = self._dates.get_indexer([pd.Timestamp(end_date)])[0]
            end_idx = (idx + 1) if idx >= 0 else len(self._dates)
        end_idx = max(end_idx, n)
        start_idx = max(0, end_idx - n)
        d = self._dates[start_idx:end_idx]
        c = np.asarray(self._close[symbol][start_idx:end_idx], dtype=float)
        return pd.DataFrame(
            {
                "close": c,
                "amount": c * 1000.0,
                "volume": np.maximum(c * 10.0, 1.0),
                "turnover_rate": np.abs(np.diff(c, prepend=c[0])) * 0.1,
            },
            index=d,
        )


def _build_mock(
    seed: int = 42, n_dates: int = 600
) -> tuple[_MockDataSource, list[str], pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = ["000001.SZ", "600000.SH", "000002.SZ", "600519.SH", "002415.SZ"]
    close_panel = {
        s: 100.0 + np.cumsum(rng.standard_normal(n_dates) * 0.5) for s in symbols
    }
    return _MockDataSource(close_panel, dates), symbols, dates


@pytest.fixture
def registered_factors():
    """确保 FactorRegistry 已加载并返回 3 个 CGO 因子实例。"""
    FactorRegistry._ensure_loaded()
    return {name: FactorRegistry.get(name) for name in _FACTORS}


@pytest.fixture
def mock_data_source():
    ds, _, _ = _build_mock()
    DataSourceContext.set_data_source(ds)
    yield ds
    DataSourceContext.set_data_source(None)


# ── 1. _cgo_core 函数契约 ────────────────────────────────────────


class TestCgoCoreFunction:
    """直接测 _cgo_core 模块函数。"""

    def test_cgo_core_is_defined(self):
        """关键回归：_cgo_core 必须在模块顶层定义（修复前 NameError）。"""
        import analysis_v2.factors.capital_gain_overhang as mod

        assert hasattr(mod, "_cgo_core"), "_cgo_core must be defined at module level"
        assert callable(mod._cgo_core)

    def test_cgo_core_returns_cgo_not_ref_price(self):
        """_cgo_core 返回 CGO = close/ref - 1，不是 ref_price 本身。

        ref_price 在 [50, 100] 区间时，CGO 应远小于 1（正常范围 ±0.5）。
        若误返回 ref_price，数值会在 50~100 量级，立刻检测出来。
        """
        rng = np.random.default_rng(1)
        n = 200
        close = 100.0 + rng.standard_normal(n).cumsum() * 0.3
        avg_price = close.copy()
        turnover = np.abs(rng.standard_normal(n)) * 0.01
        cgo = _cgo_core(close, avg_price, turnover, window=100)
        # ref_price 应有效区间是非 NaN 部分，CGO 量级远小于 ref_price
        valid = cgo[~np.isnan(cgo)]
        assert valid.size > 0, "should have valid CGO values for n>2*window"
        assert valid.max() < 5.0, f"CGO not ref_price; got max={valid.max()}"
        assert valid.min() > -5.0, f"CGO not ref_price; got min={valid.min()}"
        # 多数 CGO 落在 ±0.5
        assert np.quantile(np.abs(valid), 0.95) < 2.0

    def test_cgo_core_zero_ref_price_yields_nan(self):
        """ref_price <= 0 时 _cgo_core 返回 NaN，不能 raise 或 inf。"""
        close = np.array([10.0, 11.0, 12.0, 13.0, 14.0] * 20)
        # avg_price=0 会让 _calc_reference_price 的 cost <= 0 路径走 continue,
        # rp 保持 NaN，CGO 应为 NaN 而非 inf
        avg_price = np.zeros_like(close)
        turnover = np.full_like(close, 0.1)
        cgo = _cgo_core(close, avg_price, turnover, window=50)
        assert np.isnan(cgo).all(), "all NaN expected when ref_price cannot be computed"

    def test_cgo_core_short_input_only_nan(self):
        """数据长度小于 window 时 ref_price 全 NaN，CGO 也应全 NaN。"""
        rng = np.random.default_rng(2)
        n = 30  # < window=100
        close = 100.0 + rng.standard_normal(n).cumsum()
        avg_price = close.copy()
        turnover = np.abs(rng.standard_normal(n)) * 0.01
        cgo = _cgo_core(close, avg_price, turnover, window=100)
        assert cgo.shape == close.shape
        assert np.isnan(cgo).all(), "all NaN expected when n < window"

    def test_cgo_core_reuses_calc_reference_price(self):
        """_cgo_core 应在数值上等价于 _calc_reference_price 后做 close/ref - 1。"""
        rng = np.random.default_rng(3)
        n = 250
        close = 100.0 + rng.standard_normal(n).cumsum() * 0.2
        avg_price = close.copy()
        turnover = np.abs(rng.standard_normal(n)) * 0.02
        window = 100
        rp = _calc_reference_price(close, avg_price, turnover, window=window)
        cgo = _cgo_core(close, avg_price, turnover, window=window)
        # 验证逐元素一致：cgo = close/rp - 1 where rp > 0 else NaN
        for i in range(n):
            if np.isnan(rp[i]) or rp[i] <= 0:
                assert np.isnan(cgo[i]), f"idx {i}: rp={rp[i]} -> expected NaN cgo"
            else:
                expected = close[i] / rp[i] - 1.0
                assert np.isclose(cgo[i], expected, rtol=1e-12), (
                    f"idx {i}: cgo={cgo[i]} expected {expected}"
                )


# ── 2. 因子注册与 compute_batch 来源 ──────────────────────────────


class TestFactorRegistration:
    """3 个 CGO 因子都正确注册且 compute_batch 走 FactorBase 默认实现。"""

    def test_three_factors_registered(self, registered_factors):
        for name in _FACTORS:
            assert name in registered_factors, f"{name} not registered"
            assert registered_factors[name] is not None

    def test_compute_batch_inherited_from_factor_base(self, registered_factors):
        """关键回归：3 个因子不能自定义 compute_batch 引用不存在的 helper。"""
        from analysis_v2.factors.base import FactorBase

        for name in _FACTORS:
            f = registered_factors[name]
            cb_class = next(
                (k for k in type(f).__mro__ if "compute_batch" in k.__dict__),
                None,
            )
            assert cb_class is not None, f"{name}: no compute_batch in MRO"
            assert cb_class is FactorBase, (
                f"{name}: compute_batch should come from FactorBase, "
                f"got {cb_class.__name__} (broken override bug must stay removed)"
            )

    def test_compute_batch_default_can_be_called(
        self, registered_factors, mock_data_source
    ):
        """3 个因子调 compute_batch 不会抛 ImportError / NameError。"""
        symbols = ["000001.SZ", "600000.SH"]
        for name in _FACTORS:
            f = registered_factors[name]
            df = f.compute_batch(symbols, end_date="2026-04-15", serial=True)
            assert isinstance(df, pd.DataFrame)
            assert not df.empty, f"{name}: batch returned empty (errors swallowed)"
            assert set(symbols).issubset(set(df.columns)), (
                f"{name}: missing columns {set(symbols) - set(df.columns)}"
            )


# ── 3. batch vs single 等价 ────────────────────────────────────────


class TestBatchSingleEquivalence:
    """FactorBase.compute_batch 默认实现是逐 symbol 调 compute，
    因此 batch 与逐 single 结果应严格相等（max_diff=0）。"""

    @pytest.mark.parametrize("name", _FACTORS)
    def test_batch_matches_single(self, registered_factors, mock_data_source, name):
        f = registered_factors[name]
        symbols = ["000001.SZ", "600000.SH", "000002.SZ", "600519.SH", "002415.SZ"]
        end_date = "2026-04-15"
        batch_df = f.compute_batch(symbols, end_date=end_date, serial=True)
        for sym in symbols:
            single = f.compute(sym, end_date=end_date, count=130)
            assert not single.empty, f"{name}/{sym}: single unexpectedly empty"
            assert sym in batch_df.columns, f"{name}/{sym}: missing in batch columns"
            common = batch_df[sym].index.intersection(single.index)
            assert len(common) > 0, f"{name}/{sym}: no common index"
            diff = float((batch_df[sym].loc[common] - single.loc[common]).abs().max())
            assert diff == 0.0, (
                f"{name}/{sym}: batch != single, max_diff={diff:.2e} "
                f"(default compute_batch should loop compute)"
            )


# ── 4. 数值合理性 ─────────────────────────────────────────────────


class TestNumericalCorrectness:
    """CGO 应在合理区间，符号方向正确，NaN 行为正确。"""

    def test_cgo_value_range(self, registered_factors, mock_data_source):
        """所有 3 个因子的输出应在 [-1, +1] 区间内（极端粗糙上界）。"""
        symbols = ["000001.SZ", "600000.SH", "000002.SZ", "600519.SH", "002415.SZ"]
        for name in _FACTORS:
            f = registered_factors[name]
            batch = f.compute_batch(symbols, end_date="2026-04-15", serial=True)
            valid = batch.melt(value_name="cgo")["cgo"].dropna()
            assert valid.size > 0, f"{name}: all NaN"
            lo, hi = float(valid.min()), float(valid.max())
            assert -1.0 < lo, f"{name}: CGO lower bound violated, min={lo:.4f}"
            assert hi < 1.0, f"{name}: CGO upper bound violated, max={hi:.4f}"

    def test_cgo_when_close_above_ref_is_positive(
        self, registered_factors, mock_data_source
    ):
        """当 close > ref_price 时 CGO > 0；当 close < ref_price 时 CGO < 0。

        用单调上升的 close 序列：ref_price 是滞后的平均成本，
        因此近端 close 必然高于 ref_price，CGO 近端必为正。
        """
        # 单调上升的 close：明显 > ref_price
        dates = pd.bdate_range("2024-01-01", periods=600)
        symbols = ["000001.SZ"]
        close_panel = {s: np.linspace(10.0, 50.0, 600) for s in symbols}
        ds = _MockDataSource(close_panel, dates)
        DataSourceContext.set_data_source(ds)
        try:
            f = registered_factors["cgo_twap"]
            single = f.compute(
                symbols[0], end_date=dates[-1].strftime("%Y-%m-%d"), count=130
            )
            valid = single.dropna()
            assert valid.size > 0
            # 单调上升时 twap 应在 close 之下，CGO 应 >= 0
            assert (valid >= -1e-9).all(), (
                f"monotone up close should produce non-negative CGO, "
                f"got min={valid.min():.4f}"
            )
        finally:
            DataSourceContext.set_data_source(None)

    def test_cgo_short_data_returns_empty_or_nan(self, registered_factors):
        """当历史数据不足 window 时，应返回空/NaN 而非 crash。"""
        dates = pd.bdate_range("2024-01-01", periods=80)  # < min_history=120
        symbols = ["000001.SZ"]
        rng = np.random.default_rng(7)
        close_panel = {s: 100.0 + rng.standard_normal(80).cumsum() for s in symbols}
        ds = _MockDataSource(close_panel, dates)
        DataSourceContext.set_data_source(ds)
        try:
            for name in _FACTORS:
                f = registered_factors[name]
                s = f.compute(symbols[0], end_date=dates[-1].strftime("%Y-%m-%d"))
                # 多数 CGO 应 NaN 或整个 Series 为空（视 error_policy 处理）
                assert s.empty or s.isna().all() or s.isna().mean() > 0.5, (
                    f"{name}: insufficient data should yield mostly NaN/empty, "
                    f"got nan_ratio={s.isna().mean():.2%}"
                )
        finally:
            DataSourceContext.set_data_source(None)


# ── 5. 修复定位（防回退） ─────────────────────────────────────────


class TestRegressionGuards:
    """显式锁定本次修复的反 bug。"""

    def test_no_compute_batch_default_import(self):
        """禁止 ``from .base import compute_batch_default`` 死代码回潮。

        base.py 里没有 compute_batch_default 这个函数（实测 ``rg`` 零匹配），
        任何 factor 引用这个名字都会抛 ImportError —— 这正是原 bug 描述的
        失败路径。本测试确保未来没有人加回来。
        """
        import analysis_v2.factors.capital_gain_overhang as mod

        src = Path(mod.__file__).read_text()
        assert "compute_batch_default" not in src, (
            "compute_batch_default is a phantom name (never defined in base.py); "
            "do not reintroduce ImportError source"
        )

    def test_no_class_level_compute_batch_override(self, registered_factors):
        """3 个 CGO 因子类本身不能定义 compute_batch（应继承 FactorBase 默认实现）。"""
        for name in _FACTORS:
            f = registered_factors[name]
            cls = type(f)
            assert "compute_batch" not in cls.__dict__, (
                f"{name}: should not override compute_batch at class level; "
                f"original bug override must stay removed"
            )

    def test_cgo_core_callable_via_module(self):
        """_cgo_core 必须能从模块顶层 import，并被 cgo_120/cgo_250 的 compute 调到。"""
        import analysis_v2.factors.capital_gain_overhang as mod

        # 顶层有 _cgo_core
        assert hasattr(mod, "_cgo_core")
        # cgo_120/cgo_250 的 compute 内部 _cgo_core 名字解析正确（模块级）
        import inspect

        for fname in ["cgo_120", "cgo_250"]:
            f = FactorRegistry.get(fname)
            src = inspect.getsource(f.compute)
            assert "_cgo_core" in src, f"{fname}.compute should use _cgo_core"
