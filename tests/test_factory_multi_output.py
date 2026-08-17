"""
IndicatorFactor 多输出统一路径全面测试。

验证 `_compute_batch_from_panel` 中移除多输出回退后，新的向量化路径
在各种角度下正确工作：

  1. 单输出向后兼容（数值正确性）
  2. 多输出 tuple 类型正确分配
  3. 多输出 dict 类型正确处理
  4. 列命名约定 {output_name}_{symbol}
  5. 边界情况：空面板、空符号列表、单只股票、数据不足
  6. 数值稳定性：inf/-inf、全 NaN 组
  7. 确定性验证（相同输入 = 相同输出）

所有测试使用合成面板数据，不依赖外部数据源。
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors._panel_ctx import PanelContext
from analysis_v2.factors.factory import IndicatorFactor


# ── Helpers ────────────────────────────────────────────────────


def _make_talib_wrapper(name: str, func):
    wrapped_func = getattr(func, "__wrapped__", func)
    wrapped_func.__module__ = "talib.custom"

    @functools.wraps(wrapped_func)
    def wrapper(*args, **kw):
        return func(*args, **kw)

    wrapper.__name__ = name
    return wrapper


def make_panel(
    num_symbols: int = 3,
    num_days: int = 150,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    symbols = sorted([f"{100000 + i}.SZ" for i in range(num_symbols)])
    dates = pd.bdate_range("2024-01-01", periods=num_days, freq="B")
    rows: list[dict[str, Any]] = []
    for sym in symbols:
        price = 10.0 * (1 + 0.3 * symbols.index(sym))
        for d in dates:
            ret = float(rng.normal(0, 0.02))
            price *= 1 + ret
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "close": float(price),
                    "open": float(price * (1 + rng.uniform(-0.005, 0.005))),
                    "high": float(price * (1 + abs(rng.normal(0, 0.01)))),
                    "low": float(price * (1 - abs(rng.normal(0, 0.01)))),
                    "volume": int(rng.integers(100_000, 10_000_000)),
                }
            )
    df = pd.DataFrame(rows)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def make_factor(
    name: str,
    func,
    output_names: list[str],
    inputs: list[str] | None = None,
    params: dict[str, Any] | None = None,
) -> IndicatorFactor:
    """创建无 data_source 的 IndicatorFactor 实例。"""

    class _NoDS(IndicatorFactor):
        @property
        def data_source(self):
            return None

    return _NoDS(
        name=name,
        func=func,
        inputs=inputs or ["close"],
        params=params or {},
        output_names=output_names,
    )


@pytest.fixture(scope="module")
def panel():
    return make_panel(3, 150)


@pytest.fixture(scope="module")
def symbols(panel):
    return sorted(panel["symbol"].unique())


@pytest.fixture(scope="module")
def ctx(panel, symbols):
    return PanelContext(panel, count=150, symbols=symbols)


# ════════════════════════════════════════════════════════════════
# Section 1: 单输出向后兼容
# ════════════════════════════════════════════════════════════════


class TestSingleOutput:
    def test_sma_output_nonempty(self, panel, symbols, ctx):
        def _sma(close):
            return pd.Series(close).rolling(5, min_periods=1).mean().to_numpy()

        fn = _make_talib_wrapper("sma", _sma)
        f = make_factor("test_sma", fn, output_names=["value"])
        result = f._compute_batch_from_panel(ctx, symbols, None, None)
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        # 列名格式: {output_name}_{symbol}
        expected_cols = [f"value_{s}" for s in symbols]
        assert list(result.columns) == expected_cols

    def test_single_output_numerical_correctness(self, panel, symbols, ctx):
        def _sma(close):
            return pd.Series(close).rolling(5, min_periods=1).mean().to_numpy()

        fn = _make_talib_wrapper("sma", _sma)
        f = make_factor("test_sma", fn, output_names=["val"])
        fast = f._compute_batch_from_panel(ctx, symbols, None, None)

        for sym in symbols:
            sym_panel = panel[panel["symbol"] == sym]
            ref = (
                pd.Series(sym_panel["close"].values)
                .rolling(5, min_periods=1)
                .mean()
                .values
            )
            col = f"val_{sym}"
            fast_vals = fast[col].values.astype(float)
            min_len = min(len(fast_vals), len(ref))
            if min_len > 0:
                np.testing.assert_allclose(
                    fast_vals[:min_len], ref[:min_len], atol=1e-8
                )

    def test_all_nan_for_short_data(self):
        def _sma_20(close):
            return pd.Series(close).rolling(20, min_periods=20).mean().to_numpy()

        panel_s = make_panel(2, 3)
        syms = sorted(panel_s["symbol"].unique())
        fn = _make_talib_wrapper("sma20", _sma_20)
        f = make_factor("test_sma20", fn, output_names=["val"])
        ctx_s = PanelContext(panel_s, count=3, symbols=syms)
        result = f._compute_batch_from_panel(ctx_s, syms, None, None)
        assert result.isna().all().all()

    def test_deterministic(self, panel, symbols, ctx):
        def _sma(close):
            return pd.Series(close).rolling(5, min_periods=1).mean().to_numpy()

        fn = _make_talib_wrapper("sma_det", _sma)
        f = make_factor("test_det", fn, output_names=["val"])
        pd.testing.assert_frame_equal(
            f._compute_batch_from_panel(ctx, symbols, None, None),
            f._compute_batch_from_panel(ctx, symbols, None, None),
        )

    def test_single_stock(self):
        panel_1 = make_panel(1, 50)
        syms = sorted(panel_1["symbol"].unique())

        def _sma(close):
            return pd.Series(close).rolling(10, min_periods=1).mean().to_numpy()

        fn = _make_talib_wrapper("sma1", _sma)
        f = make_factor("test_single", fn, output_names=["val"])
        ctx_1 = PanelContext(panel_1, count=50, symbols=syms)
        result = f._compute_batch_from_panel(ctx_1, syms, None, None)
        assert len(result) > 0
        assert list(result.columns) == [f"val_{s}" for s in syms]


# ════════════════════════════════════════════════════════════════
# Section 2: 多输出 tuple 类型
# ════════════════════════════════════════════════════════════════


class TestMultiOutputTuple:
    def test_two_outputs(self, panel, symbols, ctx):
        def _multi(close):
            return (
                pd.Series(close).rolling(5, min_periods=1).mean().to_numpy(),
                pd.Series(close).rolling(5, min_periods=1).std().to_numpy(),
            )

        fn = _make_talib_wrapper("m2", _multi)
        f = make_factor("test_m2", fn, output_names=["mean", "std"])
        result = f._compute_batch_from_panel(ctx, symbols, None, None)
        assert isinstance(result, pd.DataFrame)
        expected = sorted(
            [f"mean_{s}" for s in symbols] + [f"std_{s}" for s in symbols]
        )
        assert sorted(result.columns.tolist()) == expected

    def test_three_outputs(self, panel, symbols, ctx):
        def _three(close):
            return (
                pd.Series(close).rolling(5, min_periods=1).mean().to_numpy(),
                pd.Series(close).rolling(5, min_periods=1).std().to_numpy(),
                pd.Series(close).rolling(5, min_periods=1).max().to_numpy(),
            )

        fn = _make_talib_wrapper("m3", _three)
        f = make_factor("test_m3", fn, output_names=["mean", "std", "max"])
        result = f._compute_batch_from_panel(ctx, symbols, None, None)
        assert result.shape[1] == 3 * len(symbols)

    def test_values_match_reference(self, panel, symbols, ctx):
        def _multi(close):
            return (
                pd.Series(close).rolling(5, min_periods=1).mean().to_numpy(),
                pd.Series(close).rolling(5, min_periods=1).std().to_numpy(),
            )

        fn = _make_talib_wrapper("m_ref", _multi)
        f = make_factor("test_mref", fn, output_names=["mn", "sd"])
        fast = f._compute_batch_from_panel(ctx, symbols, None, None)
        for sym in symbols:
            sp = panel[panel["symbol"] == sym]["close"].values
            ref_mn = pd.Series(sp).rolling(5, min_periods=1).mean().values
            ref_sd = pd.Series(sp).rolling(5, min_periods=1).std().values
            for name, ref in [("mn", ref_mn), ("sd", ref_sd)]:
                col = f"{name}_{sym}"
                fv = fast[col].values.astype(float)
                ml = min(len(fv), len(ref))
                if ml > 0:
                    np.testing.assert_allclose(fv[:ml], ref[:ml], atol=1e-8)

    def test_single_symbol_multi_output(self):
        panel_1 = make_panel(1, 50)
        syms = sorted(panel_1["symbol"].unique())

        def _multi(close):
            return (
                pd.Series(close).rolling(5, min_periods=1).mean().to_numpy(),
                pd.Series(close).rolling(5, min_periods=1).std().to_numpy(),
            )

        fn = _make_talib_wrapper("m1", _multi)
        f = make_factor("test_m1", fn, output_names=["mn", "sd"])
        ctx_1 = PanelContext(panel_1, count=50, symbols=syms)
        result = f._compute_batch_from_panel(ctx_1, syms, None, None)
        assert result.shape[1] == 2
        assert sorted(result.columns) == [f"mn_{syms[0]}", f"sd_{syms[0]}"]

    def test_output_names_longer_than_tuple(self, panel, symbols, ctx):
        def _one(close):
            return (pd.Series(close).rolling(5, min_periods=1).mean().to_numpy(),)

        fn = _make_talib_wrapper("partial", _one)
        f = make_factor("test_partial", fn, output_names=["out1", "out2"])
        result = f._compute_batch_from_panel(ctx, symbols, None, None)
        assert result.shape[1] == 2 * len(symbols)
        # out2 columns should exist but be all NaN
        assert all(result[f"out2_{s}"].isna().all() for s in symbols)


# ════════════════════════════════════════════════════════════════
# Section 3: 多输出 dict 类型
# ════════════════════════════════════════════════════════════════


class TestMultiOutputDict:
    def test_dict_output_assigns_correctly(self, panel, symbols, ctx):
        def _d(close):
            return {
                "a": pd.Series(close).rolling(5, min_periods=1).mean().to_numpy(),
                "b": pd.Series(close).rolling(5, min_periods=1).std().to_numpy(),
            }

        fn = _make_talib_wrapper("md", _d)
        f = make_factor("test_md", fn, output_names=["a", "b"])
        result = f._compute_batch_from_panel(ctx, symbols, None, None)
        expected = sorted([f"a_{s}" for s in symbols] + [f"b_{s}" for s in symbols])
        assert sorted(result.columns.tolist()) == expected

    def test_dict_partial_names(self, panel, symbols, ctx):
        def _d(close):
            return {
                "only_a": pd.Series(close).rolling(5, min_periods=1).mean().to_numpy()
            }

        fn = _make_talib_wrapper("mdp", _d)
        f = make_factor("test_mdp", fn, output_names=["only_a", "missing"])
        result = f._compute_batch_from_panel(ctx, symbols, None, None)
        assert result.shape[1] == 2 * len(symbols)
        assert all(result[f"missing_{s}"].isna().all() for s in symbols)


# ════════════════════════════════════════════════════════════════
# Section 4: 边界条件
# ════════════════════════════════════════════════════════════════


class TestEdgeCases:
    def test_empty_panel(self):
        def _sma(close):
            return pd.Series(close).rolling(5).mean().to_numpy()

        fn = _make_talib_wrapper("empty", _sma)
        f = make_factor("test_empty", fn, output_names=["val"])
        empty_panel = pd.DataFrame(columns=["symbol", "date", "close"])
        ctx_e = PanelContext(empty_panel, count=0, symbols=[])
        assert f._compute_batch_from_panel(ctx_e, [], None, None).empty

    def test_empty_symbols(self, panel, ctx):
        def _sma(close):
            return pd.Series(close).rolling(5).mean().to_numpy()

        fn = _make_talib_wrapper("empty_sym", _sma)
        f = make_factor("test_esym", fn, output_names=["val"])
        assert f._compute_batch_from_panel(ctx, [], None, None).empty

    def test_small_panel_short_timeperiod(self):
        def _sma_20(close):
            return pd.Series(close).rolling(20, min_periods=20).mean().to_numpy()

        panel_s = make_panel(2, 5)
        syms = sorted(panel_s["symbol"].unique())
        fn = _make_talib_wrapper("sma20_s", _sma_20)
        f = make_factor("test_s", fn, output_names=["val"])
        ctx_s = PanelContext(panel_s, count=5, symbols=syms)
        result = f._compute_batch_from_panel(ctx_s, syms, None, None)
        assert isinstance(result, pd.DataFrame)

    def test_inf_values(self):
        def _sma(close):
            return pd.Series(close).rolling(5, min_periods=1).mean().to_numpy()

        fn = _make_talib_wrapper("inf_test", _sma)
        f = make_factor("test_inf", fn, output_names=["val"])
        rng = np.random.default_rng(7)
        syms = ["600001.SZ", "600002.SZ"]
        dates = pd.bdate_range("2024-01-01", periods=50, freq="B")
        rows = []
        for sym in syms:
            price = 10.0
            for d in dates:
                ret = float(rng.normal(0, 0.02))
                price *= 1 + ret
                rows.append(
                    {
                        "date": d,
                        "symbol": sym,
                        "close": float(price),
                        "open": float(price),
                        "high": float(price),
                        "low": float(price),
                        "volume": 1_000_000,
                    }
                )
        rows[10]["close"] = float("inf")
        rows[25]["close"] = float("-inf")
        df = pd.DataFrame(
            rows, columns=["date", "symbol", "close", "open", "high", "low", "volume"]
        )
        df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
        ctx_i = PanelContext(df, count=50, symbols=syms)
        result = f._compute_batch_from_panel(ctx_i, syms, None, None)
        assert isinstance(result, pd.DataFrame)

    def test_nan_group_doesnt_affect_others(self):
        def _sma(close):
            return pd.Series(close).rolling(5, min_periods=1).mean().to_numpy()

        fn = _make_talib_wrapper("nan_g", _sma)
        f = make_factor("test_ng", fn, output_names=["val"])
        panel_n = make_panel(3, 100, seed=2)
        syms = sorted(panel_n["symbol"].unique())
        nan_sym = syms[0]
        panel_n.loc[panel_n["symbol"] == nan_sym, "close"] = np.nan
        ctx_n = PanelContext(panel_n, count=100, symbols=syms)
        result = f._compute_batch_from_panel(ctx_n, syms, None, None)
        assert not result.empty
        for s in syms[1:]:
            assert not result[f"val_{s}"].isna().all()

    def test_large_panel(self):
        def _sma(close):
            return pd.Series(close).rolling(10, min_periods=1).mean().to_numpy()

        fn = _make_talib_wrapper("big", _sma)
        f = make_factor("test_big", fn, output_names=["val"])
        panel_b = make_panel(50, 500, seed=1)
        syms = sorted(panel_b["symbol"].unique())
        ctx_b = PanelContext(panel_b, count=500, symbols=syms)
        result = f._compute_batch_from_panel(ctx_b, syms, None, None)
        assert len(result) > 0 and len(result.columns) == 50
