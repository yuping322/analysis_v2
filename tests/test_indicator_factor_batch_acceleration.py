"""IndicatorFactor batch acceleration with PanelContext.

Verifies:
1. _ctx in compute_batch signature (triggers PanelContext building)
2. fast path (panel) == reference (manual per-group talib numpy call)
3. Multi-output factors fall back gracefully
4. Non-talib factors fall back gracefully
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors._panel_ctx import PanelContext
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.factory import IndicatorFactor

# 本模块验证的是 `IndicatorFactor` 的 PanelContext 加速路径，而它取的探针
# （talib_SMA_5 / talib_RSI_14 / talib_ADX_14）全部由 `technical_talib.py` 注册，
# 那个模块开头就是：
#
#     if not _TALIB_AVAILABLE:
#         logging...info("TA-Lib not available, skipping talib factor registration")
#
# 没有 TA-Lib 时这批名字一条都不会注册成 IndicatorFactor。它们仍然能被
# `FactorRegistry.get()` 取到，但拿到的是 `external_meta` 给每个 meta 表名兜底
# 注册的 `CachedPanelFactor` 占位实例（有强实现时会跳过占位，见
# external_meta.py 的幂等语义说明）——占位没有 `_func`，compute_batch 也没有
# `_ctx` 参数，于是本模块 11 条断言全部落空。
#
# 那**不是**加速路径坏了：`IndicatorFactor.compute_batch` 的 `_ctx` 参数一直
# 都在，装上 TA-Lib 后这批因子照常走快速路径。是探针需要 TA-Lib。
pytest.importorskip(
    "talib", reason="探针因子 talib_* 仅在 TA-Lib 可用时注册（extra: talib）"
)


# ── Helpers ─────────────────────────────────────────────────────────


def _make_talib_wrapper(name: str, func):
    """Create a functools.wraps wrapper so func looks like a talib function
    (has __wrapped__ and __module__ contains 'talib'),
    allowing _compute_batch_from_panel to take the fast numpy path."""
    import functools

    wrapped_func = getattr(func, "__wrapped__", func)
    wrapped_func.__module__ = "talib.custom"

    @functools.wraps(wrapped_func)
    def wrapper(*args, **kw):
        return func(*args, **kw)

    wrapper.__name__ = name
    return wrapper


def make_panel(
    num_symbols: int = 3, num_days: int = 150, seed: int = 42
) -> pd.DataFrame:
    """Synthetic OHLCV panel, long format (date × symbol), sorted by symbol/date."""
    rng = np.random.default_rng(seed)
    symbols = sorted([f"{100000 + i}.SZ" for i in range(num_symbols)])
    dates = pd.bdate_range("2024-01-01", periods=num_days, freq="B")
    rows: list[dict[str, Any]] = []
    for sym in symbols:
        base = 10.0 * (1 + 0.3 * symbols.index(sym))
        price = float(base)
        for d in dates:
            ret = float(rng.normal(0, 0.02))
            price *= 1 + ret
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": float(price * (1 + rng.uniform(-0.005, 0.005))),
                    "high": float(price * (1 + abs(rng.normal(0, 0.01)))),
                    "low": float(price * (1 - abs(rng.normal(0, 0.01)))),
                    "close": float(price),
                    "volume": int(rng.integers(100_000, 10_000_000)),
                }
            )
    df = pd.DataFrame(rows)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def reference_from_panel(
    panel: pd.DataFrame,
    raw_fn,
    input_cols: list[str],
    params: dict[str, Any],
    symbols: list[str],
) -> pd.DataFrame:
    """Manual per-group talib reference — same logic as _compute_batch_from_panel."""
    refs: dict[str, pd.Series] = {}
    for sym, group in panel.groupby("symbol"):
        arrs = [group[c].values for c in input_cols]
        gr = raw_fn(*arrs, **params)
        if isinstance(gr, tuple):
            gr = gr[0]
        refs[sym] = pd.Series(gr, index=pd.DatetimeIndex(group["date"]), name=sym)
    result = pd.concat(list(refs.values()), axis=1).sort_index()
    # Keep only requested symbols in order
    present = [s for s in symbols if s in result.columns]
    return result[present]


# ── Fixtures ────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def panel():
    return make_panel(3, 150)


@pytest.fixture(scope="module")
def symbols(panel):
    return sorted(panel["symbol"].unique())


@pytest.fixture(scope="module")
def ctx(panel):
    syms = sorted(panel["symbol"].unique())
    return PanelContext(panel, count=150, symbols=syms)


# ── Tests ───────────────────────────────────────────────────────────


class TestSignature:
    """_ctx 必须出现在 compute_batch 签名中。"""

    def test_ctx_in_signature(self):
        f = FactorRegistry.get("talib_SMA_5")
        assert "_ctx" in inspect.signature(f.compute_batch).parameters

    def test_ctx_in_signature_rsi(self):
        f = FactorRegistry.get("talib_RSI_14")
        assert "_ctx" in inspect.signature(f.compute_batch).parameters

    def test_ctx_in_signature_adx(self):
        f = FactorRegistry.get("talib_ADX_14")
        assert "_ctx" in inspect.signature(f.compute_batch).parameters


class TestPanelEquivalence:
    """panel 加速结果 == 手动逐组 talib numpy 参考值。"""

    @pytest.mark.parametrize(
        "factor_name, inputs, params",
        [
            ("talib_SMA_5", ["close"], {"timeperiod": 5}),
            ("talib_RSI_14", ["close"], {"timeperiod": 14}),
            ("talib_ATR_14", ["high", "low", "close"], {"timeperiod": 14}),
            ("talib_ADX_14", ["high", "low", "close"], {"timeperiod": 14}),
            ("talib_WILLR_14", ["high", "low", "close"], {"timeperiod": 14}),
            ("talib_STDDEV_20", ["close"], {"timeperiod": 20, "nbdev": 1.0}),
            ("talib_LINEARREG_14", ["close"], {"timeperiod": 14}),
        ],
    )
    def test_registered_factors(
        self, factor_name: str, inputs: list[str], params: dict, panel, symbols, ctx
    ):
        import talib

        f = FactorRegistry.get(factor_name)
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None, f"{factor_name} has no __wrapped__"

        fast = f._compute_batch_from_panel(ctx, symbols, None, None)
        ref = reference_from_panel(panel, raw_fn, inputs, params, symbols)

        common = fast.index.intersection(ref.index)
        fv = fast.loc[common].values.astype(float)
        rv = ref.loc[common].values.astype(float)
        np.testing.assert_allclose(fv, rv, atol=1e-8, err_msg=factor_name)

    def test_talib_trange(self, panel, symbols, ctx):
        from analysis_v2.indicators.talib_wrapper import talib_TRANGE

        import talib

        f = IndicatorFactor(
            "test_TRANGE", talib_TRANGE, inputs=["high", "low", "close"], params={}
        )
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None

        fast = f._compute_batch_from_panel(ctx, symbols, None, None)
        ref = reference_from_panel(panel, raw_fn, ["high", "low", "close"], {}, symbols)

        common = fast.index.intersection(ref.index)
        np.testing.assert_allclose(
            fast.loc[common].values.astype(float),
            ref.loc[common].values.astype(float),
            atol=1e-8,
        )

    def test_talib_natr(self, panel, symbols, ctx):
        from analysis_v2.indicators.talib_wrapper import talib_NATR

        import talib

        f = IndicatorFactor(
            "test_NATR_21",
            talib_NATR,
            inputs=["high", "low", "close"],
            params={"timeperiod": 21},
        )
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None

        fast = f._compute_batch_from_panel(ctx, symbols, None, None)
        ref = reference_from_panel(
            panel, raw_fn, ["high", "low", "close"], {"timeperiod": 21}, symbols
        )

        common = fast.index.intersection(ref.index)
        np.testing.assert_allclose(
            fast.loc[common].values.astype(float),
            ref.loc[common].values.astype(float),
            atol=1e-8,
        )

    def test_talib_ht_dcperiod(self, panel, symbols, ctx):
        from analysis_v2.indicators.talib_wrapper import talib_HT_DCPERIOD

        import talib

        f = IndicatorFactor(
            "test_HT_DCPERIOD", talib_HT_DCPERIOD, inputs=["close"], params={}
        )
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None

        fast = f._compute_batch_from_panel(ctx, symbols, None, None)
        ref = reference_from_panel(panel, raw_fn, ["close"], {}, symbols)

        common = fast.index.intersection(ref.index)
        np.testing.assert_allclose(
            fast.loc[common].values.astype(float),
            ref.loc[common].values.astype(float),
            atol=1e-8,
        )


class TestFallback:
    """非 talib 因子走 super().compute_batch。"""

    def test_non_talib_factor(self, panel, symbols, ctx):
        def twice(close, mult=2.0):
            return close * mult

        f = IndicatorFactor("test_twice", twice, inputs=["close"], params={"mult": 2.0})
        result = f._compute_batch_from_panel(ctx, symbols, None, None)
        assert isinstance(result, pd.DataFrame)
        # verify value = close * 2 (skip if empty — means fallback used real DS w/o data)
        if not result.empty:
            for sym in symbols:
                ref = (
                    panel.loc[panel["symbol"] == sym, "close"].values[-len(result) :]
                    * 2
                )
                np.testing.assert_allclose(result[sym].values, ref, atol=1e-8)


def _reference_multi(panel, raw_fn, input_cols, params, symbols, output_names):
    refs: dict[str, dict[str, pd.Series]] = {name: {} for name in output_names}
    for sym, group in panel.groupby("symbol"):
        arrs = [group[c].values for c in input_cols]
        gr = raw_fn(*arrs, **params)
        if not isinstance(gr, tuple):
            gr = (gr,)
        for name, arr in zip(output_names, gr, strict=False):
            refs[name][sym] = pd.Series(
                arr, index=pd.DatetimeIndex(group["date"]), name=sym
            )
    frames = []
    for name in output_names:
        df = pd.concat(list(refs[name].values()), axis=1).sort_index()
        present = [s for s in symbols if s in df.columns]
        df = df[present]
        df.columns = [f"{name}_{c}" for c in df.columns]
        frames.append(df)
    return pd.concat(frames, axis=1)


class TestMultiOutputEquivalence:
    """多输出 talib 因子现在走向量化 fast path，结果需与逐组参考一致。"""

    def test_mock_single_output_still_works(self, panel, symbols, ctx):
        """Mock 单输出 talib 包装器：fast path 与逐组参考一致。"""

        def _mock_sma(close):
            return pd.Series(close).rolling(5, min_periods=1).mean().to_numpy()

        sma_fn = _make_talib_wrapper("test_sma", _mock_sma)

        class _NoDSIndicatorFactor(IndicatorFactor):
            @property
            def data_source(self):
                return None

        f = _NoDSIndicatorFactor(
            "test_sma",
            sma_fn,
            inputs=["close"],
            params={},
            output_names=["sma"],
        )
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None

        fast = f._compute_batch_from_panel(ctx, symbols, None, None)
        refs: dict[str, pd.Series] = {}
        for sym, group in panel.groupby("symbol"):
            gr = raw_fn(group["close"].values)
            refs[sym] = pd.Series(gr, index=pd.DatetimeIndex(group["date"]), name=sym)
        ref = pd.concat(list(refs.values()), axis=1).sort_index()
        present = [s for s in symbols if s in ref.columns]
        ref = ref[present]

        common = fast.index.intersection(ref.index)
        np.testing.assert_allclose(
            fast.loc[common].values.astype(float),
            ref.loc[common].values.astype(float),
            atol=1e-8,
        )

    def test_mock_multi_output(self, panel, symbols, ctx):
        """Mock 多输出 talib 包装器：fast path 与逐组参考一致。"""

        def _mock_multi(close):
            sma = pd.Series(close).rolling(5, min_periods=1).mean().to_numpy()
            std = pd.Series(close).rolling(5, min_periods=1).std().to_numpy()
            return (sma, std)

        multi_fn = _make_talib_wrapper("test_multi", _mock_multi)

        class _NoDSIndicatorFactor(IndicatorFactor):
            @property
            def data_source(self):
                return None

        f = _NoDSIndicatorFactor(
            "test_multi",
            multi_fn,
            inputs=["close"],
            params={},
            output_names=["sma", "std"],
        )
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None

        fast = f._compute_batch_from_panel(ctx, symbols, None, None)
        ref = _reference_multi(panel, raw_fn, ["close"], {}, symbols, ["sma", "std"])

        common = fast.index.intersection(ref.index)
        cols = sorted(set(fast.columns) & set(ref.columns))
        np.testing.assert_allclose(
            fast.loc[common, cols].values.astype(float),
            ref.loc[common, cols].values.astype(float),
            atol=1e-8,
        )

    def test_real_macd_if_available(self, panel, symbols, ctx):
        """若 talib 可用，验证 MACD 多输出 fast path 正确性。"""
        pytest.importorskip("talib")
        from analysis_v2.indicators.talib_wrapper import talib_MACD

        class _NoDSIndicatorFactor(IndicatorFactor):
            @property
            def data_source(self):
                return None

        f = _NoDSIndicatorFactor(
            "test_MACD",
            talib_MACD,
            inputs=["close"],
            params={},
            output_names=["macd", "signal", "hist"],
        )
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None

        fast = f._compute_batch_from_panel(ctx, symbols, None, None)
        ref = _reference_multi(
            panel, raw_fn, ["close"], {}, symbols, ["macd", "signal", "hist"]
        )

        common = fast.index.intersection(ref.index)
        cols = sorted(set(fast.columns) & set(ref.columns))
        np.testing.assert_allclose(
            fast.loc[common, cols].values.astype(float),
            ref.loc[common, cols].values.astype(float),
            atol=1e-8,
        )


class TestEndToEnd:
    """完整链路：compute_batch(_ctx=None) vs compute_batch(_ctx=PanelContext)。"""

    def test_with_ctx_produces_dataframe(self, panel, symbols, ctx):
        f = FactorRegistry.get("talib_SMA_5")
        result = f._compute_batch_from_panel(ctx, symbols, None, None)
        assert isinstance(result, pd.DataFrame)
        expected_cols = [f"value_{s}" for s in symbols]
        assert list(result.columns) == expected_cols
        assert len(result) > 0

    def test_without_ctx_falls_back(self):
        f = FactorRegistry.get("talib_SMA_5")
        symbols = ["000001.SZ", "000002.SZ"]
        result = f.compute_batch(symbols, count=10)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == symbols


class TestNanBehavior:
    """NaN 位置在 fast 和 reference 之间一致。"""

    @pytest.mark.parametrize(
        "factor_name, params",
        [
            ("talib_SMA_5", {"timeperiod": 5}),
            ("talib_RSI_14", {"timeperiod": 14}),
        ],
    )
    def test_nan_positions(self, factor_name, params, panel, symbols, ctx):
        f = FactorRegistry.get(factor_name)
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None

        fast = f._compute_batch_from_panel(ctx, symbols, None, None)
        ref = reference_from_panel(
            panel, raw_fn, f._inputs or ["close"], params, symbols
        )

        common = fast.index.intersection(ref.index)
        fast_nan = fast.loc[common].isna().values
        ref_nan = ref.loc[common].isna().values
        assert (fast_nan == ref_nan).all(), f"NaN mismatch in {factor_name}"


# ── Regression: col_map 包含 amount ─────────────────────────────


def make_amount_panel(
    num_symbols: int = 2, num_days: int = 20, seed: int = 7
) -> pd.DataFrame:
    """Synthetic OHLCV + amount panel."""
    rng = np.random.default_rng(seed)
    symbols = sorted([f"{200000 + i}.SZ" for i in range(num_symbols)])
    dates = pd.bdate_range("2024-06-01", periods=num_days, freq="B")
    rows: list[dict[str, Any]] = []
    for sym in symbols:
        price = 20.0
        for d in dates:
            ret = float(rng.normal(0, 0.015))
            price *= 1 + ret
            vol = int(rng.integers(500_000, 5_000_000))
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": float(price * (1 + rng.uniform(-0.005, 0.005))),
                    "high": float(price * (1 + abs(rng.normal(0, 0.01)))),
                    "low": float(price * (1 - abs(rng.normal(0, 0.01)))),
                    "close": float(price),
                    "volume": vol,
                    "amount": float(price * vol),
                }
            )
    df = pd.DataFrame(rows)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


class TestAmountInput:
    """_compute_batch_from_panel 正确处理 amount 输入。"""

    @pytest.fixture(scope="class")
    def amount_panel(self):
        return make_amount_panel(2, 20)

    @pytest.fixture(scope="class")
    def amount_symbols(self, amount_panel):
        return sorted(amount_panel["symbol"].unique())

    @pytest.fixture(scope="class")
    def amount_ctx(self, amount_panel, amount_symbols):
        return PanelContext(amount_panel, count=20, symbols=amount_symbols)

    def test_amount_column_used_not_close(
        self, amount_panel, amount_symbols, amount_ctx
    ):
        """amount 输入因子：fast 路径用 amount 列而非回退到 close。"""
        amount_factor = _make_talib_wrapper(
            "test_amount_scale",
            lambda amount: amount / 1_000_000.0,
        )
        f = IndicatorFactor(
            "test_amount_scale",
            amount_factor,
            inputs=["amount"],
            params={},
        )
        result = f._compute_batch_from_panel(amount_ctx, amount_symbols, None, None)
        assert not result.empty
        for sym in amount_symbols:
            col = f"value_{sym}"
            expected = (
                amount_panel.loc[amount_panel["symbol"] == sym, "amount"].values[
                    -len(result) :
                ]
                / 1_000_000.0
            )
            np.testing.assert_allclose(
                result[col].values,
                expected,
                atol=1e-8,
                err_msg=f"amount input mismatch for {sym}",
            )

    def test_amount_in_col_map(self, amount_panel, amount_symbols, amount_ctx):
        """col_map 包含 amount 后 input_cols 不会回退到 ['close']。"""
        import talib

        from analysis_v2.indicators.talib_wrapper import talib_NATR

        # NATR uses high/low/close — verify these all resolve correctly
        f = IndicatorFactor(
            "test_natr_still_works",
            talib_NATR,
            inputs=["high", "low", "close"],
            params={"timeperiod": 10},
        )
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None

        fast = f._compute_batch_from_panel(amount_ctx, amount_symbols, None, None)

        refs: dict[str, pd.Series] = {}
        for sym, group in amount_panel.groupby("symbol"):
            arrs = [group[c].values for c in ("high", "low", "close")]
            gr = raw_fn(*arrs, **{"timeperiod": 10})
            refs[sym] = pd.Series(gr, index=pd.DatetimeIndex(group["date"]), name=sym)
        ref = pd.concat(list(refs.values()), axis=1).sort_index()
        present = [s for s in amount_symbols if s in ref.columns]
        ref = ref[present]

        common = fast.index.intersection(ref.index)
        np.testing.assert_allclose(
            fast.loc[common].values.astype(float),
            ref.loc[common].values.astype(float),
            atol=1e-8,
        )


# ── Regression: kwargs 过滤 ──────────────────────────────────────


class TestKwargsFilter:
    """内部 kwargs 不被传入 talib 函数。"""

    def test_internal_kwargs_dont_cause_error(self, panel, symbols, ctx):
        """data_source / _daily_df / factor_workers 等内部参数不导致 TypeError。"""
        f = FactorRegistry.get("talib_SMA_5")
        poisoned = {
            "data_source": "fake",
            "_daily_df": panel,
            "_df_columns": {},
            "_date_symbols": [],
            "factor_workers": 4,
            "skip_panel_ctx": True,
            "collect_errors": False,
        }
        result = f._compute_batch_from_panel(ctx, symbols, None, None, **poisoned)
        assert isinstance(result, pd.DataFrame)
        expected_cols = [f"value_{s}" for s in symbols]
        assert list(result.columns) == expected_cols
        assert len(result) > 0

    def test_user_param_still_passed(self, panel, symbols, ctx):
        """合法的用户参数（非内部名称）仍然传递给 talib 函数。"""
        import talib

        f = FactorRegistry.get("talib_SMA_5")
        raw_fn = getattr(f._func, "__wrapped__", None)
        assert raw_fn is not None

        # Pass a valid override for timeperiod
        result = f._compute_batch_from_panel(ctx, symbols, None, None, timeperiod=10)
        assert isinstance(result, pd.DataFrame)

        # Reference: manual calc with timeperiod=10
        refs: dict[str, pd.Series] = {}
        for sym, group in panel.groupby("symbol"):
            arrs = [group["close"].values]
            gr = raw_fn(*arrs, **{"timeperiod": 10})
            refs[sym] = pd.Series(gr, index=pd.DatetimeIndex(group["date"]), name=sym)
        ref = pd.concat(list(refs.values()), axis=1).sort_index()
        present = [s for s in symbols if s in ref.columns]
        ref = ref[present]

        common = result.index.intersection(ref.index)
        np.testing.assert_allclose(
            result.loc[common].values.astype(float),
            ref.loc[common].values.astype(float),
            atol=1e-8,
        )


# ── Regression: DEFAULT_WORKERS 最小值 ──────────────────────────


class TestDefaultWorkers:
    """DEFAULT_WORKERS 在单核/多核时行为正确。"""

    def test_minimum_value(self):
        from analysis_v2.factor_batch.config import DEFAULT_WORKERS

        assert DEFAULT_WORKERS >= 2, f"DEFAULT_WORKERS={DEFAULT_WORKERS} < 2"

    def test_maximum_value(self):
        from analysis_v2.factor_batch.config import DEFAULT_WORKERS

        assert DEFAULT_WORKERS <= 8, f"DEFAULT_WORKERS={DEFAULT_WORKERS} > 8"

    def test_workbook_cpu_formula(self, monkeypatch):
        from analysis_v2.factor_batch.config import DEFAULT_WORKERS

        # Default computed value should be max(2, min(8, cpu_count//2))
        import os

        cores = os.cpu_count() or 8
        expected = max(2, min(8, cores // 2))
        assert DEFAULT_WORKERS == expected, (
            f"DEFAULT_WORKERS={DEFAULT_WORKERS} != {expected}"
        )
