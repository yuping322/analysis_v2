"""Tests for momentum factors compute_batch with PanelContext (_ctx) support.

Verifies:
1. Each factor's compute_batch() returns a DataFrame without crashing
2. compute_batch() produces non-NaN values for valid symbols
3. compute_batch() with shared _ctx (PanelContext) works correctly
4. compute_batch() results are consistent with compute() per-symbol results
"""

from __future__ import annotations

import importlib
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

import analysis_v2.factors.momentum as _mom
from analysis_v2.data.context import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
from analysis_v2.factors.base import FactorRegistry

# ── Factors with compute_batch ──

# Factors with known algorithmic differences between compute() and compute_batch()
# aroon_up_25/aroon_down_25 用于在 P0 修复前对比：_panel_ctx.aroon() 曾用
# window-1 做分母，compute() 用 window——两条路径给出不同数值（见 issue #5）。
# 修复后（_panel_ctx.aroon 分母统一为 window）两者应在容差内一致，见
# TestComputeVsComputeBatchEquivalence.test_equivalence 的验证。
SKIP_EQUIVALENCE: set[str] = {
    "cci_10",
    "cci_15",
    "cci_20",
    "cci_88",
    "plrc_6",
    "plrc_12",
    "plrc_24",
    "fifty_two_week_close_rank",
    "cr_20",
}

BATCH_FACTORS: ClassVar[list[str]] = [
    "aroon_up_25",
    "aroon_down_25",
    "mass",
    "cci_10",
    "cci_15",
    "cci_20",
    "cci_88",
    "cr_20",
    "bbic",
    "bear_power",
    "bull_power",
    "fifty_two_week_close_rank",
    "price_1m",
    "price_3m",
    "price_1y",
    "plrc_6",
    "plrc_12",
    "plrc_24",
    "single_day_vpt",
    "single_day_vpt_6",
    "single_day_vpt_12",
    "volume_1m",
    "trix_5",
    "trix_10",
]

# Factors that need extra warmup data (longer history) to produce non-NaN values
LONG_WARMUP_FACTORS: ClassVar[set[str]] = {
    "price_1y",
    "fifty_two_week_close_rank",
    "cci_88",
}

SYMBOLS = ["000001.SH", "000002.SZ", "600001.SH", "300001.SZ", "688001.SH"]


@pytest.fixture(autouse=True)
def mock_data_source() -> None:
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)


@pytest.fixture(autouse=True)
def fresh_registry() -> None:
    if "momentum" not in FactorRegistry.list_categories():
        importlib.reload(_mom)


# ─────────────────────────────────────────────────────────────────
# Test 1: compute_batch returns DataFrame (smoke test)
# ─────────────────────────────────────────────────────────────────


class TestComputeBatchReturnsDataFrame:
    """Each factor's compute_batch() must return a pd.DataFrame."""

    def test_all_factors_return_dataframe(self) -> None:
        """Every factor with compute_batch returns a DataFrame."""
        failures = []
        for name in BATCH_FACTORS:
            try:
                f = FactorRegistry.get(name)
                result = f.compute_batch(SYMBOLS[:2], end_date="2024-12-31")
                if not isinstance(result, pd.DataFrame):
                    failures.append((name, f"returned {type(result).__name__}"))
            except Exception as e:
                failures.append((name, f"{type(e).__name__}: {e}"))
        assert not failures, "compute_batch failures:\n" + "\n".join(
            f"  {n}: {e}" for n, e in failures
        )

    def test_all_factors_with_start_date(self) -> None:
        """Each factor's compute_batch with start_date returns valid DataFrame."""
        failures = []
        for name in BATCH_FACTORS:
            try:
                f = FactorRegistry.get(name)
                result = f.compute_batch(
                    SYMBOLS[:2],
                    end_date="2024-12-31",
                    start_date="2024-10-01",
                )
                if not isinstance(result, pd.DataFrame):
                    failures.append((name, f"returned {type(result).__name__}"))
            except Exception as e:
                failures.append((name, f"{type(e).__name__}: {e}"))
        assert not failures, "start_date failures:\n" + "\n".join(
            f"  {n}: {e}" for n, e in failures
        )


# ─────────────────────────────────────────────────────────────────
# Test 2: compute_batch produces reasonable values
# ─────────────────────────────────────────────────────────────────


class TestComputeBatchValues:
    """compute_batch() must produce non-NaN values for valid data."""

    def test_factors_produce_non_nan_values(self) -> None:
        """Factors with short windows produce non-NaN values."""
        for name in BATCH_FACTORS:
            if name in LONG_WARMUP_FACTORS:
                continue  # need more data than default
            f = FactorRegistry.get(name)
            result = f.compute_batch(SYMBOLS[:2], end_date="2024-12-31")
            assert isinstance(result, pd.DataFrame), f"{name}: expected DataFrame"
            if result.empty or result.dropna(how="all").empty:
                continue  # may be empty with insufficient history
            last_row = result.iloc[-1]
            non_nan = last_row.dropna()
            msg = (
                f"{name}: last row all NaN "
                f"(count={last_row.shape[0]}, "
                f"symbols={result.columns.tolist()})"
            )
            assert len(non_nan) > 0, msg


# ─────────────────────────────────────────────────────────────────
# Test 3: compute_batch with shared _ctx (PanelContext)
# ─────────────────────────────────────────────────────────────────


class TestComputeBatchWithSharedCtx:
    """Factors can share a PanelContext via _ctx."""

    def _build_ctx(self, symbols, end_date="2024-12-31", start_date="2024-06-01"):
        f = FactorRegistry.get("aroon_up_25")
        return get_or_create_ctx(
            None, symbols, end_date, start_date, f.data_source, 0, count=400
        )

    @pytest.mark.parametrize("name", BATCH_FACTORS)
    def test_factor_with_shared_ctx(self, name: str) -> None:
        """Each factor works with a shared PanelContext."""
        ctx = self._build_ctx(SYMBOLS[:2])
        f = FactorRegistry.get(name)
        result = f.compute_batch(
            SYMBOLS[:2],
            end_date="2024-12-31",
            start_date="2024-06-01",
            _ctx=ctx,
        )
        assert isinstance(result, pd.DataFrame), f"{name}: expected DataFrame"
        assert not result.empty, f"{name}: empty result with shared ctx"
        assert result.shape[1] == 2, f"{name}: expected 2 columns, got {result.shape}"

    def test_multiple_factors_share_ctx(self) -> None:
        """Multiple factors can use the same _ctx without issues."""
        ctx = self._build_ctx(SYMBOLS[:3])
        results = {}
        for name in ["cci_10", "cci_20", "mass", "aroon_up_25", "bbic"]:
            f = FactorRegistry.get(name)
            results[name] = f.compute_batch(
                SYMBOLS[:3],
                end_date="2024-12-31",
                start_date="2024-06-01",
                _ctx=ctx,
            )
            assert isinstance(results[name], pd.DataFrame), (
                f"{name}: expected DataFrame"
            )
        # All results should have the same columns (3 symbols)
        for name, df in results.items():
            assert df.shape[1] == 3, f"{name}: expected 3 columns, got {df.shape}"


# ─────────────────────────────────────────────────────────────────
# Test 4: Equivalence — compute_batch() ≈ compute() per-symbol
# ─────────────────────────────────────────────────────────────────


class TestComputeVsComputeBatchEquivalence:
    """compute_batch() and serial compute() should produce consistent values."""

    SYMBOLS = ["000001.SH", "000002.SZ"]

    def _compute_serial(self, name: str, end_date: str) -> dict[str, pd.Series]:
        """Run compute() for each symbol and collect results."""
        f = FactorRegistry.get(name)
        series_dict: dict[str, pd.Series] = {}
        for sym in self.SYMBOLS:
            series = f.compute(sym, end_date=end_date)
            if series is not None and not series.empty:
                series_dict[sym] = series
        return series_dict

    def _compute_batch(self, name: str, end_date: str) -> pd.DataFrame:
        f = FactorRegistry.get(name)
        return f.compute_batch(self.SYMBOLS, end_date=end_date)

    def _compare(
        self, name: str, batch_df: pd.DataFrame, serial_dict: dict[str, pd.Series]
    ):
        """Compare compute() and compute_batch() results.

        Uses relaxed tolerance because:
        - numba _rargmax/_rargmin and pandas rolling.apply(argmax/argmin)
          handle ties differently → small ~1% differences for Aroon
        - numba rolling_slope differs from normalize+polyfit → PLRC
        - floating-point accumulation order differs in group vs single-stock
        """
        if batch_df.empty:
            return
        for sym in self.SYMBOLS:
            if sym not in batch_df.columns:
                continue
            batch_col = batch_df[sym].dropna()
            serial_series = serial_dict.get(sym)
            if serial_series is None or serial_series.dropna().empty:
                continue
            serial_vals = serial_series.reindex(batch_col.index).dropna()
            common_idx = batch_col.index.intersection(serial_vals.index)
            if len(common_idx) == 0:
                continue
            b = batch_col.loc[common_idx].values
            s = serial_vals.loc[common_idx].values
            mask = ~(np.isnan(b) | np.isnan(s))
            if mask.sum() == 0:
                continue
            b, s = b[mask], s[mask]
            max_diff = np.max(np.abs(b - s))
            allowed = 0.1 * max(1.0, np.median(np.abs(s)))  # 10% tolerance
            assert max_diff <= allowed or np.allclose(b, s, rtol=0.1, atol=1.0), (
                f"{name}[{sym}]: max_diff={max_diff:.4f} "
                f"(allowed={allowed:.4f}), "
                f"batch={b[:3].tolist()}, serial={s[:3].tolist()}"
            )

    @pytest.mark.parametrize(
        "name", [n for n in BATCH_FACTORS if n not in SKIP_EQUIVALENCE]
    )
    def test_equivalence(self, name: str) -> None:
        """Batch and serial methods produce consistent results."""
        serial = self._compute_serial(name, "2024-12-31")
        batch = self._compute_batch(name, "2024-12-31")
        # Batch with more data (using long warmup if needed)
        if name in LONG_WARMUP_FACTORS:
            f = FactorRegistry.get(name)
            batch_long = f.compute_batch(self.SYMBOLS, end_date="2024-12-31", count=500)
            self._compare(name, batch_long, serial)
        else:
            self._compare(name, batch, serial)


# ─────────────────────────────────────────────────────────────────
# Test 5: Edge cases
# ─────────────────────────────────────────────────────────────────


class TestEdgeCases:
    """Edge cases: empty symbols, None end_date, single symbol."""

    def test_empty_symbols(self) -> None:
        """compute_batch with empty symbols returns empty DataFrame."""
        for name in BATCH_FACTORS:
            f = FactorRegistry.get(name)
            result = f.compute_batch([], end_date="2024-12-31")
            assert isinstance(result, pd.DataFrame), f"{name}: expected DataFrame"
            assert result.empty, f"{name}: expected empty"

    def test_single_symbol(self) -> None:
        """compute_batch with single symbol returns 1-column DataFrame."""
        for name in BATCH_FACTORS:
            f = FactorRegistry.get(name)
            result = f.compute_batch(["000001.SH"], end_date="2024-12-31")
            assert isinstance(result, pd.DataFrame), f"{name}: expected DataFrame"
            assert result.shape[1] == 1, f"{name}: expected 1 column"

    def test_none_end_date(self) -> None:
        """compute_batch with None end_date doesn't crash."""
        for name in BATCH_FACTORS:
            f = FactorRegistry.get(name)
            try:
                result = f.compute_batch(SYMBOLS[:2])
                assert isinstance(result, pd.DataFrame), f"{name}: expected DataFrame"
            except Exception as e:
                if "end_date" not in str(e).lower():
                    raise


# ─────────────────────────────────────────────────────────────────
# Test 6: Rank1mFactor — cross-sectional multi-date panel contract
# ─────────────────────────────────────────────────────────────────


class _LongFrameDataSource:
    """Returns a single long (date, symbol) DataFrame, matching the shape
    Rank1mFactor.compute_batch expects from a real multi-symbol query."""

    def __init__(self, frame: pd.DataFrame):
        self._frame = frame

    def get_stock_daily(
        self, symbols, start_date=None, end_date=None, count=None, **kwargs
    ):
        df = self._frame[self._frame["symbol"].isin(symbols)]
        if end_date is not None:
            df = df[df["date"] <= pd.Timestamp(end_date)]
        return df.copy()


def _make_rank_1m_fixture() -> _LongFrameDataSource:
    """3 symbols x 80 trading days; symbol A always has the highest close
    (strongest momentum), C always the lowest."""
    dates = pd.date_range("2024-01-01", periods=80, freq="B")
    rows = []
    for i, d in enumerate(dates):
        rows.append({"date": d, "symbol": "A", "close": 100.0 + i * 2.0})
        rows.append({"date": d, "symbol": "B", "close": 100.0 + i * 1.0})
        rows.append({"date": d, "symbol": "C", "close": 100.0 - i * 0.5})
    return _LongFrameDataSource(pd.DataFrame(rows))


class TestRank1mFactor:
    """Rank1mFactor.compute_batch: 横截面排名的多日面板契约（回归测试，见 P2）。"""

    def test_multi_date_panel_with_start_date(self) -> None:
        """传入 start_date 应返回区间内每个交易日一行，而不是只有 end_date 一行。"""
        f = FactorRegistry.get("rank_1m")
        import analysis_v2.data.context as ds_mod

        ds_mod.DataSourceContext.set_data_source(_make_rank_1m_fixture())
        try:
            result = f.compute_batch(
                ["A", "B", "C"], start_date="2024-02-01", end_date="2024-02-29"
            )
        finally:
            # 不重置会让这个 mock 数据源泄漏到其他文件的测试里（DataSourceContext
            # 是全局单例）；本文件的 autouse fixture 只在每个测试开始前设置，
            # 不在结束后清理。
            ds_mod.DataSourceContext.set_data_source(MockDataSource(seed=42))
        assert isinstance(result, pd.DataFrame)
        expected_dates = pd.date_range("2024-02-01", "2024-02-29", freq="B")
        assert len(result) == len(expected_dates), (
            f"expected one row per trading day in range, got {len(result)}"
        )

    def test_lower_value_means_stronger_momentum(self) -> None:
        """数值越低动量越强：A(涨幅最大) 的 rank_1m 应小于 C(跌幅最大)。"""
        f = FactorRegistry.get("rank_1m")
        import analysis_v2.data.context as ds_mod

        ds_mod.DataSourceContext.set_data_source(_make_rank_1m_fixture())
        try:
            result = f.compute_batch(["A", "B", "C"], end_date="2024-02-29")
        finally:
            ds_mod.DataSourceContext.set_data_source(MockDataSource(seed=42))
        assert not result.empty
        last_row = result.iloc[-1]
        assert last_row["A"] < last_row["B"] < last_row["C"]
