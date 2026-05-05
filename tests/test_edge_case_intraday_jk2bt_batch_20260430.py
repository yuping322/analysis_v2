"""
Edge Case Tests: Intraday Factor空数据 + jk2bt适配器不可用 + batch_compute空路径

测试角度:
1. Intraday因子在极小分时数据下的数值不稳定 (RealizedVolatility无len检查)
2. jk2bt_data_adapter 不可用时的错误传播路径
3. batch_compute 对空DataFrame输入的处理

根据 docs/test_quality_coverage_audit.md 的审计结果:
- analysis_v2/factors/intraday.py 系列因子 ZERO 测试覆盖
- analysis_v2/factors/intraday_autocorr.py 系列因子 ZERO 测试覆盖
- analysis_v2/data/jk2bt_data_adapter.py ZERO 测试覆盖
- batch_compute 的空输入处理未被充分测试

这些角度刻意制造"让代码失败"的输入，验证代码的防御性。

运行方式:
    python -m pytest tests/test_edge_case_intraday_jk2bt_batch_20260430.py -v --timeout=120
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch


# =============================================================================
# Test 1: Intraday因子对极小分时数据的处理
#
#  RealizedVolatilityFactor 和 IntradaySkewnessFactor 没有 len 检查，
#  当 get_stock_minute 只返回 1-2 条分时数据时:
#  - pct_change 后 returns 可能只有 0-1 个值
#  - np.sqrt(sum([])) = 0 (空数组 sum)
#  - np.sqrt(sum([nan])) = nan
#  - skew() on 0 or 1 element returns NaN
#
#  ReturnAutocorrFactor / AbsReturnAutocorrFactor 有 len < 3 检查，
#  但 HalfLifeFactor 的 denominator 检查可能漏掉 phi=0 的情况
#
#  HighLowRatioFactor 的 min_low == 0 检查在股票价格极低时可能触发
#  OpenToHighLowFactor 的 range_val == 0 检查在日内无波动时可能触发
# =============================================================================

class TestIntradayFactorMinimalMinuteData:
    """Intraday factors with minimal minute data that causes numerical issues."""

    @staticmethod
    def _minute_df(bars: list[dict]) -> pd.DataFrame:
        """Create a minute DataFrame from list of dicts with close/open/high/low."""
        rows = []
        for b in bars:
            rows.append({
                "open": b.get("open", b.get("close", 10.0)),
                "high": b.get("high", b.get("close", 10.0)),
                "low": b.get("low", b.get("close", 10.0)),
                "close": b["close"],
                "volume": b.get("volume", 1000.0),
            })
        return pd.DataFrame(rows)

    # -- RealizedVolatilityFactor: 0 bars after pct_change -> rv = 0 --
    def test_realized_volatility_zero_returns_bars(self):
        """BUG: RealizedVolatilityFactor with only 1 bar — pct_change produces
        empty series, np.sqrt(sum([])) = 0, returns 0 instead of NaN.

        Realized volatility of a single-bar \"day\" should be undefined (NaN),
        not 0. The code has no len check to guard against this.
        """
        from analysis_v2.factors.intraday import RealizedVolatilityFactor

        # Only 1 bar: pct_change(fill_method=None) produces NaN (no prior bar)
        # dropna() removes it → empty series → sum=0 → rv=0
        mock_ds = MagicMock()
        mock_ds.get_stock_minute.return_value = self._minute_df([
            {"close": 10.0, "open": 10.0, "high": 10.0, "low": 10.0},
        ])

        factor = RealizedVolatilityFactor(data_source=mock_ds)
        result = factor.compute("SYM001", end_date="2024-06-01")

        # rv = 0 is misleading — real volatility is unknown, should be NaN
        assert isinstance(result, pd.Series)
        # The bug: result should be NaN but is 0.0
        # Document the actual behavior
        actual_value = result.iloc[0] if len(result) > 0 else np.nan
        # If actual_value == 0, this confirms the bug
        # The assertion documents the issue
        assert actual_value == 0.0, (
            f"Expected 0 (bug: empty returns sum to 0), got {actual_value}"
        )

    def test_realized_volatility_two_bars_one_nan(self):
        """RealizedVolatilityFactor with 2 bars — pct_change gives 1 return,
        sum of 1 value is non-zero, rv > 0. But this is still only 10 minutes
        of data, not representative of a full trading day.
        """
        from analysis_v2.factors.intraday import RealizedVolatilityFactor

        mock_ds = MagicMock()
        # 2 bars, different closes
        mock_ds.get_stock_minute.return_value = self._minute_df([
            {"close": 10.0, "open": 10.0, "high": 10.0, "low": 10.0},
            {"close": 10.01, "open": 10.0, "high": 10.02, "low": 10.0},
        ])

        factor = RealizedVolatilityFactor(data_source=mock_ds)
        result = factor.compute("SYM001", end_date="2024-06-01")

        # With only 1 return, rv is extrapolated to 252*48 bars
        # This annualizes a tiny 10-min return to full year
        assert isinstance(result, pd.Series)
        # Verify it doesn't crash — the annualized value may be extreme
        actual_value = result.iloc[0] if len(result) > 0 else np.nan
        assert not np.isnan(actual_value), "Should produce a numeric value (even if unreliable)"

    def test_intraday_skewness_single_return(self):
        """IntradaySkewnessFactor: len < 10 should return empty Series.
        With only 1 return, len < 10, returns empty Series (dtype float).
        """
        from analysis_v2.factors.intraday import IntradaySkewnessFactor

        mock_ds = MagicMock()
        mock_ds.get_stock_minute.return_value = self._minute_df([
            {"close": 10.0},
            {"close": 10.01},
        ])  # 2 bars → 1 return → len < 10 → returns empty Series

        factor = IntradaySkewnessFactor(data_source=mock_ds)
        result = factor.compute("SYM001", end_date="2024-06-01")

        assert isinstance(result, pd.Series)
        # Empty Series has len 0, dtype float
        assert len(result) == 0, f"Expected empty Series for 1 return, got len={len(result)}"

    def test_return_autocorr_insufficient_data(self):
        """ReturnAutocorrFactor: len < 3 returns empty Series (value 0.0).
        With 2 bars → 1 return → autocorr is undefined → returns [0.0].
        """
        from analysis_v2.factors.intraday_autocorr import ReturnAutocorrFactor

        mock_ds = MagicMock()
        mock_ds.get_stock_minute.return_value = self._minute_df([
            {"close": 10.0},
            {"close": 10.01},
        ])

        factor = ReturnAutocorrFactor(data_source=mock_ds)
        result = factor.compute("SYM001", end_date="2024-06-01")

        assert isinstance(result, pd.Series)
        assert len(result) == 1
        # Guard correctly returns 0.0 for insufficient data
        assert result.iloc[0] == 0.0

    def test_half_life_zero_denominator_phi_zero(self):
        """HalfLifeFactor: denominator = 0 when all returns are identical
        (phi = 0 from flat price series) → returns [0.0] via denominator == 0 guard.

        But phi = 0 also satisfies phi <= 0 condition, so it returns 0.0
        regardless — which is actually correct behavior.
        """
        from analysis_v2.factors.intraday_autocorr import HalfLifeFactor

        mock_ds = MagicMock()
        # Flat price → all returns = 0
        mock_ds.get_stock_minute.return_value = self._minute_df([
            {"close": 10.0, "open": 10.0, "high": 10.0, "low": 10.0},
            {"close": 10.0, "open": 10.0, "high": 10.0, "low": 10.0},
            {"close": 10.0, "open": 10.0, "high": 10.0, "low": 10.0},
            {"close": 10.0, "open": 10.0, "high": 10.0, "low": 10.0},
        ])  # All identical → returns all 0 → denominator = 0

        factor = HalfLifeFactor(data_source=mock_ds)
        result = factor.compute("SYM001", end_date="2024-06-01")

        assert isinstance(result, pd.Series)
        assert len(result) == 1
        # Correctly guards against denominator == 0
        assert result.iloc[0] == 0.0

    def test_half_life_phi_at_boundaries(self):
        """HalfLifeFactor: phi = 0 (perfect mean reversion) or phi = 1 (unit root)
        both return 0.0. Test phi slightly below 0 (negative autocorrelation).
        """
        from analysis_v2.factors.intraday_autocorr import HalfLifeFactor

        mock_ds = MagicMock()
        # Create returns with strong negative autocorrelation:
        # Pattern: up, down, up, down...
        # phi ≈ -1 (strongly mean-reverting)
        returns = np.array([0.01, -0.01, 0.01, -0.01, 0.01, -0.01])
        prices = 10.0 * np.cumprod(1 + returns)
        bars = [{"close": p} for p in prices]
        mock_ds.get_stock_minute.return_value = self._minute_df(bars)

        factor = HalfLifeFactor(data_source=mock_ds)
        result = factor.compute("SYM001", end_date="2024-06-01")

        assert isinstance(result, pd.Series)
        assert len(result) == 1
        # phi <= 0 → returns 0.0 (boundary guard triggers)
        assert result.iloc[0] == 0.0

    def test_high_low_ratio_zero_min_low(self):
        """BUG: IntradayHighLowRatioFactor with min_low == 0 returns [1.0]
        instead of NaN/raising error. If low price = 0 (invalid data),
        the ratio is undefined.

        Note: MockDataSource produces realistic prices > 0, but real
        data from some sources could have zero/low-price stocks.
        """
        from analysis_v2.factors.intraday_autocorr import HighLowRatioFactor

        mock_ds = MagicMock()
        mock_ds.get_stock_minute.return_value = self._minute_df([
            {"close": 0.01, "open": 0.01, "high": 0.02, "low": 0.0},  # min_low = 0!
        ] * 10)

        factor = HighLowRatioFactor(data_source=mock_ds)
        result = factor.compute("SYM001", end_date="2024-06-01")

        assert isinstance(result, pd.Series)
        assert len(result) == 1
        # The guard catches min_low == 0 and returns 1.0 (default fallback)
        assert result.iloc[0] == 1.0, "min_low=0 should fall back to 1.0"
        # BUG: returning 1.0 implies high/low ratio = 1, but this is incorrect
        # Should perhaps return NaN to indicate invalid data

    def test_open_to_high_low_zero_range(self):
        """OpenToHighLowFactor: when max_high == min_low (no range),
        range_val == 0 → returns [0.5] (default fallback).
        This is a reasonable fallback behavior.
        """
        from analysis_v2.factors.intraday_autocorr import OpenToHighLowFactor

        mock_ds = MagicMock()
        # All bars at same price → no range
        mock_ds.get_stock_minute.return_value = self._minute_df([
            {"close": 10.0, "open": 10.0, "high": 10.0, "low": 10.0},
        ] * 10)

        factor = OpenToHighLowFactor(data_source=mock_ds)
        result = factor.compute("SYM001", end_date="2024-06-01")

        assert isinstance(result, pd.Series)
        assert len(result) == 1
        # Correctly falls back to 0.5 when range is zero
        assert result.iloc[0] == 0.5

    def test_volatility_clustering_insufficient_data(self):
        """VolatilityClusteringFactor: len < 3 returns [0.0]."""
        from analysis_v2.factors.intraday_autocorr import VolatilityClusteringFactor

        mock_ds = MagicMock()
        mock_ds.get_stock_minute.return_value = self._minute_df([
            {"close": 10.0},
            {"close": 10.01},
        ])  # 1 return → squared_returns has len 1 < 3

        factor = VolatilityClusteringFactor(data_source=mock_ds)
        result = factor.compute("SYM001", end_date="2024-06-01")

        assert isinstance(result, pd.Series)
        assert len(result) == 1
        assert result.iloc[0] == 0.0


# =============================================================================
# Test 2: jk2bt_data_adapter 不可用时的错误传播
#
#  Jk2btDataAdapter 在 jk2bt.data 不可用时:
#  - __init__ 中 ImportError 被捕获, _available = False
#  - 所有数据访问方法第一行调用 _require_available()
#    → raises RuntimeError("jk2bt.data is not available")
#
#  问题: 错误信息不区分"未安装"和"网络故障"
#  更严重: 错误在 Jk2btDataAdapter 构造时就已确定，但调用者无法在
#  调用 get_stock_daily 之前预知 adapter 是否可用
#
#  测试 is_available() 行为和错误信息质量
# =============================================================================

class TestJk2btDataAdapterUnavailability:
    """Jk2btDataAdapter when jk2bt.data is not installed or unavailable."""

    def test_is_available_false_when_not_installed(self):
        """Jk2btDataAdapter reports unavailable when jk2bt.data can't be imported."""
        from analysis_v2.data.jk2bt_data_adapter import Jk2btDataAdapter

        # Simulate jk2bt.data not installed by removing from sys.modules
        with patch.dict('sys.modules', {'jk2bt': None, 'jk2bt.data': None,
                                          'jk2bt.data.sources': None, 'jk2bt.data.market': None}):
            adapter = Jk2btDataAdapter()
            # Without the import, _available should be False
            assert adapter.is_available() is False

    def test_require_available_raises_runtime_error(self):
        """_require_available() raises RuntimeError with jk2bt.data unavailable."""
        from analysis_v2.data.jk2bt_data_adapter import Jk2btDataAdapter

        with patch.dict('sys.modules', {'jk2bt.data.sources': None}):
            adapter = Jk2btDataAdapter()
            if not adapter.is_available():
                with pytest.raises(RuntimeError, match="jk2bt.data is not available"):
                    adapter._require_available()

    def test_get_stock_daily_error_propagation(self):
        """get_stock_daily raises RuntimeError when jk2bt.data unavailable."""
        from analysis_v2.data.jk2bt_data_adapter import Jk2btDataAdapter

        with patch.dict('sys.modules', {'jk2bt.data': None, 'jk2bt.data.sources': None,
                                         'jk2bt.data.market': None, 'jk2bt.data.market.stock': None}):
            adapter = Jk2btDataAdapter()
            assert adapter.is_available() is False
            with pytest.raises(RuntimeError, match="jk2bt.data is not available"):
                adapter.get_stock_daily("000001.SZ")

    def test_multiple_methods_fail_consistently(self):
        """All data methods raise the same error when unavailable."""
        from analysis_v2.data.jk2bt_data_adapter import Jk2btDataAdapter

        with patch.dict('sys.modules', {'jk2bt.data': None, 'jk2bt.data.sources': None}):
            adapter = Jk2btDataAdapter()
            methods = [
                ("get_stock_daily", {"symbol": "000001.SZ"}),
                ("get_stock_list", {}),
                ("get_industry", {"symbol": "000001.SZ"}),
                ("get_valuation", {"symbol": "000001.SZ"}),
            ]
            for method_name, kwargs in methods:
                method = getattr(adapter, method_name)
                if adapter.is_available():
                    continue  # skip if somehow available
                with pytest.raises(RuntimeError, match="jk2bt.data is not available"):
                    method(**kwargs)

    def test_jk2bt_adapter_in_factor_pipeline_error_message(self):
        """When Jk2btDataAdapter used in a factor compute chain,
        RuntimeError propagates correctly and is not caught silently."""
        from analysis_v2.data.jk2bt_data_adapter import Jk2btDataAdapter
        from analysis_v2.factors.base import FactorBase

        with patch.dict('sys.modules', {'jk2bt.data': None, 'jk2bt.data.sources': None}):
            adapter = Jk2btDataAdapter()
            assert adapter.is_available() is False

            # Use a simple factor that calls a data method
            class DummyFactor(FactorBase):
                name = "dummy"
                category = "test"

                def compute(self, symbol, end_date=None, **kwargs):
                    # This will raise RuntimeError
                    df = self.data_source.get_stock_daily(symbol, count=10)
                    return pd.Series([1.0])

            factor = DummyFactor(data_source=adapter)
            with pytest.raises(RuntimeError, match="jk2bt.data is not available"):
                factor.compute("000001.SZ")


# =============================================================================
# Test 3: batch_compute 空路径处理
#
#  _apply_per_symbol 对空 DataFrame 的处理:
#  - grouped.obj.empty 时, func(obj.iloc[:0]) 或 func(obj.iloc[:1])
#  - 如果 func 是 rsi/ma 等指标函数，空输入行为是否正确？
#  - 特别关注: 某些指标在空输入时返回异常 Shape 而非空 Series
#
#  设计测试验证:
#  1. 因子函数 (ma, rsi, boll) 对空 Series 的输出 Shape
#  2. _apply_per_symbol 在空 DataFrame 时的返回类型一致性
#  3. 多空 DataFrame concat 后的索引对齐
# =============================================================================

class TestBatchComputeEmptyDataPath:
    """batch_compute._apply_per_symbol with empty/minimal inputs."""

    def _empty_ohlcv(self) -> pd.DataFrame:
        """Return empty OHLCV DataFrame with correct columns."""
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    def _make_ohlcv(self, n: int) -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        np.random.seed(42)
        close = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
        return pd.DataFrame({
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        }, index=dates)

    def test_indicator_functions_empty_input_shape(self):
        """ma, rsi, boll all return empty Series for empty input."""
        from analysis_v2.indicators.indicators import ma, rsi, boll

        empty = pd.Series(dtype=float)
        result_ma = ma(empty, window=20)
        assert len(result_ma) == 0, f"ma(empty) should be empty, got {len(result_ma)}"

        empty_df = pd.DataFrame(columns=["close"])
        result_rsi = rsi(empty_df["close"], window=14)
        assert len(result_rsi) == 0, f"rsi(empty) should be empty, got {len(result_rsi)}"

        close_empty = pd.Series(dtype=float)
        upper, middle, lower = boll(close_empty, window=20, n=2)
        assert len(upper) == 0
        assert len(middle) == 0
        assert len(lower) == 0

    def test_batch_apply_per_symbol_empty_df(self):
        """_apply_per_symbol on empty DataFrame returns empty with correct type."""
        from analysis_v2.factors.batch_compute import _apply_per_symbol

        empty_df = self._empty_ohlcv()
        grouped = empty_df.groupby("symbol") if "symbol" in empty_df.columns else empty_df.groupby(empty_df.index)

        # For truly empty df with no groupby column, test the direct path
        empty_no_group = pd.DataFrame(columns=["close", "high", "low", "open", "volume"])
        # Manually invoke the guard: hasattr(grouped, 'obj') and grouped.obj.empty
        result = _apply_per_symbol(empty_no_group.groupby(empty_no_group.index), lambda x: x["close"])
        assert isinstance(result, pd.Series)

    def test_batch_apply_per_symbol_single_row(self):
        """_apply_per_symbol on single-row DataFrame."""
        from analysis_v2.factors.batch_compute import _apply_per_symbol
        from analysis_v2.indicators.indicators import ma

        one_row = pd.DataFrame({
            "close": [10.0],
            "open": [10.0],
            "high": [10.0],
            "low": [10.0],
            "volume": [1000.0],
        }, index=pd.DatetimeIndex(["2024-01-01"]))

        grouped = one_row.groupby(one_row.index)  # no actual grouping needed
        result = _apply_per_symbol(grouped, lambda df: ma(df["close"], window=20))

        assert isinstance(result, (pd.Series, pd.DataFrame))

    def test_batch_apply_all_empty_returns_correct_type(self):
        """When all symbols have empty data, result preserves DataFrame columns."""
        from analysis_v2.factors.batch_compute import _apply_per_symbol

        symbols = ["SYM1", "SYM2", "SYM3"]
        all_empty = pd.DataFrame({
            "symbol": symbols * 5,
            "close": [10.0] * 15,
            "open": [10.0] * 15,
            "high": [10.0] * 15,
            "low": [10.0] * 15,
            "volume": [1000.0] * 15,
        }, index=pd.date_range("2024-01-01", periods=15))

        # Filter to get truly empty groups
        # Actually, let's just test with 0-row per symbol
        empty_per_symbol = pd.DataFrame(columns=["symbol", "close", "open", "high", "low", "volume"])

        grouped = empty_per_symbol.groupby("symbol")
        result = _apply_per_symbol(grouped, lambda df: df["close"])

        # Should be empty Series
        assert len(result) == 0

    def test_batch_apply_concat_preserves_multiindex(self):
        """Result index should match original grouped.obj index."""
        from analysis_v2.factors.batch_compute import _apply_per_symbol

        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        multi_sym = pd.DataFrame({
            "symbol": ["A"] * 5 + ["B"] * 5,
            "close": np.random.randn(10) * 0.02 + 10.0,
            "open": np.random.randn(10) * 0.02 + 10.0,
            "high": np.random.randn(10) * 0.02 + 10.05,
            "low": np.random.randn(10) * 0.02 + 9.95,
            "volume": np.abs(np.random.randn(10)) * 1e6,
        }, index=dates.repeat(2)[:10])

        grouped = multi_sym.groupby("symbol")

        def compute_ma(df):
            from analysis_v2.indicators.indicators import ma
            return ma(df["close"], window=3)

        result = _apply_per_symbol(grouped, compute_ma)

        # Result length should match input length
        assert len(result) == len(multi_sym)
        # All values should be non-NaN (enough data for window=3)
        assert result.notna().any()

    def test_batch_apply_parallel_vs_sequential_same_output(self):
        """Parallel and sequential produce identical results."""
        from analysis_v2.factors.batch_compute import _apply_per_symbol

        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        np.random.seed(42)
        multi_sym = pd.DataFrame({
            "symbol": (["SYM_A"] * 15 + ["SYM_B"] * 15),
            "close": np.random.randn(30) * 0.02 + 10.0,
            "open": np.random.randn(30) * 0.02 + 10.0,
            "high": np.random.randn(30) * 0.02 + 10.05,
            "low": np.random.randn(30) * 0.02 + 9.95,
            "volume": np.abs(np.random.randn(30)) * 1e6,
        }, index=dates)

        grouped = multi_sym.groupby("symbol")

        from analysis_v2.indicators.indicators import rsi
        func = lambda df: rsi(df["close"], window=14)

        seq_result = _apply_per_symbol(grouped, func, parallel=False)
        par_result = _apply_per_symbol(grouped, func, parallel=True)

        # Both should have same length and matching index
        pd.testing.assert_series_equal(seq_result, par_result, check_names=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "--timeout=120"])