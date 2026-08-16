"""prepare_close 的输入形状契约。

三种 ohlcv 形状都必须归一成 date × symbol 的收盘价矩阵：
  1. MultiIndex(date, symbol) + close 列
  2. 平铺长表：date / symbol / close 都是列，索引是 RangeIndex
  3. 已经是宽表（date × symbol）

第 2 种此前会直接返回 ``ohlcv[["close"]]``——一个按行号索引的单列 frame。
形状合法所以不报错，但语义全错：下游会把它当成"一只股票、日期是 0..N"的
价格序列。BacktestRunner.run(signal_list=...) 走的正是这条路径。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.backtesting.data_prep import prepare_close


def _flat_ohlcv(n_dates: int = 20, n_symbols: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"{i:06d}.SZ" for i in range(n_symbols)]
    close = pd.DataFrame(
        10 * np.cumprod(1 + rng.normal(scale=0.01, size=(n_dates, n_symbols)), axis=0),
        index=dates,
        columns=symbols,
    )
    tidy = close.rename_axis("date").rename_axis("symbol", axis=1)
    flat = tidy.stack().reset_index()  # noqa: PD013
    flat.columns = ["date", "symbol", "close"]
    flat["open"] = flat["close"] * 0.999
    flat["volume"] = 1_000_000
    return flat, close


class TestPrepareCloseShapes:
    def test_flat_long_frame_is_pivoted_to_date_by_symbol(self):
        flat, close = _flat_ohlcv()
        result = prepare_close(flat)

        assert list(result.columns) == list(close.columns)
        assert isinstance(result.index, pd.DatetimeIndex)
        assert result.shape == close.shape
        pd.testing.assert_frame_equal(
            result, close, check_names=False, check_freq=False
        )

    def test_flat_frame_does_not_collapse_to_single_column(self):
        flat, _close = _flat_ohlcv(n_symbols=4)
        result = prepare_close(flat)
        # 回归点：旧实现返回 shape=(n_dates*n_symbols, 1) 的 RangeIndex frame
        assert result.shape[1] == 4
        assert not isinstance(result.index, pd.RangeIndex)

    def test_multiindex_frame_unchanged(self):
        flat, close = _flat_ohlcv()
        mi = flat.set_index(["date", "symbol"])
        result = prepare_close(mi)
        assert list(result.columns) == list(close.columns)
        pd.testing.assert_frame_equal(
            result, close, check_names=False, check_freq=False
        )

    def test_wide_frame_passes_through(self):
        _flat, close = _flat_ohlcv()
        result = prepare_close(close)
        pd.testing.assert_frame_equal(result, close, check_freq=False)

    def test_single_symbol_frame_without_symbol_column_still_works(self):
        dates = pd.bdate_range("2024-01-01", periods=10)
        df = pd.DataFrame({"close": np.arange(10.0)}, index=dates)
        result = prepare_close(df)
        assert list(result.columns) == ["close"]
        assert len(result) == 10
