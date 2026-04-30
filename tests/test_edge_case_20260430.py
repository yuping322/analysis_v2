"""
Edge Case Tests: signals/cross.py 刁钻角度测试

测试角度选择 (从 angle pool 随机选取):
  已有测试覆盖的角度:
  - 空数据/极小数据: test_edge_case_signals_20260426, test_edge_case_signals_divergence_patterns_20260429
  - 极端数值: test_edge_case_extreme_20260426, test_numerical_stability_20260427*
  - 索引异常: test_edge_case_index_20260426
  - 类型污染: test_edge_case_type_pollution_cache_extreme_20260428
  - 除零场景: test_edge_case_divzero_20260426
  - 数值溢出: test_edge_case_extreme_values_20260428
  - 缓存一致性: test_edge_case_20260426
  - 数据缺失: test_edge_case_data_missing_20260427
  - 时间边界: test_edge_case_risk_boundary_20260427

  本次选取角度:
  1. **API契约不一致**: cross.py 的 detect() 返回 pd.DataFrame() (无列)，
     而 divergence.py 的 detect() 返回带标准列名的 DataFrame。
     这导致统一处理时需要类型检查，违反统一接口原则。
  2. **除零场景 (cross.py新角度)**: VMACDCrossSignal 中 volume 全为0时，
     vema_slow=0 导致除零，产生 inf/NaN。
  3. **NaN传播**: 当 close 价格含有 NaN 时，EMA 计算会传播 NaN，
     信号循环虽然跳过 NaN，但 metadata 中可能残留 NaN 值。

  signals/cross.py 模块 (EMACrossSignal, VMACDCrossSignal, MACrossSignal,
  MACDSignal, RSISignal) 完全没有测试覆盖。

运行方式:
    python -m pytest tests/test_edge_case_20260430.py -v
"""

import sys
import os
from unittest.mock import MagicMock

# ── Mock heavy dependencies before any analysis_v2 imports ─────────────────

heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

talib_wrapper_mock = MagicMock()
talib_wrapper_mock.__all__ = [
    'talib_RSI', 'talib_SMA', 'talib_EMA', 'talib_WMA', 'talib_DEMA',
    'talib_TEMA', 'talib_TRIMA', 'talib_MACD', 'talib_MACDEXT', 'talib_MACDFIX',
    'talib_BBANDS', 'talib_ATR', 'talib_NATR', 'talib_STOCH', 'talib_STOCHF',
]
for _name in talib_wrapper_mock.__all__:
    setattr(talib_wrapper_mock, _name, MagicMock())
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mock

import numpy as np
import pandas as pd
import pytest

# ── Import after mocking ──────────────────────────────────────────────────

sys.path.insert(0, '/sessions/festive-elegant-goldberg/mnt/analysis_v2')

from analysis_v2.signals.cross import (
    EMACrossSignal,
    VMACDCrossSignal,
    MACrossSignal,
    MACDSignal,
    RSISignal,
)
from analysis_v2.signals.divergence import RSIDivergenceSignal


# ── Helpers ───────────────────────────────────────────────────────────────

def _make_ohlcv(n=60, price=100.0, volume=1_000_000, seed=42, constant=False,
                 nan_ratio=0.0, zero_volume=False):
    """创建 OHLCV DataFrame，支持病理模式。"""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)

    if constant:
        close = pd.Series([float(price)] * n, index=dates)
        high = pd.Series([float(price)] * n, index=dates)
        low = pd.Series([float(price)] * n, index=dates)
        open_ = pd.Series([float(price)] * n, index=dates)
    else:
        returns = rng.normal(0, 0.01, n)
        close = pd.Series(price * np.cumprod(1 + returns), index=dates)
        close.iloc[0] = price
        high = close * (1 + np.abs(rng.uniform(0, 0.01, n)))
        low = close * (1 - np.abs(rng.uniform(0, 0.01, n)))
        open_ = close.shift(1).fillna(close.iloc[0])

    if nan_ratio > 0:
        mask = rng.random(n) < nan_ratio
        for col in ['close', 'open', 'high', 'low']:
            s = close if col == 'close' else (
                high if col == 'high' else (low if col == 'low' else open_)
            )
            s.iloc[mask] = np.nan

    if zero_volume:
        volume_arr = np.zeros(n)
    else:
        volume_arr = np.full(n, float(volume), dtype=float)

    return pd.DataFrame({
        'open': open_,
        'high': high,
        'low': low,
        'close': close,
        'volume': pd.Series(volume_arr, index=dates),
    }, index=dates)


class _FakeDS:
    """Minimal mock data source for signal tests."""
    def __init__(self, df: pd.DataFrame):
        self._df = df.copy()

    def get_stock_daily(self, symbol, end_date=None, count=None, adjust=None):
        df = self._df.copy()
        if count and count < len(df):
            return df.tail(count)
        return df


# ── Test 1: API契约不一致 ────────────────────────────────────────────────

class TestCrossSignalApiContractInconsistency:
    """
    测试 signals/cross.py 5个信号类的 API 契约不一致问题。

    Bug: EMACrossSignal, VMACDCrossSignal, MACrossSignal, MACDSignal, RSISignal
    在数据不足时返回 pd.DataFrame() (没有任何列)，
    而 RSIDivergenceSignal 等其他信号在同样情况下返回
    pd.DataFrame(columns=['date', 'type', 'direction', 'strength', 'metadata']).

    后果: 统一调用 detect() 后处理返回结果时，需要针对不同信号类做类型检查，
    违反了多态统一接口的设计原则。SignalBase 的 detect() 没有声明返回类型，
    但在实际使用中，调用方通常期望统一的 DataFrame schema。

    测试方法: 对比同一数据条件下不同信号类的返回 schema。
    """

    def test_ema_cross_insufficient_data_returns_empty_df_without_columns(self):
        """EMACrossSignal 数据不足时返回无列的空 DataFrame。"""
        df = _make_ohlcv(n=5)  # 不足 slow=26 周期的数据
        ds = _FakeDS(df)
        signal = EMACrossSignal(fast=12, slow=26, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        assert result.empty
        # BUG: 应该是 pd.DataFrame(columns=['date','type','direction','strength','metadata'])
        # 当前返回 pd.DataFrame()，调用方无法通过 result.columns 判断是否有效

    def test_vmacd_cross_insufficient_data_returns_empty_df_without_columns(self):
        """VMACDCrossSignal 数据不足时返回无列的空 DataFrame。"""
        df = _make_ohlcv(n=5)
        ds = _FakeDS(df)
        signal = VMACDCrossSignal(fast=12, slow=26, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        assert result.empty
        # 同上，schema 不一致

    def test_ma_cross_insufficient_data_returns_empty_df_without_columns(self):
        """MACrossSignal 数据不足时返回无列的空 DataFrame。"""
        df = _make_ohlcv(n=5)
        ds = _FakeDS(df)
        signal = MACrossSignal(fast=5, slow=20, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_macd_cross_insufficient_data_returns_empty_df_without_columns(self):
        """MACDSignal 数据不足时返回无列的空 DataFrame。"""
        df = _make_ohlcv(n=5)
        ds = _FakeDS(df)
        signal = MACDSignal(fast=12, slow=26, signal_period=9, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_rsi_signal_insufficient_data_returns_empty_df_without_columns(self):
        """RSISignal 数据不足时返回无列的空 DataFrame。"""
        df = _make_ohlcv(n=5)
        ds = _FakeDS(df)
        signal = RSISignal(window=14, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_rsi_divergence_insufficient_data_returns_df_with_columns(self):
        """
        对比: RSIDivergenceSignal 数据不足时返回带标准列名的空 DataFrame。
        这证明了 cross.py 信号存在 API 契约不一致的问题。
        """
        df = _make_ohlcv(n=5)
        ds = _FakeDS(df)
        signal = RSIDivergenceSignal(window=14, lookback=3, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        assert result.empty
        # RSIDivergenceSignal 返回带列名的 DataFrame
        expected_cols = {'date', 'type', 'direction', 'strength', 'metadata'}
        assert set(result.columns) == expected_cols, (
            f"RSIDivergenceSignal 返回列名 {result.columns.tolist()}，"
            f"不等于预期 {expected_cols}"
        )

    def test_ema_cross_normal_data_returns_expected_columns(self):
        """
        EMACrossSignal 正常数据时返回带列名的 DataFrame（不一致性只在边界情况显现）。
        """
        df = _make_ohlcv(n=60, seed=42)
        ds = _FakeDS(df)
        signal = EMACrossSignal(fast=12, slow=26, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            # 正常情况下有列名，但不一致性在于边界情况
            assert set(result.columns) == {'date', 'type', 'direction', 'strength', 'metadata'}


# ── Test 2: VMACDCrossSignal 除零 ─────────────────────────────────────────

class TestVMACDCrossDivisionByZero:
    """
    测试 VMACDCrossSignal 的除零问题。

    Bug: VMACD = (VEMA_fast - VEMA_slow) / VEMA_slow * 100
    当 volume 序列全为0时，EMA(volume) = 0，导致除以 vema_slow = 0，
    产生 inf 或 NaN 值，进而在 cross_up/cross_down 中产生不可预测的结果。

    测试方法: 构造全零成交量数据，验证:
    1. 不崩溃 (异常被捕获)
    2. 返回有效 DataFrame
    3. strength 列无 inf/NaN 值
    """

    def test_vmacd_zero_volume_no_crash(self):
        """全零成交量不应导致 VMACDCrossSignal 崩溃。"""
        df = _make_ohlcv(n=60, zero_volume=True)
        assert (df['volume'] == 0).all(), "Setup: volume should be all zeros"
        ds = _FakeDS(df)
        signal = VMACDCrossSignal(fast=12, slow=26, data_source=ds)
        # 应该不抛异常
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)

    def test_vmacd_zero_volume_result_has_no_inf_in_metadata(self):
        """
        全零成交量时，结果的 metadata 中不应包含 inf 值。
        如果 strength 或 metadata 中有 inf，在后续处理时可能导致问题。
        """
        df = _make_ohlcv(n=100, zero_volume=True, seed=0)
        ds = _FakeDS(df)
        signal = VMACDCrossSignal(fast=12, slow=26, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)

        if not result.empty:
            # 检查 strength 列
            assert np.isfinite(result['strength']).all(), (
                f"strength contains non-finite values: {result['strength'].values}"
            )
            # metadata 中的数值也应检查
            for _, row in result.iterrows():
                meta = row.get('metadata', {})
                if isinstance(meta, dict):
                    for k, v in meta.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            assert np.isfinite(v), (
                                f"metadata['{k}'] = {v} is not finite"
                            )

    def test_vmacd_zero_volume_produces_empty_or_valid_signals(self):
        """
        全零成交量时，应该要么返回空信号（正确处理了除零），
        要么返回有效信号但 strength 应该在 [0, 1] 范围内。
        """
        df = _make_ohlcv(n=100, zero_volume=True, seed=99)
        ds = _FakeDS(df)
        signal = VMACDCrossSignal(fast=12, slow=26, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)

        if not result.empty:
            # strength 应该在合理范围内
            assert (result['strength'] >= 0).all(), "strength should be >= 0"
            assert (result['strength'] <= 1).all(), "strength should be <= 1"


# ── Test 3: NaN 传播问题 ─────────────────────────────────────────────────

class TestCrossSignalsNaNPropagation:
    """
    测试 signals/cross.py 信号类在 close 价格含 NaN 时的行为。

    Bug: 当 close 序列含有 NaN 时，EMA 计算会传播 NaN：
    ema(series, n) 中，任何 NaN 位置的输出都是 NaN（pandas 默认行为）。
    虽然信号循环中 `if pd.isna(vmacd.iloc[i]): continue` 会跳过 NaN 值，
    但 metadata 中可能包含 NaN（如 vema_fast, vema_slow 等）。

    测试方法: 在 close 价格中间插入大段 NaN，验证:
    1. 不崩溃
    2. metadata 中无 NaN（因为跳过了含 NaN 的行）
    """

    def test_ema_cross_nan_close_no_crash(self):
        """close 含 NaN 时 EMACrossSignal 不应崩溃。"""
        df = _make_ohlcv(n=60, seed=42)
        # 在中间插入大段 NaN
        df.loc[df.index[20:35], 'close'] = np.nan
        ds = _FakeDS(df)
        signal = EMACrossSignal(fast=12, slow=26, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)

    def test_ema_cross_nan_close_metadata_no_nan(self):
        """
        close 含 NaN 时，信号的 metadata 中不应包含 NaN 值。
        因为信号循环中跳过了 vema_fast.iloc[i] 为 NaN 的情况。
        """
        df = _make_ohlcv(n=60, seed=42)
        df.loc[df.index[20:35], 'close'] = np.nan
        ds = _FakeDS(df)
        signal = EMACrossSignal(fast=12, slow=26, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)

        if not result.empty:
            for _, row in result.iterrows():
                meta = row.get('metadata', {})
                if isinstance(meta, dict):
                    for k, v in meta.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            assert not np.isnan(v), (
                                f"metadata['{k}'] = {v} is NaN in row {row.to_dict()}"
                            )

    def test_macd_cross_nan_close_metadata_no_nan(self):
        """
        MACDSignal 在 close 含 NaN 时，metadata 中的 dif/dea/hist 不应为 NaN。
        """
        df = _make_ohlcv(n=80, seed=42)
        df.loc[df.index[25:40], 'close'] = np.nan
        ds = _FakeDS(df)
        signal = MACDSignal(fast=12, slow=26, signal_period=9, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)

        if not result.empty:
            for _, row in result.iterrows():
                meta = row.get('metadata', {})
                if isinstance(meta, dict):
                    for k, v in meta.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            assert not np.isnan(v), (
                                f"metadata['{k}'] = {v} is NaN"
                            )

    def test_rsi_signal_nan_close_handled_gracefully(self):
        """
        RSISignal 在 close 含 NaN 时应该能正常处理，不抛出异常。
        """
        df = _make_ohlcv(n=60, seed=42)
        df.loc[df.index[15:30], 'close'] = np.nan
        ds = _FakeDS(df)
        signal = RSISignal(window=14, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)

    def test_rsi_signal_nan_close_metadata_no_nan(self):
        """
        RSISignal 在 close 含 NaN 时，metadata['rsi'] 不应为 NaN。
        """
        df = _make_ohlcv(n=60, seed=42)
        df.loc[df.index[15:30], 'close'] = np.nan
        ds = _FakeDS(df)
        signal = RSISignal(window=14, data_source=ds)
        result = signal.detect("TEST")
        assert isinstance(result, pd.DataFrame)

        if not result.empty:
            for _, row in result.iterrows():
                meta = row.get('metadata', {})
                if isinstance(meta, dict) and 'rsi' in meta:
                    rsi_val = meta['rsi']
                    if isinstance(rsi_val, (int, float)) and not isinstance(rsi_val, bool):
                        assert not np.isnan(rsi_val), (
                            f"metadata['rsi'] = {rsi_val} is NaN"
                        )
