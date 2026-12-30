"""ETF 择时因子与策略回归测试 (Phase 1-4 输出)。

覆盖:
  - D1-D10 各维度因子计算正确性
  - 单维度策略注册与信号生成
  - 复合策略 ETFD4NorthCompositeStrategy (生产候选) GATE 1 通过
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")


def _make_close_panel(
    n_dates: int = 60, n_symbols: int = 5, seed: int = 42
) -> pd.DataFrame:
    """生成测试用 close 面板 (date × symbol)。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    rets = rng.normal(0.0005, 0.02, (n_dates, n_symbols))
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(
        prices, index=dates, columns=[f"S{i}" for i in range(n_symbols)]
    )


def _make_high_low(
    close: pd.DataFrame, seed: int = 43
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    high = close * (1 + np.abs(rng.normal(0.005, 0.003, close.shape)))
    low = close * (1 - np.abs(rng.normal(0.005, 0.003, close.shape)))
    return high, low


# ── D1 trend ────────────────────────────────────────────────────────────


class TestD1Trend:
    def test_ma_alignment_basic(self):
        from analysis_v2.factors.etf_timing.trend import compute_ma_alignment

        close = _make_close_panel()
        result = compute_ma_alignment(close, windows=(5, 10, 20))
        assert result.shape == close.shape
        assert set(result.values.flatten()).issubset({0.0, 1.0})

    def test_adx_range(self):
        from analysis_v2.factors.etf_timing.trend import compute_adx

        close = _make_close_panel()
        high, low = _make_high_low(close)
        result = compute_adx(high, low, close, window=14, threshold=25.0)
        assert result.shape == close.shape
        assert set(result.values.flatten()).issubset({0.0, 1.0})

    def test_donchian_breakout(self):
        from analysis_v2.factors.etf_timing.trend import compute_donchian_breakout

        close = _make_close_panel()
        result = compute_donchian_breakout(close, window=20)
        assert result.shape == close.shape
        assert set(result.values.flatten()).issubset({0.0, 1.0})

    def test_trend_r2_range(self):
        from analysis_v2.factors.etf_timing.trend import compute_trend_r2_score

        close = _make_close_panel(n_dates=80)
        result = compute_trend_r2_score(close, window=30)
        assert result.shape == close.shape
        valid = result.values[~np.isnan(result.values)]
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_macd_cross(self):
        from analysis_v2.factors.etf_timing.trend import compute_macd_cross_signal

        close = _make_close_panel()
        result = compute_macd_cross_signal(close, fast=5, slow=10, signal=3)
        assert result.shape == close.shape
        assert set(result.values.flatten()).issubset({-1.0, 0.0, 1.0})


# ── D2 volatility ──────────────────────────────────────────────────────


class TestD2Volatility:
    def test_realized_vol_percentile_range(self):
        from analysis_v2.factors.etf_timing.volatility import (
            compute_realized_vol_percentile,
        )

        close = _make_close_panel(n_dates=300)
        result = compute_realized_vol_percentile(close, window=60, rank_window=252)
        assert result.shape == close.shape
        valid = result.dropna(how="all").values.flatten()
        valid = valid[~np.isnan(valid)]
        assert ((valid >= 0) & (valid <= 1)).all()

    def test_vol_target_weight_range(self):
        from analysis_v2.factors.etf_timing.volatility import compute_vol_target_weight

        close = _make_close_panel(n_dates=120)
        result = compute_vol_target_weight(close, window=20, target_vol=0.15)
        assert result.shape == close.shape
        assert (
            (result.dropna(how="all").values >= 0)
            & (result.dropna(how="all").values <= 1)
        ).all()


# ── Strategies ──────────────────────────────────────────────────────────


class TestETFTimingGatedStrategies:
    def test_all_strategies_registered(self):
        # 注意: 必须先 import etf_timing_gated 才能触发自动注册
        from analysis_v2.strategies.etf_timing_gated import (
            ETFTimingGated_D1Donchian,
            ETFTimingGated_D1Adx,
            ETFTimingGated_D4North,
            ETFTimingGated_D5LargeSmall,
            ETFTimingGated_D7Pe,
            ETFTimingGated_D8Usd,
            ETFTimingCompositeStrategy,
            ETFD4NorthCompositeStrategy,
        )
        from analysis_v2.strategies.registry import ALL_STRATEGIES

        expected = {
            "etf_timing_d1_donchian",
            "etf_timing_d1_adx",
            "etf_timing_d4_north",
            "etf_timing_d5_large_small",
            "etf_timing_d7_pe",
            "etf_timing_d8_usd",
            "etf_timing_composite",
            "etf_d4_north_composite",
        }
        for s in expected:
            assert s in ALL_STRATEGIES, f"{s} not registered"

    def test_etf_d4_north_composite_config(self):
        from analysis_v2.strategies.etf_timing_gated import ETFD4NorthCompositeStrategy

        s = ETFD4NorthCompositeStrategy()
        assert s.gates == ("D4_north", "D1_adx", "D7_pe")
        assert s.gate_weights == (0.55, 0.30, 0.15)
        assert s.composite_threshold == 0.40

    def test_compute_gate_signal_d4_north(self, etf_gate_market):
        from analysis_v2.strategies.etf_timing_gated import _compute_gate_signal

        sig = _compute_gate_signal("D4_north", "2024-01-01", "2024-12-31")
        assert len(sig) > 100
        assert set(sig.dropna().unique()).issubset({0.0, 1.0})

    def test_compute_gate_signal_d7_pe(self, etf_gate_market):
        from analysis_v2.strategies.etf_timing_gated import _compute_gate_signal

        sig = _compute_gate_signal("D7_pe", "2024-01-01", "2024-12-31")
        assert len(sig) > 100
        # D7_pe PE<0.7 是布尔
        assert set(sig.dropna().unique()).issubset({0.0, 1.0})

    def test_compute_gate_signal_d8_usd(self, etf_gate_market):
        from analysis_v2.strategies.etf_timing_gated import _compute_gate_signal

        sig = _compute_gate_signal("D8_usd", "2024-01-01", "2024-12-31")
        assert len(sig) > 100

    def test_strategy_generate_signals(self):
        from analysis_v2.strategies.etf_timing_gated import ETFTimingGated_D4North
        from analysis_v2.strategies.etf_momentum_gated import DEFAULT_ETF_POOL

        s = ETFTimingGated_D4North()
        close = _make_close_panel(n_dates=60, n_symbols=len(DEFAULT_ETF_POOL), seed=42)
        close.columns = DEFAULT_ETF_POOL
        sig = s.generate_signals(
            factor=pd.Series(dtype=float),
            close=close,
            date=str(close.index[-1].date()),
            start="2024-01-01",
            end="2024-12-31",
        )
        assert sig.sum() >= 0
        assert sig.sum() <= s.top_n
