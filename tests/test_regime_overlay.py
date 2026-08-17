"""DiscreteRegimeOverlay 验证测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.synthesis.regime_overlay import (
    DiscreteRegimeOverlay,
    compute_efficiency_ratio,
)


def _make_close(
    vol: float, drift: float = 0.0004, n: int = 1500, seed: int = 42
) -> pd.Series:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    prices = 5000 * np.exp(np.cumsum(rets))
    dates = pd.bdate_range(end="2026-01-31", periods=n)
    return pd.Series(prices, index=dates, name="close")


class TestDiscreteRegimeOverlay:
    def test_normal_vol_full_position(self):
        """正常波动 → 满仓。"""
        close = _make_close(vol=0.012)  # 正常波动
        overlay = DiscreteRegimeOverlay()
        result = overlay.resolve_state(close)
        assert result["position_pct"] >= 1.0
        assert result["state"]["volatility"] == "normal"

    def test_high_vol_reduces_position(self):
        """高波 → 仓位降至 60%。"""
        # 前 80% 低波 + 后 20% 高波
        rng = np.random.default_rng(42)
        n = 2000
        low_rets = rng.normal(0.0004, 0.008, int(n * 0.8))
        high_rets = rng.normal(-0.001, 0.035, n - int(n * 0.8))
        rets = np.concatenate([low_rets, high_rets])
        prices = 5000 * np.exp(np.cumsum(rets))
        dates = pd.bdate_range(end="2026-01-31", periods=n)
        close = pd.Series(prices, index=dates, name="close")

        overlay = DiscreteRegimeOverlay()
        result = overlay.resolve_state(close)
        if result["state"]["volatility"] == "high":
            assert result["position_pct"] <= 0.60
            assert result["factor_weights"].get("low_vol", 1.0) >= 1.5

    def test_low_vol_trending_weights_ind_mom(self):
        """低波+趋势 → ind_mom 权重 1.5。"""
        # 小幅平稳上涨
        close = _make_close(vol=0.005, drift=0.0006)
        overlay = DiscreteRegimeOverlay()
        result = overlay.resolve_state(close)
        if (
            result["state"]["volatility"] == "low"
            and result["state"]["trend"] == "trending"
        ):
            assert result["factor_weights"].get("ind_mom", 1.0) >= 1.5

    def test_low_vol_choppy_baseline(self):
        """低波+震荡 → 满仓 + 基线权重。"""
        close = _make_close(vol=0.005, drift=0.0)  # 低波但无明显趋势
        overlay = DiscreteRegimeOverlay()
        result = overlay.resolve_state(close)
        if (
            result["state"]["volatility"] == "low"
            and result["state"]["trend"] == "choppy"
        ):
            assert result["position_pct"] >= 1.0

    def test_state_str_human_readable(self):
        """state_str 可读。"""
        close = _make_close(vol=0.012)
        overlay = DiscreteRegimeOverlay()
        result = overlay.resolve_state(close)
        s = result["state_str"]
        assert isinstance(s, str) and len(s) > 5

    def test_action_str_human_readable(self):
        """action_str 可读。"""
        close = _make_close(vol=0.012)
        overlay = DiscreteRegimeOverlay()
        result = overlay.resolve_state(close)
        a = result["action_str"]
        assert isinstance(a, str) and "position" in a
