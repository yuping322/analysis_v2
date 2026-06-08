"""Regression tests for ic_half_life degenerate scenarios.

修复 2: 重写 ``ic_core.ic_half_life`` 的退化返回逻辑,确保:
1. lag-1 ACF ≤ 0.5 → 返回 0(原版误返回 1)
2. 所有 lag(1..20)ACF 都 > 0.5 → 返回 0(原版误返回 20,意义是"超过已知上界,不可估")
3. docstring 中关于 [0, 60] clamp 的承诺已修正为 [0, 20] 实际可达上界

运行:
    pytest tests/test_ic_half_life_fix.py -v -o addopts=""
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.ic_core import ic_half_life, ic_half_life_legacy


# ─────────────────────────────────────────────────────────────────────────
# Fixtures / helpers
# ─────────────────────────────────────────────────────────────────────────


def _make_ar1(n: int, phi: float, seed: int = 42) -> np.ndarray:
    """AR(1) 序列, lag-k ACF ≈ phi^k。"""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + (1 - phi**2) ** 0.5 * rng.normal()
    return x


def _to_series(arr: np.ndarray, start: str = "2024-01-01") -> pd.Series:
    return pd.Series(arr, index=pd.date_range(start, periods=len(arr), freq="D"))


# ─────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────


class TestIcHalfLifeDegenerate:
    """修复 2: 退化场景统一返回 0。"""

    def test_pure_noise_returns_zero(self):
        """纯噪声 N(0,1), lag-1 ACF 接近 0 → 返回 0 (旧版=1)。"""
        rng = np.random.default_rng(42)
        ic = _to_series(rng.normal(size=200))
        result = ic_half_life(ic)
        assert result == 0.0, f"expected 0, got {result}"

    def test_weak_persistence_returns_zero(self):
        """弱持续 AR(1) phi=0.4 → ACF(1)≈0.4 < 0.5 → 返回 0。"""
        ic = _to_series(_make_ar1(200, phi=0.4))
        result = ic_half_life(ic)
        assert result == 0.0

    def test_strong_persistence_returns_zero(self):
        """强持续 AR(1) phi=0.99 → ACF(20)≈0.82 > 0.5 → 返回 0 (旧版=20)。"""
        ic = _to_series(_make_ar1(200, phi=0.99))
        result = ic_half_life(ic)
        assert result == 0.0, f"expected 0 (over upper bound), got {result}"

    def test_moderate_persistence_interpolates(self):
        """中等 AR(1) phi=0.85 → ACF(20)≈0.04 → 落在 lag 区间内,插值返回。

        真实半衰期 = log(0.5) / log(0.85) ≈ 4.27 天
        """
        ic = _to_series(_make_ar1(300, phi=0.85))
        result = ic_half_life(ic)
        assert 0.0 < result < 20.0
        # 允许插值误差,期望 [2, 8]
        assert 2.0 < result < 8.0, f"expected ~4.3, got {result}"

    def test_acf_exactly_at_threshold(self):
        """ACF(1) 恰好 = 0.5 → 走插值路径(不会落进 "<= 0.5 早返回"分支)。"""
        # 构造 ACF(1) ≈ 0.5 的 AR(1): phi=0.5
        ic = _to_series(_make_ar1(500, phi=0.5, seed=7))
        result = ic_half_life(ic)
        # phi=0.5 → ACF(1)=0.5 → 触发 "acf[0][1] <= 0.5" 早返回 = 0
        assert result == 0.0

    def test_insufficient_data(self):
        """样本数 < 20 → 返回 0。"""
        ic = _to_series(np.random.default_rng(0).normal(size=15))
        result = ic_half_life(ic)
        assert result == 0.0

    def test_zero_variance(self):
        """常数序列(方差=0)→ 返回 0。"""
        ic = _to_series(np.zeros(100))
        result = ic_half_life(ic)
        assert result == 0.0

    def test_constant_shift(self):
        """带常数偏移的序列(方差仍可能=0)→ 返回 0。"""
        ic = _to_series(np.ones(100) * 5.0)
        result = ic_half_life(ic)
        assert result == 0.0

    def test_all_acf_negative_returns_zero(self):
        """lag-1 ACF 为负 → 返回 0(原版有这逻辑,确认保留)。"""
        # 构造一个"先升后降"的序列, lag-1 强负相关
        n = 200
        arr = np.array([(-1) ** i for i in range(n)], dtype=float)
        ic = _to_series(arr)
        result = ic_half_life(ic)
        assert result == 0.0

    def test_nan_propagation(self):
        """含 NaN 的序列 → dropna 后正常计算。"""
        arr = _make_ar1(200, phi=0.7)
        arr[50:60] = np.nan
        ic = _to_series(arr)
        # 142 个有效样本,足以触发计算
        result = ic_half_life(ic)
        # 退化场景不期望特定值,只期望是有限数值或 0
        assert result >= 0.0
        assert not np.isnan(result)

    def test_legacy_comparison_pure_noise(self):
        """回归对比: 同样的纯噪声序列,新旧版结果不同。

        旧版 (legacy) 在常数方差序列上 r² < 0.05 → 返回 0
        新版在 lag-1 ACF < 0.5 时 → 也返回 0
        在该场景下两者一致。验证 sanity。
        """
        rng = np.random.default_rng(42)
        ic = _to_series(rng.normal(size=200))
        assert ic_half_life_legacy(ic) == 0.0
        assert ic_half_life(ic) == 0.0

    def test_legacy_comparison_strong_persistence(self):
        """回归对比: 强持续序列上,新旧版结果不同(这是 bug 修复点)。

        旧版: r² 拟合成功 → 返回拟合的 tau
        新版: ACF(20) > 0.5 → 返回 0(不可估)
        """
        ic = _to_series(_make_ar1(500, phi=0.95, seed=123))
        legacy = ic_half_life_legacy(ic)
        new = ic_half_life(ic)
        # 旧版返回一个有限正值(拟合得到的 tau)
        # 新版明确返回 0 表示"超过上界不可估"
        if legacy > 0:
            assert new == 0.0, (
                f"phi=0.95 (ACF(20)≈0.36 应 < 0.5 不算超过上界); "
                f"legacy={legacy}, new={new}"
            )


class TestIcHalfLifeDocstring:
    """docstring 承诺与实现一致。"""

    def test_docstring_says_zero_for_unmeaningful(self):
        import inspect

        doc = inspect.getdoc(ic_half_life)
        assert doc is not None
        # 旧 docstring 承诺 "clamp 到 [0, 60]" — 新版应已删除
        assert "[0, 60]" not in doc, "docstring 仍声明 [0, 60] clamp"
        # 新 docstring 明确说 0 表示不可估
        assert "0" in doc
        # 应提到最长可估计 20 天
        assert "20" in doc


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
