"""evaluation/link_health.py 测试 — 用合成数据验证三层诊断与根因推断。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.link_health import (
    LayerHealth,
    data_health,
    diagnose_pipeline,
    factor_health,
    strategy_health,
)


# ── 合成数据工厂 ──────────────────────────────────────────────────────


def _make_panel(
    n_dates: int = 60,
    n_symbols: int = 50,
    seed: int = 42,
    nan_ratio: float = 0.0,
    missing_dates: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_dates)
    if missing_dates:
        dates = dates[:-missing_dates]
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    arr = rng.standard_normal((len(dates), n_symbols))
    df = pd.DataFrame(arr, index=dates, columns=symbols)
    if nan_ratio > 0:
        mask = rng.random(df.shape) < nan_ratio
        df = df.mask(mask)
    return df


def _make_returns_with_signal(
    factor: pd.DataFrame, signal_strength: float = 0.5, seed: int = 7
) -> pd.DataFrame:
    """生成与因子同形状的收益, signal_strength=0 -> 纯噪声; 1 -> 几乎完全由因子解释。"""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(factor.shape)
    # 让每行 (每日) 的截面秩与因子对齐
    aligned = np.zeros_like(noise)
    for i in range(factor.shape[0]):
        f_row = factor.iloc[i].fillna(0).to_numpy()
        noise_row = noise[i]
        # 截面秩 -> 排序对齐到因子
        f_rank = np.argsort(np.argsort(f_row))
        sorted_noise = np.sort(noise_row)
        aligned[i] = sorted_noise[f_rank]
    return pd.DataFrame(
        signal_strength * aligned + (1 - signal_strength) * noise,
        index=factor.index,
        columns=factor.columns,
    )


# ── Data 层 ────────────────────────────────────────────────────────────


class TestDataHealth:
    def test_empty_panel_critical(self) -> None:
        h = data_health(pd.DataFrame(), "2025-01-01", "2025-12-31")
        assert h.score == 0.0
        assert h.has_critical
        assert ("critical", "panel is empty") in h.issues

    def test_healthy_panel(self) -> None:
        panel = _make_panel(n_dates=120, n_symbols=50)
        h = data_health(panel, "2025-01-01", "2025-07-01")
        assert h.score > 0.9
        assert not h.issues

    def test_high_nan_critical(self) -> None:
        panel = _make_panel(nan_ratio=0.5)
        h = data_health(panel, "2025-01-01", "2025-04-01")
        assert h.score < 0.5
        assert any("NaN" in msg for _, msg in h.issues)

    def test_low_coverage_warning(self) -> None:
        panel = _make_panel(n_dates=120, missing_dates=100)  # 只剩 20 天, 期望 ~365 天
        h = data_health(panel, "2025-01-01", "2026-01-01")
        assert any(sev == "warning" for sev, _ in h.issues)

    def test_score_in_0_1(self) -> None:
        for nan in (0.0, 0.15, 0.5, 0.95):
            panel = _make_panel(nan_ratio=nan)
            h = data_health(panel, "2025-01-01", "2025-07-01")
            assert 0.0 <= h.score <= 1.0


# ── Factor 层 ──────────────────────────────────────────────────────────


class TestFactorHealth:
    def test_perfect_signal(self) -> None:
        """强信号因子 -> 高分, 无 issue。"""
        factor = _make_panel(seed=1)
        returns = _make_returns_with_signal(factor, signal_strength=0.95)
        h = factor_health(factor, returns)
        assert h.score > 0.6
        assert h.details["ic_ir"] > 0.3

    def test_pure_noise_low_score(self) -> None:
        """纯噪声因子 -> score 明显低于有信号因子。

        注意: 合成数据 IC 可能 ~0.02 (随机相关), 不会触发 hard critical 阈值,
        但 score 应明显低于 signal factor。
        """
        factor = _make_panel(seed=1)
        noise_returns = _make_panel(seed=99, n_dates=factor.shape[0])  # 独立噪声
        signal_returns = _make_returns_with_signal(factor, signal_strength=0.9)
        h_noise = factor_health(factor, noise_returns)
        h_signal = factor_health(factor, signal_returns)
        assert h_noise.score < h_signal.score - 0.2, (
            f"noise score {h_noise.score} should be much lower "
            f"than signal score {h_signal.score}"
        )

    def test_low_coverage_warning(self) -> None:
        factor = _make_panel(nan_ratio=0.5)
        returns = _make_panel(n_dates=factor.shape[0], n_symbols=factor.shape[1])
        h = factor_health(factor, returns)
        assert any("coverage" in msg for _, msg in h.issues)

    def test_empty_panels(self) -> None:
        empty = pd.DataFrame()
        h = factor_health(empty, empty)
        assert h.score == 0.0

    def test_no_overlap_critical(self) -> None:
        factor = _make_panel(seed=1)
        # 收益用不同日期范围
        returns = _make_panel(seed=2)
        returns.index = returns.index + pd.DateOffset(years=10)
        h = factor_health(factor, returns)
        assert h.has_critical


# ── Strategy 层 ────────────────────────────────────────────────────────


class TestStrategyHealth:
    def test_positive_sharpe_healthy(self) -> None:
        rng = np.random.default_rng(42)
        rets = pd.Series(rng.normal(0.001, 0.01, 252))
        h = strategy_health(rets)
        assert h.score > 0.4  # 噪声下 Sharpe 约 1.6, 应较健康
        assert h.details["sharpe"] > 0

    def test_negative_sharpe_critical(self) -> None:
        rng = np.random.default_rng(7)
        rets = pd.Series(rng.normal(-0.002, 0.01, 252))
        h = strategy_health(rets)
        assert h.has_critical
        assert h.score < 0.5

    def test_large_drawdown_critical(self) -> None:
        """构造一个回撤 50% 的序列。"""
        rets = pd.Series([0.0] * 50 + [-0.05] * 5 + [0.01] * 50)
        h = strategy_health(rets)
        assert any("drawdown" in msg for _, msg in h.issues)

    def test_empty_returns(self) -> None:
        h = strategy_health(pd.Series([], dtype=float))
        assert h.score == 0.0

    def test_too_few_obs_critical(self) -> None:
        h = strategy_health(pd.Series([0.01, 0.02, 0.01]))
        assert h.has_critical

    def test_with_benchmark_records_excess(self) -> None:
        rng = np.random.default_rng(1)
        rets = pd.Series(rng.normal(0.001, 0.01, 252))
        bench = pd.Series(rng.normal(0.0005, 0.008, 252))
        h = strategy_health(rets, benchmark=bench)
        assert "excess_sharpe" in h.details


# ── 根因推断 ──────────────────────────────────────────────────────────


class TestDiagnosePipeline:
    def test_data_broken_root_cause_data(self) -> None:
        data = data_health(_make_panel(), "2025-01-01", "2025-12-31")
        data.score = 0.2  # 强行模拟 data 层坏了
        diag = diagnose_pipeline(data)
        assert diag["root_cause"] == "data"
        assert "data" in diag["recommendation"]

    def test_factor_broken_root_cause_factor(self) -> None:
        data = data_health(_make_panel(), "2025-01-01", "2025-12-31")
        bad_factor = LayerHealth("factor", 0.2, [("critical", "test")])
        good_factor = LayerHealth("factor", 0.9)
        diag = diagnose_pipeline(data, factors={"bad": bad_factor, "good": good_factor})
        assert diag["root_cause"] == "factor"

    def test_strategy_broken_root_cause_strategy(self) -> None:
        data = data_health(_make_panel(), "2025-01-01", "2025-12-31")
        factor = LayerHealth("factor", 0.8)
        strategy = LayerHealth("strategy", 0.2, [("critical", "drawdown")])
        diag = diagnose_pipeline(data, factors={"f": factor}, strategy=strategy)
        assert diag["root_cause"] == "strategy"

    def test_all_healthy_root_cause_unknown(self) -> None:
        data = data_health(_make_panel(), "2025-01-01", "2025-12-31")
        factor = LayerHealth("factor", 0.9)
        strategy = LayerHealth("strategy", 0.9)
        diag = diagnose_pipeline(data, factors={"f": factor}, strategy=strategy)
        assert diag["root_cause"] == "unknown"

    def test_summary_score_is_mean_of_layers(self) -> None:
        data = LayerHealth("data", 0.6)
        strategy = LayerHealth("strategy", 0.4)
        diag = diagnose_pipeline(data, strategy=strategy)
        assert abs(diag["summary_score"] - 0.5) < 1e-6
