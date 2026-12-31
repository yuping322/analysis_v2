"""Tests for analysis_v2.strategies.risk.wiring.

Covers: build_risk_pipeline (config parsing per sub-block), has_risk_config,
and RiskAwareStrategy (delegation + cash application).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.config import StrategyMeta
from analysis_v2.strategies.risk.cash_allocator import (
    ContinuousCashAllocator,
    ThresholdCashAllocator,
)
from analysis_v2.strategies.risk.decay_monitor import DecayConfig, DecayMonitor
from analysis_v2.strategies.risk.oos_deploy_gate import OOSDeployGate, OOSGateConfig
from analysis_v2.strategies.risk.pipeline import RiskPipeline
from analysis_v2.strategies.risk.wiring import (
    RiskAwareStrategy,
    build_risk_pipeline,
    has_risk_config,
)


# ── Fixtures ────────────────────────────────────────────────────────


def _meta(config: dict[str, Any] | None = None) -> StrategyMeta:
    """Minimal StrategyMeta with the given config block."""
    return StrategyMeta(
        name="wiring_test",
        group="production",
        config=config or {},
    )


def _mock_strategy(weights: pd.DataFrame) -> MagicMock:
    """Mock inner strategy that returns a fixed weight matrix."""
    s = MagicMock()
    s.name = "mock_inner"
    s.generate.return_value = weights
    return s


def _make_weights(n_dates: int = 5, n_symbols: int = 3) -> pd.DataFrame:
    """Uniform-weight matrix (rows sum to 1)."""
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.1, 0.9, size=(n_dates, n_symbols))
    normed = raw / raw.sum(axis=1, keepdims=True)
    return pd.DataFrame(
        normed,
        index=pd.bdate_range("2025-01-01", periods=n_dates),
        columns=[f"S{i}" for i in range(n_symbols)],
    )


# ── build_risk_pipeline ─────────────────────────────────────────────


def test_build_risk_pipeline_empty_config_returns_defaults() -> None:
    """空 config: cash=None, min_holdings=None, oos=OOSDeployGate(), decay=DecayMonitor()."""
    pipeline = build_risk_pipeline(_meta())
    assert isinstance(pipeline, RiskPipeline)
    assert pipeline.cash_allocator is None
    assert pipeline.min_holdings is None
    assert isinstance(pipeline.oos_gate, OOSDeployGate)
    assert isinstance(pipeline.decay_monitor, DecayMonitor)


def test_build_risk_pipeline_continuous_cash() -> None:
    """cash={type: continuous, min_cash_ratio: 0.2} → ContinuousCashAllocator(0.2)."""
    meta = _meta({"risk": {"cash": {"type": "continuous", "min_cash_ratio": 0.2}}})
    pipeline = build_risk_pipeline(meta)
    assert isinstance(pipeline.cash_allocator, ContinuousCashAllocator)
    assert pipeline.cash_allocator.min_cash_ratio == 0.2


def test_build_risk_pipeline_continuous_cash_default_type() -> None:
    """cash 块省略 type 时默认 continuous，min_cash_ratio 默认 0.0。"""
    meta = _meta({"risk": {"cash": {}}})
    pipeline = build_risk_pipeline(meta)
    assert isinstance(pipeline.cash_allocator, ContinuousCashAllocator)
    assert pipeline.cash_allocator.min_cash_ratio == 0.0


def test_build_risk_pipeline_threshold_cash() -> None:
    """cash={type: threshold, low: 0.3, high: 0.7, ...} → ThresholdCashAllocator。"""
    meta = _meta(
        {
            "risk": {
                "cash": {
                    "type": "threshold",
                    "low_threshold": 0.3,
                    "high_threshold": 0.7,
                    "cash_ratio_low": 1.0,
                    "cash_ratio_mid": 0.5,
                    "cash_ratio_high": 0.0,
                }
            }
        }
    )
    pipeline = build_risk_pipeline(meta)
    assert isinstance(pipeline.cash_allocator, ThresholdCashAllocator)
    a = pipeline.cash_allocator
    assert a.low_threshold == 0.3
    assert a.high_threshold == 0.7


def test_build_risk_pipeline_decay_config() -> None:
    """decay 块覆盖默认 DecayConfig 字段。"""
    meta = _meta(
        {
            "risk": {
                "decay": {
                    "decay_retire_ratio": 0.5,
                    "decay_retire_streak": 3,
                    "min_oos_window_days": 126,
                    "reeval_cadence_days": 14,
                }
            }
        }
    )
    pipeline = build_risk_pipeline(meta)
    assert isinstance(pipeline.decay_monitor, DecayMonitor)
    assert isinstance(pipeline.decay_monitor.config, DecayConfig)
    cfg = pipeline.decay_monitor.config
    assert cfg.decay_retire_ratio == 0.5
    assert cfg.decay_retire_streak == 3
    assert cfg.min_oos_window_days == 126
    assert cfg.reeval_cadence_days == 14


def test_build_risk_pipeline_oos_config() -> None:
    """oos 块覆盖默认 OOSGateConfig 字段。"""
    meta = _meta({"risk": {"oos": {"min_oos_sharpe": 0.8, "max_decay": 0.4}}})
    pipeline = build_risk_pipeline(meta)
    assert isinstance(pipeline.oos_gate, OOSDeployGate)
    assert isinstance(pipeline.oos_gate.default_thresholds, OOSGateConfig)
    th = pipeline.oos_gate.default_thresholds
    assert th.min_oos_sharpe == 0.8
    assert th.max_decay == 0.4


def test_build_risk_pipeline_all_blocks() -> None:
    """三个 sub-block 同时存在：cash + decay + oos 全部生效。"""
    meta = _meta(
        {
            "risk": {
                "cash": {"type": "continuous", "min_cash_ratio": 0.1},
                "decay": {"decay_retire_ratio": 0.4},
                "oos": {"min_oos_sharpe": 0.6},
            }
        }
    )
    pipeline = build_risk_pipeline(meta)
    assert pipeline.cash_allocator is not None
    assert pipeline.decay_monitor.config.decay_retire_ratio == 0.4
    assert pipeline.oos_gate.default_thresholds.min_oos_sharpe == 0.6


# ── has_risk_config ─────────────────────────────────────────────────


def test_has_risk_config_false_for_empty() -> None:
    """config 没有 risk 块 → False。"""
    assert has_risk_config(_meta()) is False
    assert has_risk_config(_meta({"unrelated_key": 1})) is False


def test_has_risk_config_false_for_empty_risk_dict() -> None:
    """risk={} 或全 None → False。"""
    assert has_risk_config(_meta({"risk": {}})) is False
    assert has_risk_config(_meta({"risk": {"cash": None}})) is False


@pytest.mark.parametrize("subkey", ["cash", "decay", "oos"])
def test_has_risk_config_true_per_subkey(subkey: str) -> None:
    """任一子块 truthy → True。"""
    assert has_risk_config(_meta({"risk": {subkey: {"x": 1}}})) is True


# ── RiskAwareStrategy ───────────────────────────────────────────────


def test_risk_aware_strategy_name_with_cash() -> None:
    """pipeline.cash_allocator 非空时 name 末尾加 '_cash'。"""
    inner = _mock_strategy(_make_weights())
    pipeline = build_risk_pipeline(_meta({"risk": {"cash": {"min_cash_ratio": 0.1}}}))
    s = RiskAwareStrategy(inner=inner, pipeline=pipeline, meta=_meta())
    assert s.name == "mock_inner_cash"


def test_risk_aware_strategy_name_without_cash() -> None:
    """pipeline.cash_allocator=None 时 name 不加后缀。"""
    inner = _mock_strategy(_make_weights())
    pipeline = build_risk_pipeline(_meta())
    s = RiskAwareStrategy(inner=inner, pipeline=pipeline, meta=_meta())
    assert s.name == "mock_inner"


def test_risk_aware_strategy_generate_delegates() -> None:
    """generate() 直接转发到 inner（不应用 cash）。"""
    weights = _make_weights()
    inner = _mock_strategy(weights)
    pipeline = build_risk_pipeline(_meta({"risk": {"cash": {"min_cash_ratio": 0.1}}}))
    s = RiskAwareStrategy(inner=inner, pipeline=pipeline, meta=_meta())
    factor_panels: dict[str, pd.DataFrame] = {}
    close = _make_weights()
    out = s.generate(factor_panels, close, foo="bar")
    inner.generate.assert_called_once_with(factor_panels, close, foo="bar")
    pd.testing.assert_frame_equal(out, weights)


def test_risk_aware_strategy_apply_cash_no_op_when_none() -> None:
    """cash_allocator=None 时 apply_cash 是 no-op。"""
    weights = _make_weights()
    inner = _mock_strategy(weights)
    pipeline = build_risk_pipeline(_meta())
    s = RiskAwareStrategy(inner=inner, pipeline=pipeline, meta=_meta())
    regime = pd.Series(0.5, index=weights.index)
    out = s.apply_cash(weights, regime)
    pd.testing.assert_frame_equal(out, weights)


def test_risk_aware_strategy_apply_cash_pre_multiplies() -> None:
    """A regime below the permitted exposure scales every weight."""
    weights = _make_weights(n_dates=3, n_symbols=2)
    inner = _mock_strategy(weights)
    pipeline = build_risk_pipeline(_meta({"risk": {"cash": {"min_cash_ratio": 0.3}}}))
    s = RiskAwareStrategy(inner=inner, pipeline=pipeline, meta=_meta())
    # A 30% cash floor permits up to 70% exposure.
    regime = pd.Series(0.6, index=weights.index)
    out = s.apply_cash(weights, regime)
    expected_sums = weights.sum(axis=1) * 0.6
    actual_sums = out.sum(axis=1)
    pd.testing.assert_series_equal(actual_sums, expected_sums, check_names=False)


def test_risk_aware_strategy_apply_cash_enforces_minimum_cash() -> None:
    """The wrapper must preserve the allocator's cash floor on every date."""
    weights = _make_weights(n_dates=3, n_symbols=2)
    pipeline = build_risk_pipeline(_meta({"risk": {"cash": {"min_cash_ratio": 0.5}}}))
    strategy = RiskAwareStrategy(inner=_mock_strategy(weights), pipeline=pipeline, meta=_meta())
    regime = pd.Series([0.2, 0.6, 1.0], index=weights.index)
    expected = weights.mul(pd.Series([0.2, 0.5, 0.5], index=weights.index), axis=0)
    pd.testing.assert_frame_equal(strategy.apply_cash(weights, regime), expected)


def test_risk_aware_strategy_check_deployment_uses_oos_gate() -> None:
    """check_deployment 把 meta 喂给 oos_gate.check 并返回结果。"""
    inner = _mock_strategy(_make_weights())
    meta = _meta()
    pipeline = build_risk_pipeline(meta)
    s = RiskAwareStrategy(inner=inner, pipeline=pipeline, meta=meta)
    result = s.check_deployment()
    assert result is not None
    # oos_gate.check returns OOSDeployGateResult with .passed bool
    assert hasattr(result, "passed")
