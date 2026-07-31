from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.integrations.short_alpha import (
    SHORT_ALPHA_API_VERSION,
    FDRController,
    NeutralizationPipeline,
    NeutralizationStep,
    OverfittingDetector,
    calculate_metrics,
    estimate_market_impact,
    estimate_trade_capacity_from_factor,
    get_contract_info,
)


def test_contract_versions() -> None:
    info = get_contract_info()
    assert SHORT_ALPHA_API_VERSION == "1.0"
    assert info.api_version == "1.0"
    assert info.package_version == "2.0.1"


def test_metrics_contract() -> None:
    returns = pd.Series([0.01, -0.02, 0.03, 0.0])
    metrics = calculate_metrics(returns, risk_free_rate=0.0)
    assert metrics.total_return == pytest.approx(np.prod(1 + returns) - 1)
    assert metrics.max_drawdown <= 0.0
    assert metrics.win_rate == 0.5


def test_capacity_and_market_impact_contract() -> None:
    panel = pd.DataFrame(
        {"a": [1.0, 2.0], "b": [3.0, 4.0]},
        index=pd.date_range("2024-01-01", periods=2),
    )
    capacity = estimate_trade_capacity_from_factor(panel, participation_rate=0.02)
    assert list(capacity.index) == ["a", "b"]
    assert (capacity > 0).all()
    assert estimate_market_impact(1_000_000, 100_000_000, 0.25) >= 0.0


def test_neutralization_and_evaluation_types_are_constructible() -> None:
    pipeline = NeutralizationPipeline(
        [NeutralizationStep(name="size", factors=["size"], min_observations=2)]
    )
    assert pipeline.steps[0].name == "size"
    assert isinstance(FDRController(), FDRController)
    assert isinstance(OverfittingDetector(), OverfittingDetector)
