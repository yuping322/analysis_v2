"""Each production StrategyMeta should carry a translated StopLossConfig."""
import pytest

from analysis_v2.backtesting.risk_stop_loss import StopLossConfig
from analysis_v2.ml.platform.components.strategy.production_strategies import (
    PRODUCTION_STRATEGIES,
)


def test_p1_has_15pct_stop_loss():
    s = PRODUCTION_STRATEGIES["P1_ConcentratedV1"]
    assert s.stop_loss_config is not None
    assert s.stop_loss_config.position_stop_loss_pct == pytest.approx(0.15)


def test_p6_has_8pct_via_v5_risk_control():
    s = PRODUCTION_STRATEGIES["P6v2_V5RiskControl"]
    assert s.stop_loss_config is not None
    assert s.stop_loss_config.position_stop_loss_pct == pytest.approx(0.08)


def test_p4_p5_have_default_stop_loss():
    for name in ("P4_BestV5", "P5_CleanV1"):
        s = PRODUCTION_STRATEGIES[name]
        assert s.stop_loss_config is not None
        assert s.stop_loss_config.position_stop_loss_pct > 0


def test_all_production_strategies_have_stop_loss_config():
    missing = [n for n, s in PRODUCTION_STRATEGIES.items() if s.stop_loss_config is None]
    assert not missing, f"strategies without stop_loss_config: {missing}"


def test_stop_loss_config_is_typed():
    s = PRODUCTION_STRATEGIES["P1_ConcentratedV1"]
    assert isinstance(s.stop_loss_config, StopLossConfig)


