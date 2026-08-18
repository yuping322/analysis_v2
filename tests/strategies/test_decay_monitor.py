"""Tests for DecayMonitor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis_v2.strategies.config import StrategyMeta
from analysis_v2.strategies.risk.decay_monitor import (
    DecayConfig,
    DecayMonitor,
)


def _meta(name: str, **kwargs) -> StrategyMeta:
    return StrategyMeta(name=name, config=kwargs)


def _seed_cert(cert_dir: Path, name: str, oos_sharpe: float = 1.2) -> Path:
    """Seed an OOS certificate file with the given baseline OOS Sharpe."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    path = cert_dir / f"{name}.json"
    path.write_text(
        json.dumps(
            {
                "pass_gate": True,
                "n_windows": 5,
                "oos_sharpe": oos_sharpe,
                "oos_return": 0.10,
                "oos_sharpe_std": 0.05,
                "is_sharpe": 1.5,
                "sharpe_decay_rate": 0.2,
                "oos_rank_ic": 0.05,
                "ic_decay_rate": 0.2,
                "direction_consistency": 0.8,
                "oos_data_insufficient": False,
                "failure_reasons": [],
                "window_results": [],
            }
        )
    )
    return path


# ─── DecayConfig defaults ─────────────────────────────────────────────


def test_decay_config_defaults():
    cfg = DecayConfig()
    assert cfg.decay_retire_ratio == 0.3
    assert cfg.decay_retire_streak == 2


# ─── DecayMonitor.evaluate_against_value ─────────────────────────────


def test_missing_baseline_returns_no_retire(tmp_path: Path):
    """No certificate on disk → verdict has reason, no retirement."""
    monitor = DecayMonitor(
        certificate_dir=tmp_path / "cert", state_dir=tmp_path / "state"
    )
    result = monitor.evaluate_against_value(_meta("NoCert"), current_oos_sharpe=0.5)
    assert not result.should_retire
    assert "missing_baseline" in result.reason


def test_one_period_below_does_not_retire(tmp_path: Path):
    """Single breach → streak=1 < 2, no retire."""
    cert = tmp_path / "cert"
    state = tmp_path / "state"
    _seed_cert(cert, "S1", oos_sharpe=1.0)
    monitor = DecayMonitor(certificate_dir=cert, state_dir=state)
    # current=0.2 → ratio=0.2 < 0.3, streak should become 1, no retire.
    verdict = monitor.evaluate_against_value(_meta("S1"), current_oos_sharpe=0.2)
    assert verdict.streak == 1
    assert not verdict.should_retire
    assert verdict.ratio == pytest.approx(0.2, abs=1e-9)


def test_two_consecutive_breaches_trigger_retire(tmp_path: Path):
    """Two consecutive breaches → streak=2 == threshold, retire."""
    cert = tmp_path / "cert"
    state = tmp_path / "state"
    _seed_cert(cert, "S2", oos_sharpe=1.0)
    monitor = DecayMonitor(
        certificate_dir=cert, state_dir=state, config=DecayConfig(decay_retire_streak=2)
    )
    monitor.evaluate_against_value(_meta("S2"), current_oos_sharpe=0.1)
    verdict = monitor.evaluate_against_value(_meta("S2"), current_oos_sharpe=0.1)
    assert verdict.streak == 2
    assert verdict.should_retire


def test_recovering_resets_streak(tmp_path: Path):
    """A passing check between two breaches must reset the streak."""
    cert = tmp_path / "cert"
    state = tmp_path / "state"
    _seed_cert(cert, "S3", oos_sharpe=1.0)
    monitor = DecayMonitor(
        certificate_dir=cert, state_dir=state, config=DecayConfig(decay_retire_streak=2)
    )
    monitor.evaluate_against_value(_meta("S3"), current_oos_sharpe=0.1)  # streak=1
    monitor.evaluate_against_value(_meta("S3"), current_oos_sharpe=1.0)  # streak=0
    verdict = monitor.evaluate_against_value(
        _meta("S3"), current_oos_sharpe=0.1
    )  # streak=1
    assert verdict.streak == 1
    assert not verdict.should_retire


def test_ratio_above_threshold_no_retire(tmp_path: Path):
    cert = tmp_path / "cert"
    state = tmp_path / "state"
    _seed_cert(cert, "S4", oos_sharpe=1.0)
    monitor = DecayMonitor(certificate_dir=cert, state_dir=state)
    for _ in range(5):
        verdict = monitor.evaluate_against_value(_meta("S4"), current_oos_sharpe=1.0)
    assert verdict.streak == 0
    assert not verdict.should_retire


def test_zero_baseline_handled_gracefully(tmp_path: Path):
    """When baseline OOS Sharpe is 0, ratio must not blow up to NaN/inf."""
    cert = tmp_path / "cert"
    state = tmp_path / "state"
    _seed_cert(cert, "S5", oos_sharpe=0.0)
    monitor = DecayMonitor(certificate_dir=cert, state_dir=state)
    verdict = monitor.evaluate_against_value(_meta("S5"), current_oos_sharpe=0.5)
    assert verdict.ratio in (0.0, 1.0)


def test_ratio_override_works(tmp_path: Path):
    """ratio_override forces a different retire threshold for testing."""
    cert = tmp_path / "cert"
    state = tmp_path / "state"
    _seed_cert(cert, "S6", oos_sharpe=1.0)
    monitor = DecayMonitor(
        certificate_dir=cert, state_dir=state, config=DecayConfig(decay_retire_streak=2)
    )
    # Override ratio to 0.5: current=0.6 means ratio=0.6 (above 0.5), no breach.
    v = monitor.evaluate_against_value(
        _meta("S6"),
        current_oos_sharpe=0.6,
        ratio_override=0.5,
    )
    assert v.ratio == pytest.approx(0.6, abs=1e-9)
    assert v.streak == 0


# ─── State persistence ────────────────────────────────────────────────


def test_state_persists_across_instances(tmp_path: Path):
    """State file is read/written across monitor instances."""
    cert = tmp_path / "cert"
    state = tmp_path / "state"
    _seed_cert(cert, "S7", oos_sharpe=1.0)

    m1 = DecayMonitor(
        certificate_dir=cert, state_dir=state, config=DecayConfig(decay_retire_streak=3)
    )
    m1.evaluate_against_value(_meta("S7"), current_oos_sharpe=0.1)

    # Fresh instance reads the same state dir.
    m2 = DecayMonitor(
        certificate_dir=cert, state_dir=state, config=DecayConfig(decay_retire_streak=3)
    )
    m2.evaluate_against_value(_meta("S7"), current_oos_sharpe=0.1)
    verdict = m2.evaluate_against_value(_meta("S7"), current_oos_sharpe=0.1)
    assert verdict.streak == 3
    assert verdict.should_retire


def test_corrupt_state_file_recovered(tmp_path: Path):
    """A corrupt state file must not crash — recover with streak=0."""
    cert = tmp_path / "cert"
    state = tmp_path / "state"
    _seed_cert(cert, "S8", oos_sharpe=1.0)
    state.mkdir(parents=True, exist_ok=True)
    (state / "S8.json").write_text("this is not json")
    monitor = DecayMonitor(certificate_dir=cert, state_dir=state)
    verdict = monitor.evaluate_against_value(_meta("S8"), current_oos_sharpe=0.5)
    assert verdict.streak == 0  # recovered cleanly


# ─── Verdict.format ────────────────────────────────────────────────────


def test_format_includes_retire_marker():
    from analysis_v2.strategies.risk.decay_monitor import DecayVerdict

    ok = DecayVerdict(
        strategy_name="X",
        baseline_oos_sharpe=1.0,
        current_oos_sharpe=0.8,
        ratio=0.8,
        streak=0,
        should_retire=False,
    )
    ret = DecayVerdict(
        strategy_name="X",
        baseline_oos_sharpe=1.0,
        current_oos_sharpe=0.1,
        ratio=0.1,
        streak=2,
        should_retire=True,
    )
    assert "OK" in ok.format()
    assert "RETIRE" in ret.format()
