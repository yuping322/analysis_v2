"""Tests for OOSDeployGate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis_v2.strategies.config import StrategyMeta
from analysis_v2.strategies.risk.oos_deploy_gate import (
    OOSDeployGate,
    OOSDeployGateResult,
)


def _meta(name: str = "S1_Test", **kwargs) -> StrategyMeta:
    return StrategyMeta(name=name, config=kwargs)


def _make_cert(
    tmp_path: Path,
    name: str,
    *,
    n_windows: int = 5,
    oos_sharpe: float = 1.2,
    sharpe_decay_rate: float = 0.2,
    direction_consistency: float = 0.8,
    pass_gate: bool = True,
):
    payload = {
        "pass_gate": pass_gate,
        "n_windows": n_windows,
        "oos_sharpe": oos_sharpe,
        "oos_return": 0.10,
        "oos_sharpe_std": 0.05,
        "is_sharpe": 1.5,
        "sharpe_decay_rate": sharpe_decay_rate,
        "oos_rank_ic": 0.05,
        "ic_decay_rate": 0.2,
        "direction_consistency": direction_consistency,
        "oos_data_insufficient": False,
        "failure_reasons": [],
        "window_results": [],
    }
    cert_file = tmp_path / f"{name}.json"
    cert_file.write_text(json.dumps(payload))
    return cert_file


# ─── Reading from disk ────────────────────────────────────────────────


def test_missing_certificate(tmp_path: Path):
    """No certificate on disk → fail with informative reason."""
    gate = OOSDeployGate(certificate_dir=tmp_path)
    result = gate.check(_meta("MissingCert"))
    assert result.strategy_name == "MissingCert"
    assert not result.passed
    assert result.cert is None
    assert any("missing" in f.lower() for f in result.failures)
    assert "missing_oos_certificate" in result.failures[0]


def test_invalid_json(tmp_path: Path):
    """Garbage on disk must not crash; treated as fail."""
    (tmp_path / "Garbage.json").write_text("not-a-json")
    gate = OOSDeployGate(certificate_dir=tmp_path)
    result = gate.check(_meta("Garbage"))
    assert not result.passed
    assert any("invalid" in f.lower() for f in result.failures)


def test_invalid_schema(tmp_path: Path):
    """Schema-violating JSON (missing required fields) must fail safely."""
    (tmp_path / "Bad.json").write_text(json.dumps({"pass_gate": True}))
    gate = OOSDeployGate(certificate_dir=tmp_path)
    result = gate.check(_meta("Bad"))
    assert not result.passed


# ─── Passing cert ──────────────────────────────────────────────────────


def test_passing_certificate(tmp_path: Path):
    """All four thresholds met → passed=True and cert returned."""
    _make_cert(tmp_path, "Passing")
    gate = OOSDeployGate(certificate_dir=tmp_path)
    result = gate.check(_meta("Passing"))
    assert result.passed
    assert result.cert is not None
    assert result.cert.oos_sharpe == pytest.approx(1.2)


def test_check_many_returns_one_per_strategy(tmp_path: Path):
    _make_cert(tmp_path, "A")
    _make_cert(tmp_path, "B")
    gate = OOSDeployGate(certificate_dir=tmp_path)
    out = gate.check_many([_meta("A"), _meta("B"), _meta("C")])
    assert len(out) == 3
    assert [r.passed for r in out] == [True, True, False]


# ─── Threshold failures ────────────────────────────────────────────────


def test_threshold_breach_n_windows(tmp_path: Path):
    _make_cert(tmp_path, "FewWin", n_windows=1)
    gate = OOSDeployGate(certificate_dir=tmp_path)
    result = gate.check(_meta("FewWin"))
    assert not result.passed
    assert any("n_windows<min" in f for f in result.failures)


def test_threshold_breach_oos_sharpe(tmp_path: Path):
    _make_cert(tmp_path, "WeakOOS", oos_sharpe=-0.1)
    gate = OOSDeployGate(certificate_dir=tmp_path)
    result = gate.check(_meta("WeakOOS"))
    assert not result.passed
    assert any("oos_sharpe<min" in f for f in result.failures)


def test_threshold_breach_decay(tmp_path: Path):
    _make_cert(tmp_path, "BadDecay", sharpe_decay_rate=0.9)
    gate = OOSDeployGate(certificate_dir=tmp_path)
    result = gate.check(_meta("BadDecay"))
    assert not result.passed
    assert any("sharpe_decay>max" in f for f in result.failures)


def test_threshold_breach_direction(tmp_path: Path):
    _make_cert(tmp_path, "BadDir", direction_consistency=0.4)
    gate = OOSDeployGate(certificate_dir=tmp_path)
    result = gate.check(_meta("BadDir"))
    assert not result.passed
    assert any("direction<min" in f for f in result.failures)


# ─── Per-strategy overrides ───────────────────────────────────────────


def test_meta_overrides_take_precedence(tmp_path: Path):
    """When meta.config has oos_thresholds, they replace defaults."""
    _make_cert(tmp_path, "Override", oos_sharpe=0.5)
    gate = OOSDeployGate(certificate_dir=tmp_path)
    meta = _meta("Override", oos_thresholds={"min_oos_sharpe": 0.4})
    # Default would fail (0.5 vs default 0.3 it's actually OK), but make a
    # strict override that requires oos_sharpe >= 0.6 → should now fail.
    meta = _meta("Override", oos_thresholds={"min_oos_sharpe": 0.6})
    result = gate.check(meta)
    assert not result.passed
    assert any("oos_sharpe<min" in f for f in result.failures)


# ─── Auto-demotion ─────────────────────────────────────────────────────


def test_auto_demote_mutation(tmp_path: Path):
    """A ``ready`` strategy with failing cert is demoted to ``draft``."""
    _make_cert(tmp_path, "DemoteMe", oos_sharpe=-0.5)
    gate = OOSDeployGate(certificate_dir=tmp_path, auto_demote=True)
    meta = _meta("DemoteMe", production_status="ready")
    result = gate.check(meta)
    assert not result.passed
    assert meta.config["production_status"] == "draft"


def test_no_auto_demote(tmp_path: Path):
    """When auto_demote=False, the meta is left alone."""
    _make_cert(tmp_path, "Keep", oos_sharpe=-0.5)
    gate = OOSDeployGate(certificate_dir=tmp_path, auto_demote=False)
    meta = _meta("Keep", production_status="ready")
    result = gate.check(meta)
    assert not result.passed
    assert meta.config.get("production_status") == "ready"


def test_format_method():
    res_pass = OOSDeployGateResult("X", passed=True)
    res_fail = OOSDeployGateResult("X", passed=False, failures=["bad"])
    assert "PASS" in res_pass.format()
    assert "FAIL" in res_fail.format()
    assert "bad" in res_fail.format()
