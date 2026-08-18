"""Tests for champion factor graduation (CompoundExpressionFactor -> FactorBase)."""

from __future__ import annotations

import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.champions.champion_certificate import (
    REQUIRED_GRADUATION_GATES,
    ChampionCertificate,
)
from analysis_v2.factors.champions.champion_registry import (
    ChampionFactor,
    ChampionRegistry,
)
from analysis_v2.factors.champions.graduation import (
    IneligibleForGraduation,
    graduate_champion,
    graduation_eligible,
)


# ─── Helpers ─────────────────────────────────────────────────────────────


def _write_certificate(
    cert_dir: Path,
    name: str,
    *,
    dsr: float = 0.8,
    passed_gates: list[str] | None = None,
) -> Path:
    cert_dir.mkdir(parents=True, exist_ok=True)
    path = cert_dir / f"{name}.json"
    gates = passed_gates or sorted(REQUIRED_GRADUATION_GATES | {"cost"})
    payload = {
        "name": name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "oos": {
            "pass_gate": True,
            "oos_sharpe": 0.9,
            "n_windows": 4,
            "is_sharpe": 1.5,
            "sharpe_decay_rate": 0.2,
            "direction_consistency": 0.75,
        },
        "dsr": dsr,
        "pbo": 0.3,
        "neutralized_ic": {"score": 0.05, "evidence": {"ir": 0.5}},
        "cost_adjusted": True,
        "regime_cross": {"bull": 0.05, "bear": 0.02, "range": 0.01},
        "passed_gates": gates,
        "evidence_version": 1,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_real_value(real_dir: Path, name: str) -> Path:
    real_dir.mkdir(parents=True, exist_ok=True)
    path = real_dir / f"{name}.parquet"
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        rng.normal(0, 1, (30, 5)),
        index=pd.bdate_range("2024-01-01", periods=30),
        columns=[f"S{i}" for i in range(5)],
    )
    df.to_parquet(path)
    return path


def _ready_champion(
    tmp_path: Path,
    name: str = "alpha_champ",
    *,
    citations: int = 3,
    dsr: float = 0.8,
    passed_gates: list[str] | None = None,
) -> tuple[ChampionRegistry, ChampionFactor]:
    """Build a registry with a champion that passes every graduation gate."""
    registry = ChampionRegistry(storage_path=str(tmp_path))
    cf = registry.register(
        name=name,
        expression="rank(close)",
        metrics={"description": "rank(close) IC champion", "ic_mean": 0.04},
    )
    cf.citation_count = citations
    cf.schema_version = 2
    cf.certificate_path = str(
        _write_certificate(
            tmp_path / "certificates",
            name,
            dsr=dsr,
            passed_gates=passed_gates,
        )
    )
    cf.real_value_path = str(_write_real_value(tmp_path / "real_values", name))
    registry.upsert(cf)
    return registry, cf


# ─── graduation_eligible unit tests ─────────────────────────────────────


def test_graduation_eligible_happy_path(tmp_path):
    _registry, cf = _ready_champion(tmp_path)
    cert = ChampionCertificate.from_dict(
        json.loads(Path(cf.certificate_path).read_text(encoding="utf-8"))
    )
    ok, reasons = graduation_eligible(cf, cert)
    assert ok, reasons
    assert reasons == []


def test_graduation_eligible_rejects_low_citations(tmp_path):
    _registry, cf = _ready_champion(tmp_path, citations=1)
    cert = ChampionCertificate.from_dict(
        json.loads(Path(cf.certificate_path).read_text(encoding="utf-8"))
    )
    ok, reasons = graduation_eligible(cf, cert)
    assert not ok
    assert any("insufficient_citations" in r for r in reasons)


def test_graduation_eligible_rejects_missing_gate(tmp_path):
    _registry, cf = _ready_champion(
        tmp_path,
        passed_gates=sorted({"oos", "neutralized_ic", "cost"}),
    )
    cert = ChampionCertificate.from_dict(
        json.loads(Path(cf.certificate_path).read_text(encoding="utf-8"))
    )
    ok, reasons = graduation_eligible(cf, cert)
    assert not ok
    assert any("missing_gates" in r for r in reasons)


def test_graduation_eligible_rejects_zero_dsr(tmp_path):
    _registry, cf = _ready_champion(tmp_path, dsr=0.0)
    cert = ChampionCertificate.from_dict(
        json.loads(Path(cf.certificate_path).read_text(encoding="utf-8"))
    )
    ok, reasons = graduation_eligible(cf, cert)
    assert not ok
    assert "dsr_not_positive" in reasons


def test_graduation_eligible_rejects_already_graduated(tmp_path):
    _registry, cf = _ready_champion(tmp_path)
    cf.graduation_status = "graduated"
    cert = ChampionCertificate.from_dict(
        json.loads(Path(cf.certificate_path).read_text(encoding="utf-8"))
    )
    ok, reasons = graduation_eligible(cf, cert)
    assert not ok
    assert "already_graduated" in reasons


# ─── graduate_champion orchestration ─────────────────────────────────────


def test_graduate_champion_writes_factor_and_test_files(tmp_path):
    factors_dir = tmp_path / "factors"
    tests_dir = tmp_path / "tests_factors"
    factors_dir.mkdir()
    tests_dir.mkdir()
    _registry, _cf = _ready_champion(tmp_path)
    regen = ChampionRegistry(storage_path=str(tmp_path))

    result = graduate_champion(
        "alpha_champ",
        target_module="alpha_champ_grad",
        factors_dir=factors_dir,
        tests_dir=tests_dir,
        registry=regen,
    )

    assert result.graduation_status == "graduated"
    assert result.target_path.exists()
    assert result.test_path.exists()
    assert result.target_path.name == "alpha_champ_grad.py"
    assert result.test_path.name == "test_alpha_champ_grad.py"

    # Generated source must contain the right name + class marker.
    src = result.target_path.read_text(encoding="utf-8")
    assert 'name = "alpha_champ"' in src
    assert "class AlphaChampGradFactor" in src
    assert "rank(close)" in src


def test_graduate_champion_updates_registry_metadata(tmp_path):
    factors_dir = tmp_path / "factors"
    tests_dir = tmp_path / "tests_factors"
    factors_dir.mkdir()
    tests_dir.mkdir()
    _, _ = _ready_champion(tmp_path)
    regen = ChampionRegistry(storage_path=str(tmp_path))

    graduate_champion(
        "alpha_champ",
        target_module="alpha_champ_grad",
        factors_dir=factors_dir,
        tests_dir=tests_dir,
        registry=regen,
    )
    cf = regen.get("alpha_champ")
    assert cf.graduation_status == "graduated"
    assert cf.graduation_path is not None
    assert cf.graduation_path.endswith("alpha_champ_grad.py")
    assert cf.graduated_at is not None


def test_graduate_champion_generated_module_is_importable(tmp_path):
    """The generated module should be import-clean via runpy."""
    factors_dir = tmp_path / "factors"
    tests_dir = tmp_path / "tests_factors"
    factors_dir.mkdir()
    tests_dir.mkdir()
    _, _ = _ready_champion(tmp_path)
    regen = ChampionRegistry(storage_path=str(tmp_path))

    result = graduate_champion(
        "alpha_champ",
        target_module="alpha_champ_grad",
        factors_dir=factors_dir,
        tests_dir=tests_dir,
        registry=regen,
    )
    # Import via importlib to ensure source is syntactically valid.
    spec = importlib.util.spec_from_file_location(
        "test_grad_alpha",
        result.target_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "AlphaChampGradFactor")
    cls = module.AlphaChampGradFactor
    assert cls.name == "alpha_champ"
    assert cls.category == "mined"
    # compute() must exist and be callable; actual data fetch is exercised
    # by the integration test in test_graduation_equivalence.py.
    assert callable(getattr(cls, "compute", None))


def test_graduate_champion_ineligible_raises(tmp_path):
    factors_dir = tmp_path / "factors"
    tests_dir = tmp_path / "tests_factors"
    factors_dir.mkdir()
    tests_dir.mkdir()
    _, _ = _ready_champion(tmp_path, citations=0)
    regen = ChampionRegistry(storage_path=str(tmp_path))

    with pytest.raises(IneligibleForGraduation, match="insufficient_citations"):
        graduate_champion(
            "alpha_champ",
            target_module="alpha_champ_grad",
            factors_dir=factors_dir,
            tests_dir=tests_dir,
            registry=regen,
        )


def test_graduate_champion_missing_certificate_raises(tmp_path):
    factors_dir = tmp_path / "factors"
    tests_dir = tmp_path / "tests_factors"
    factors_dir.mkdir()
    tests_dir.mkdir()
    registry, cf = _ready_champion(tmp_path)
    cf.certificate_path = None
    registry.upsert(cf)
    with pytest.raises(IneligibleForGraduation, match="missing_certificate"):
        graduate_champion(
            "alpha_champ",
            target_module="alpha_champ_grad",
            factors_dir=factors_dir,
            tests_dir=tests_dir,
            registry=registry,
        )


def test_graduate_champion_unknown_name_raises(tmp_path):
    factors_dir = tmp_path / "factors"
    tests_dir = tmp_path / "tests_factors"
    factors_dir.mkdir()
    tests_dir.mkdir()
    registry = ChampionRegistry(storage_path=str(tmp_path))
    with pytest.raises(IneligibleForGraduation, match="not in registry"):
        graduate_champion(
            "ghost",
            target_module="ghost_grad",
            factors_dir=factors_dir,
            tests_dir=tests_dir,
            registry=registry,
        )
