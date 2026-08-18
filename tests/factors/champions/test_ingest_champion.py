"""Tests for champion factor ingestion (Schema v2 evidence pack)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.champions.champion_certificate import (
    REQUIRED_GRADUATION_GATES,
    ChampionCertificate,
)
from analysis_v2.factors.champions.champion_registry import (
    ChampionRegistry,
)
from analysis_v2.factors.champions.ingest import (
    IngestResult,
    enrich_champion_certificate,
)


# ─── Helpers ─────────────────────────────────────────────────────────────


def _seeded_panel(
    n_dates: int = 60,
    n_symbols: int = 12,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a synthetic factor + close pair with positive IC."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    close = pd.DataFrame(
        100 + rng.normal(0, 1, (n_dates, n_symbols)).cumsum(axis=0),
        index=dates,
        columns=symbols,
    )
    returns = close.pct_change(fill_method=None)
    factor = returns.shift(-1).fillna(0.0)
    return factor, close


def _register_champion(registry: ChampionRegistry, name: str) -> None:
    registry.register(
        name=name,
        expression="rank(close)",
        metrics={"ic_mean": 0.04, "description": "rank(close) IC champion"},
    )


def _fake_oos_evidence() -> dict:
    return {
        "pass_gate": True,
        "n_windows": 4,
        "oos_sharpe": 0.9,
        "oos_return": 0.12,
        "is_sharpe": 1.5,
        "sharpe_decay_rate": 0.2,
        "direction_consistency": 0.75,
    }


def _patched_enrich(monkeypatch):
    """Patch ingest._gather_* helpers to deterministic values for tests."""
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_oos_gate",
        lambda f, c: _fake_oos_evidence(),
    )
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_dsr_gate",
        lambda f, c: 0.8,
    )
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_pbo_gate",
        lambda f, c: 0.3,
    )
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_neutralized_ic_gate",
        lambda f, c: {"score": 0.05, "evidence": {"ir": 0.5}},
    )
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_regime_cross",
        lambda f, c: {"bull": 0.05, "bear": 0.02, "range": 0.01},
    )


# ─── Tests ──────────────────────────────────────────────────────────────


def test_ingest_writes_certificate_and_real_value(tmp_path, monkeypatch):
    _patched_enrich(monkeypatch)
    registry = ChampionRegistry(storage_path=str(tmp_path))
    _register_champion(registry, "alpha_champ")
    factor_panel, close_panel = _seeded_panel()

    result = enrich_champion_certificate(
        "alpha_champ",
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
    )

    assert isinstance(result, IngestResult)
    assert result.certificate_path is not None
    assert result.certificate_path.exists()
    assert result.real_value_path is not None
    assert result.real_value_path.exists()

    cert = ChampionCertificate.from_dict(
        json.loads(result.certificate_path.read_text(encoding="utf-8"))
    )
    assert cert.name == "alpha_champ"
    assert REQUIRED_GRADUATION_GATES.issubset(set(cert.passed_gates))
    assert cert.is_graduation_eligible()


def test_ingest_updates_champion_schema_v2_fields(tmp_path, monkeypatch):
    _patched_enrich(monkeypatch)
    registry = ChampionRegistry(storage_path=str(tmp_path))
    _register_champion(registry, "alpha_champ")
    factor_panel, close_panel = _seeded_panel()

    enrich_champion_certificate(
        "alpha_champ",
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
    )

    champ = registry.get("alpha_champ")
    assert champ.schema_version == 2
    assert champ.certificate_path is not None
    assert champ.real_value_path is not None
    assert champ.real_value_sha256 is not None
    assert champ.ingested_at is not None
    assert champ.graduation_status == "certified"
    assert champ.real_value_asof == str(factor_panel.index.max().date())


def test_ingest_real_value_sha256_detects_tampering(tmp_path, monkeypatch):
    _patched_enrich(monkeypatch)
    registry = ChampionRegistry(storage_path=str(tmp_path))
    _register_champion(registry, "alpha_champ")
    factor_panel, close_panel = _seeded_panel()

    enrich_champion_certificate(
        "alpha_champ",
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
    )
    champ = registry.get("alpha_champ")
    expected = hashlib.sha256(Path(champ.real_value_path).read_bytes()).hexdigest()
    assert champ.real_value_sha256 == expected

    Path(champ.real_value_path).write_bytes(b"corrupted")
    tampered = hashlib.sha256(Path(champ.real_value_path).read_bytes()).hexdigest()
    assert tampered != champ.real_value_sha256


def test_ingest_missing_gates_yields_raw_status(tmp_path, monkeypatch):
    """When DSR / PBO / neutralized_ic fail, graduation_status stays raw."""
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_oos_gate",
        lambda f, c: _fake_oos_evidence(),
    )
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_dsr_gate",
        lambda f, c: 0.0,
    )
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_pbo_gate",
        lambda f, c: 1.0,
    )
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_neutralized_ic_gate",
        lambda f, c: {},
    )
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_regime_cross",
        lambda f, c: {},
    )

    registry = ChampionRegistry(storage_path=str(tmp_path))
    _register_champion(registry, "weak_champ")
    factor_panel, close_panel = _seeded_panel()

    result = enrich_champion_certificate(
        "weak_champ",
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
    )
    assert result.graduation_status == "raw"
    assert REQUIRED_GRADUATION_GATES - set(result.passed_gates) == {
        "dsr",
        "pbo",
        "neutralized_ic",
    }
    assert registry.get("weak_champ").graduation_status == "raw"


def test_ingest_unknown_champion_raises(tmp_path):
    registry = ChampionRegistry(storage_path=str(tmp_path))
    factor_panel, close_panel = _seeded_panel()
    with pytest.raises(ValueError, match="not found"):
        enrich_champion_certificate(
            "ghost",
            factor_panel=factor_panel,
            close_panel=close_panel,
            registry=registry,
        )


def test_ingest_certificate_persists_evidence_version(tmp_path, monkeypatch):
    _patched_enrich(monkeypatch)
    registry = ChampionRegistry(storage_path=str(tmp_path))
    _register_champion(registry, "alpha_champ")
    factor_panel, close_panel = _seeded_panel()

    result = enrich_champion_certificate(
        "alpha_champ",
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
    )
    payload = json.loads(result.certificate_path.read_text(encoding="utf-8"))
    assert payload["evidence_version"] == ChampionCertificate.EVIDENCE_VERSION
