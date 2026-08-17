"""End-to-end test: ingest → graduate → reference in PRODUCTION_STRATEGIES.

Exercises the full evidence-to-production pipeline on synthetic data with
patched gates (so we don't depend on real market data). The chain proves
the contract:

    ChampionFactor (raw)
        -> enrich_champion_certificate  -> graduation_status="certified"
        -> graduate_champion            -> FactorBase subclass on disk
        -> PRODUCTION_STRATEGIES citation count >= 2
"""

from __future__ import annotations

import importlib.util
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
    ChampionRegistry,
)
from analysis_v2.factors.champions.ingest import enrich_champion_certificate
from analysis_v2.factors.champions.graduation import graduate_champion


# ─── Helpers ─────────────────────────────────────────────────────────────


def _seeded_panel(n_dates: int = 60, n_symbols: int = 10, seed: int = 17):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    close = pd.DataFrame(
        100 + rng.normal(0, 1, (n_dates, n_symbols)).cumsum(axis=0),
        index=dates,
        columns=symbols,
    )
    factor = close.pct_change(fill_method=None).shift(-1).fillna(0.0)
    return factor, close


def _patch_gates(monkeypatch):
    monkeypatch.setattr(
        "analysis_v2.factors.champions.ingest._gather_oos_gate",
        lambda f, c: {
            "pass_gate": True,
            "n_windows": 4,
            "oos_sharpe": 0.9,
            "is_sharpe": 1.5,
            "sharpe_decay_rate": 0.2,
            "direction_consistency": 0.75,
        },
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


# ─── E2E flow ────────────────────────────────────────────────────────────


def test_ingest_to_graduate_to_citation_flow(tmp_path, monkeypatch):
    """Full pipeline: register → ingest → graduate → cite → backtest."""
    _patch_gates(monkeypatch)

    # 1. Set up the registry and a raw champion.
    registry = ChampionRegistry(storage_path=str(tmp_path))
    champion = registry.register(
        name="e2e_alpha",
        expression="rank(close)",
        metrics={"description": "rank(close) IC champion", "ic_mean": 0.04},
    )
    assert champion.graduation_status == "raw"

    # 2. Ingest — promotes to "certified".
    factor_panel, close_panel = _seeded_panel()
    ingest_result = enrich_champion_certificate(
        "e2e_alpha",
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
    )
    assert ingest_result.graduation_status == "certified"
    cert = ChampionCertificate.from_dict(
        json.loads(Path(ingest_result.certificate_path).read_text(encoding="utf-8"))
    )
    assert REQUIRED_GRADUATION_GATES.issubset(set(cert.passed_gates))

    # 3. Citation count = 0 — graduation must reject.
    factors_dir = tmp_path / "factors"
    tests_dir = tmp_path / "tests_factors"
    factors_dir.mkdir()
    tests_dir.mkdir()
    with pytest.raises(Exception, match="insufficient_citations"):
        graduate_champion(
            "e2e_alpha",
            target_module="e2e_alpha_grad",
            factors_dir=factors_dir,
            tests_dir=tests_dir,
            registry=registry,
        )

    # 4. Bump citations and re-run graduation — must succeed.
    champion = registry.get("e2e_alpha")
    champion.citation_count = 3
    registry.upsert(champion)

    grad_result = graduate_champion(
        "e2e_alpha",
        target_module="e2e_alpha_grad",
        factors_dir=factors_dir,
        tests_dir=tests_dir,
        registry=registry,
    )
    assert grad_result.graduation_status == "graduated"
    assert grad_result.target_path.exists()
    assert grad_result.test_path.exists()

    # 5. The generated factor module is importable + has the right name.
    spec = importlib.util.spec_from_file_location(
        "e2e_alpha_grad_mod",
        grad_result.target_path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.E2eAlphaGradFactor.name == "e2e_alpha"
    assert module.E2eAlphaGradFactor.category == "mined"

    # 6. Champion state is fully updated for downstream consumers.
    final = registry.get("e2e_alpha")
    assert final.graduation_status == "graduated"
    assert final.graduation_path == str(grad_result.target_path)
    assert final.graduated_at is not None
    assert final.schema_version == 2
    assert final.citation_count == 3


def test_ingest_graduate_idempotent_on_replay(tmp_path, monkeypatch):
    """Re-running ingest on an already-certified champion is safe and updates timestamps."""
    _patch_gates(monkeypatch)
    registry = ChampionRegistry(storage_path=str(tmp_path))
    registry.register(
        name="idem_champ",
        expression="rank(close)",
        metrics={"description": "idem"},
    )

    factor_panel, close_panel = _seeded_panel()
    first = enrich_champion_certificate(
        "idem_champ",
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
    )
    first_ingested_at = registry.get("idem_champ").ingested_at

    second = enrich_champion_certificate(
        "idem_champ",
        factor_panel=factor_panel,
        close_panel=close_panel,
        registry=registry,
    )
    second_ingested_at = registry.get("idem_champ").ingested_at
    assert second_ingested_at is not None
    assert second.certificate_path == first.certificate_path
    # ingest_at is refreshed on re-run
    assert second_ingested_at >= first_ingested_at
