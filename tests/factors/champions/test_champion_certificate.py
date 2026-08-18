"""Tests for ChampionCertificate."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from analysis_v2.factors.champions.champion_certificate import (
    REQUIRED_GRADUATION_GATES,
    ChampionCertificate,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ─── to_dict / from_dict roundtrip ─────────────────────────────────────


def test_roundtrip_minimal():
    cert = ChampionCertificate(name="champ_a", generated_at=_now())
    out = cert.to_dict()
    cert2 = ChampionCertificate.from_dict(out)
    assert cert2.name == "champ_a"
    assert cert2.generated_at
    assert cert2.evidence_version == 1


def test_roundtrip_full():
    cert = ChampionCertificate(
        name="champ_b",
        generated_at=_now(),
        oos={"oos_sharpe": 1.2, "n_windows": 5},
        dsr=0.7,
        pbo=0.1,
        neutralized_ic={"score": 0.05},
        cost_adjusted=True,
        regime_cross={"bull": 0.04, "bear": -0.02, "range": 0.01},
        passed_gates=["oos", "dsr", "pbo", "neutralized_ic", "cost"],
    )
    out = cert.to_dict()
    cert2 = ChampionCertificate.from_dict(out)
    assert cert2.oos == {"oos_sharpe": 1.2, "n_windows": 5}
    assert cert2.dsr == 0.7
    assert cert2.passed_gates == [
        "cost",
        "dsr",
        "neutralized_ic",
        "oos",
        "pbo",
    ]  # sorted


def test_from_dict_ignores_unknown_fields():
    payload = {
        "name": "x",
        "generated_at": _now(),
        "future_field": "ignored",
    }
    cert = ChampionCertificate.from_dict(payload)
    assert cert.name == "x"


# ─── is_graduation_eligible ───────────────────────────────────────────


def test_eligible_all_hard_gates_passed_and_dsr_positive():
    cert = ChampionCertificate(
        name="ready",
        generated_at=_now(),
        dsr=0.5,
        passed_gates=["oos", "dsr", "pbo", "neutralized_ic", "cost"],
    )
    assert cert.is_graduation_eligible()


def test_ineligible_missing_oos():
    cert = ChampionCertificate(
        name="missing_oos",
        generated_at=_now(),
        dsr=0.5,
        passed_gates=["dsr", "pbo", "neutralized_ic"],
    )
    assert not cert.is_graduation_eligible()
    assert "oos" in cert.missing_hard_gates()


def test_ineligible_dsr_zero():
    cert = ChampionCertificate(
        name="zero_dsr",
        generated_at=_now(),
        dsr=0.0,
        passed_gates=["oos", "dsr", "pbo", "neutralized_ic"],
    )
    assert not cert.is_graduation_eligible()


def test_ineligible_dsr_negative():
    cert = ChampionCertificate(
        name="neg_dsr",
        generated_at=_now(),
        dsr=-0.1,
        passed_gates=["oos", "dsr", "pbo", "neutralized_ic"],
    )
    assert not cert.is_graduation_eligible()


def test_missing_hard_gates_correct_set():
    cert = ChampionCertificate(
        name="almost",
        generated_at=_now(),
        dsr=0.3,
        passed_gates=["oos"],  # 3 of 4 missing
    )
    assert cert.missing_hard_gates() == {"dsr", "pbo", "neutralized_ic"}


def test_all_optional_gates_not_required():
    """cost and regime_cross are advisory; missing them doesn't disqualify."""
    cert = ChampionCertificate(
        name="advisory_ok",
        generated_at=_now(),
        dsr=0.6,
        passed_gates=["oos", "dsr", "pbo", "neutralized_ic"],
    )
    assert cert.is_graduation_eligible()


def test_required_gates_constant_includes_four_gates():
    assert REQUIRED_GRADUATION_GATES == frozenset(
        {"oos", "dsr", "pbo", "neutralized_ic"}
    )


def test_min_citations_invalid():
    cert = ChampionCertificate(name="x", generated_at=_now())
    with pytest.raises(ValueError):
        cert.is_graduation_eligible(min_citations=-1)
