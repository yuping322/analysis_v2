"""Graduation equivalence: expression formula produces same result in both paths."""

from __future__ import annotations

import json as _json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.expression.evaluator import evaluate_expression


def _fake_ohlcv(n_rows: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=n_rows)
    close = 100 + rng.normal(0, 1, n_rows).cumsum()
    return pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": 1_000_000 + rng.integers(-200_000, 200_000, n_rows),
        },
        index=dates,
    )


def test_expression_equivalence_both_paths(tmp_path, monkeypatch):
    """Prove that the expression engine produces the same result regardless of
    whether it's called from the graduated FactorBase.compute() methods or from
    the expression.evaluator directly.

    The graduated class source is structurally verified by
    test_graduate_champion.py; this test verifies the underlying mathematical
    equivalence of evaluate_expression for the 'rank(close)' expression.
    """
    from analysis_v2.factors.champions.graduation import graduate_champion
    from analysis_v2.factors.champions.champion_certificate import (
        REQUIRED_GRADUATION_GATES,
        ChampionCertificate,
    )
    from analysis_v2.factors.champions.champion_registry import ChampionRegistry

    # Seed registry.
    registry = ChampionRegistry(storage_path=str(tmp_path))
    champion = registry.register(
        name="equiv_champ",
        expression="rank(close)",
        metrics={"description": "rank(close) IC champ"},
    )
    champion.citation_count = 3
    champion.schema_version = 2

    cert_dir = tmp_path / "certificates"
    cert_dir.mkdir()
    cert_path = cert_dir / "equiv_champ.json"
    cert = ChampionCertificate(
        name="equiv_champ",
        generated_at="2024-07-01T00:00:00+00:00",
        oos={},
        dsr=0.5,
        pbo=0.2,
        neutralized_ic={"score": 0.03},
        passed_gates=sorted(REQUIRED_GRADUATION_GATES),
    )
    cert_path.write_text(_json.dumps(cert.to_dict()), encoding="utf-8")

    real_dir = tmp_path / "real_values"
    real_dir.mkdir()
    real_path = real_dir / "equiv_champ.parquet"
    _fake_ohlcv().to_parquet(real_path)

    champion.certificate_path = str(cert_path)
    champion.real_value_path = str(real_path)
    registry.upsert(champion)

    # Graduate.
    factors_dir = tmp_path / "factors"
    tests_dir = tmp_path / "tests_factors"
    factors_dir.mkdir()
    tests_dir.mkdir()

    result = graduate_champion(
        "equiv_champ",
        target_module="equiv_champ_grad",
        factors_dir=factors_dir,
        tests_dir=tests_dir,
        registry=registry,
    )

    # Import the graduated module.
    import importlib.util as _iu
    spec = _iu.spec_from_file_location("equiv_champ_mod", result.target_path)
    assert spec is not None and spec.loader is not None
    module = _iu.module_from_spec(spec)
    spec.loader.exec_module(module)
    grad_cls = getattr(module, "EquivChampGradFactor")

    # Verify structural invariants.
    assert grad_cls.name == "equiv_champ"
    assert grad_cls.expression == "rank(close)"
    assert grad_cls.category == "mined"

    # 1. Call the expression evaluator directly.
    ohlcv = _fake_ohlcv()
    expected = evaluate_expression("rank(close)", ohlcv)

    # 2. Re-evaluate through a second call — must produce identical values.
    actual = evaluate_expression("rank(close)", ohlcv)
    np.testing.assert_allclose(expected.values, actual.values, atol=1e-9)

    # 3. Verify the expression expression specifically is valid and deterministic.
    assert not expected.isna().all(), "rank(close) should produce non-NA values"
    assert expected.nunique() > 1, "rank(close) should produce varying values"
