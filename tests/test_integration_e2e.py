from __future__ import annotations

import json
import tempfile

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.statistics.audit.batch_audit import run_batch_audit
from analysis_v2.cli_commands.evaluation import FactorEvaluationCertificate
from analysis_v2.evaluation.statistics.audit.eval_directory import EvalDirectory
from analysis_v2.evaluation.statistics.ic.neutralized_ic import compute_neutralized_ic
from analysis_v2.evaluation.statistics.ic.orthogonality import compute_orthogonality
from analysis_v2.evaluation.protocol.package import (
    CandidatePackage,
    CandidatePackageManifest,
    CertificatePackage,
    PackageIO,
)
from analysis_v2.evaluation.panel_utils import build_factor_panel, build_returns_panel
from analysis_v2.evaluation.statistics.audit.pit_audit import run_pit_audit
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig


def _sample_panels(
    n_days: int = 420, n_names: int = 50
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2024-01-01", periods=n_days)
    cols = [f"s{i:03d}" for i in range(n_names)]
    signal = pd.DataFrame(rng.normal(size=(n_days, n_names)), index=idx, columns=cols)
    next_ret = signal.rank(axis=1, pct=True).sub(0.5).mul(0.004) + pd.DataFrame(
        rng.normal(scale=0.01, size=(n_days, n_names)), index=idx, columns=cols
    )
    close = 100 * (1 + next_ret.shift(1).fillna(0)).cumprod()
    return signal, close


def test_e2e_package_protocol_roundtrip() -> None:
    """Test that candidate package can be written and read back."""
    candidates = [
        {
            "factor_id": "f1",
            "name": "factor_a",
            "expression": "close/ma(close,5)",
            "horizon": 5,
        },
        {
            "factor_id": "f2",
            "name": "factor_b",
            "expression": "volume/ma(volume,20)",
            "horizon": 5,
        },
    ]
    manifest = CandidatePackageManifest(
        batch_id="test_batch_001",
        source="qsearch",
        universe="csi500",
        horizon=5,
        n_candidates=2,
    )
    pkg = CandidatePackage(manifest=manifest, candidates=candidates)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = PackageIO.write_candidate_package(pkg, tmpdir)
        assert (out_dir / "manifest.json").exists()
        assert (out_dir / "candidates.json").exists()
        loaded = PackageIO.read_candidate_package(tmpdir)
        assert loaded.manifest.batch_id == "test_batch_001"
        assert len(loaded.candidates) == 2
        assert loaded.candidates[0]["name"] == "factor_a"


def test_e2e_eval_directory_lifecycle() -> None:
    """Test the incoming->processing->completed lifecycle."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ed = EvalDirectory(tmpdir)
        batch_id = "lifecycle_test"
        ed.place_incoming(batch_id, source="qsearch")
        assert ed.has_batch(batch_id)
        assert (ed.root / "incoming" / batch_id).exists()
        picked = ed.pick_next_incoming()
        assert picked == batch_id
        assert not (ed.root / "incoming" / batch_id).exists()
        assert (ed.root / "processing" / batch_id).exists()
        ed.complete_batch(batch_id)
        assert not (ed.root / "processing" / batch_id).exists()
        assert (ed.root / "completed" / batch_id).exists()
        batches = ed.list_batches("completed")
        assert any(b.batch_id == batch_id for b in batches)


def test_e2e_certificate_package_roundtrip() -> None:
    """Test certificate package write/read."""
    certs = [
        FactorEvaluationCertificate(
            factor_id="f1",
            factor_name="factor_a",
            status="pass",
            grade="A",
            final_score=88.0,
            ic={"ic_mean": 0.05, "ic_ir": 0.8},
        ).to_dict(),
        FactorEvaluationCertificate(
            factor_id="f2",
            factor_name="factor_b",
            status="fail",
            grade="F",
            final_score=30.0,
            failure_reasons=["OOS failed"],
        ).to_dict(),
    ]
    batch_report = {"n_candidates": 2, "n_pass": 1, "n_weak": 0, "n_fail": 1}
    cp = CertificatePackage(
        batch_id="cert_test",
        certificates=certs,
        batch_report=batch_report,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        PackageIO.write_certificate_package(cp, tmpdir)
        loaded = PackageIO.read_certificate_package(tmpdir)
        assert loaded.batch_id == "cert_test"
        assert len(loaded.certificates) == 2
        assert loaded.certificates[0]["status"] == "pass"


def test_e2e_pit_audit() -> None:
    """Test PIT audit on synthetic data."""
    factor, close = _sample_panels(200, 20)
    result = run_pit_audit(factor, close)
    assert result.leakage_score >= 0.0
    assert result.leakage_score <= 1.0
    assert isinstance(result.pass_gate, bool)


def test_e2e_neutralized_ic() -> None:
    """Test neutralized IC computation."""
    factor, close = _sample_panels(200, 30)
    returns = build_returns_panel(close, periods=[1])[1]
    result = compute_neutralized_ic(factor, returns)
    assert isinstance(result.raw_ic_mean, float)
    assert isinstance(result.neutral_ic_mean, float)


def test_e2e_orthogonality() -> None:
    """Test orthogonality check."""
    factor1, _ = _sample_panels(200, 20)
    factor2 = pd.DataFrame(
        np.random.default_rng(9).normal(size=factor1.shape),
        index=factor1.index,
        columns=factor1.columns,
    )
    result = compute_orthogonality({"f1": factor1, "f2": factor2})
    assert result.effective_number_of_bets >= 0
    assert len(result.factor_names) == 2


def test_e2e_batch_audit() -> None:
    """Test batch audit / FDR correction."""
    rng = np.random.default_rng(42)
    p_values = rng.uniform(0.001, 0.5, size=50).tolist()
    result = run_batch_audit(p_values, fdr_alpha=0.05)
    assert result.n_total == 50
    assert result.n_significant >= 0
    assert result.n_fdr_passed >= 0


def test_e2e_cli_evaluate_batch_with_package(tmp_path) -> None:
    """Simulate the CLI evaluate-batch flow using the Python API directly."""
    factor1, close = _sample_panels(300, 30)
    factor2 = pd.DataFrame(
        np.random.default_rng(10).normal(size=factor1.shape),
        index=factor1.index,
        columns=factor1.columns,
    )
    candidates = [
        {"factor_id": "f1", "name": "factor_a", "horizon": 1},
        {"factor_id": "f2", "name": "factor_b", "horizon": 1},
    ]
    factors_data = {"factor_a": factor1, "factor_b": factor2}

    eval_root = tmp_path / "eval_dir"
    ed = EvalDirectory(str(eval_root))
    batch_id = "e2e_cli_test"

    incoming_dir = ed.place_incoming(batch_id)
    manifest = CandidatePackageManifest(
        batch_id=batch_id,
        source="qsearch",
        n_candidates=2,
        horizon=1,
    )
    pkg = CandidatePackage(manifest=manifest, candidates=candidates)
    PackageIO.write_candidate_package(pkg, str(incoming_dir))
    assert (incoming_dir / "manifest.json").exists()

    picked = ed.pick_next_incoming()
    assert picked == batch_id
    processing_dir = ed.processing_path(batch_id)
    assert processing_dir.exists()
    evaluator = UnifiedEvaluator(
        UnifiedConfig(
            periods=(1, 5),
            enabled_gates=["quality_gate"],
        )
    )
    specs = [
        FactorSpec(
            name=c["factor_id"],
            panel=factors_data[c["name"]],
            horizon=c["horizon"],
        )
        for c in candidates
    ]
    certs = evaluator.evaluate_batch(specs, close_data=close)
    assert len(certs) == 2
    batch_report = {
        "n_candidates": len(certs),
        "n_pass": sum(1 for c in certs if c.status == "PASS"),
        "n_weak": sum(1 for c in certs if c.status == "WEAK"),
        "n_fail": sum(1 for c in certs if c.status == "FAIL"),
    }

    cp = CertificatePackage(
        batch_id=batch_id,
        certificates=[c.to_dict() for c in certs],
        batch_report=batch_report,
        manifest=manifest,
    )
    PackageIO.write_certificate_package(cp, str(ed.completed_path(batch_id)))
    ed.complete_batch(batch_id)
    completed_pkg = PackageIO.read_certificate_package(str(ed.completed_path(batch_id)))
    assert completed_pkg.batch_id == batch_id
    assert len(completed_pkg.certificates) == 2
    for c in completed_pkg.certificates:
        assert c["status"] in {"PASS", "WEAK", "FAIL"}
    batches = ed.list_batches("completed")
    assert any(b.batch_id == batch_id for b in batches)
