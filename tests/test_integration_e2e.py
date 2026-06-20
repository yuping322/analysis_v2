from __future__ import annotations

import json
import tempfile

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.factor_strategy import FactorStrategyConfig, run_factor_strategy_backtest
from analysis_v2.evaluation.batch_audit import run_batch_audit
from analysis_v2.evaluation.candidate import FactorCandidate
from analysis_v2.evaluation.certificate import BatchEvaluationReport, FactorEvaluationCertificate
from analysis_v2.evaluation.eval_directory import EvalDirectory
from analysis_v2.evaluation.full_evaluator import FullEvaluationConfig, FullFactorEvaluator
from analysis_v2.evaluation.neutralized_ic import compute_neutralized_ic
from analysis_v2.evaluation.oos_certificate import OOSGateConfig, OOSValidationConfig, generate_oos_certificate
from analysis_v2.evaluation.orthogonality import compute_orthogonality
from analysis_v2.evaluation.package_protocol import (
    CandidatePackage,
    CandidatePackageManifest,
    CertificatePackage,
    PackageIO,
)
from analysis_v2.evaluation.panel_utils import build_factor_panel, build_returns_panel
from analysis_v2.evaluation.pit_audit import run_pit_audit


def _sample_panels(n_days: int = 420, n_names: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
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
        {"factor_id": "f1", "name": "factor_a", "expression": "close/ma(close,5)", "horizon": 5},
        {"factor_id": "f2", "name": "factor_b", "expression": "volume/ma(volume,20)", "horizon": 5},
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


def test_e2e_full_evaluator_with_random_factors() -> None:
    """End-to-end: create factors -> evaluate -> get certificates."""
    factor1, close = _sample_panels()
    factor2 = pd.DataFrame(
        np.random.default_rng(8).normal(size=factor1.shape),
        index=factor1.index, columns=factor1.columns,
    )
    evaluator = FullFactorEvaluator(
        FullEvaluationConfig(
            periods=(1, 5),
            top_k=15,
            min_coverage=0.1,
            min_oos_windows=1,
            min_oos_sharpe=-10.0,
            max_decay=1.0,
            min_direction_consistency=0.0,
            do_pit_audit=True,
            do_orthogonality=True,
            do_batch_audit=True,
        )
    )
    candidates = [
        FactorCandidate(factor_id="f1", name="factor_a", horizon=1),
        FactorCandidate(factor_id="f2", name="factor_b", horizon=1),
    ]
    factors_data = {"factor_a": factor1, "factor_b": factor2}
    report = evaluator.evaluate_batch(candidates, factors_data, close)
    assert isinstance(report, BatchEvaluationReport)
    assert report.n_candidates == 2
    for cert in report.certificates:
        assert isinstance(cert, FactorEvaluationCertificate)
        assert cert.factor_id in {"f1", "f2"}
        assert cert.status in {"pass", "watch", "fail"}
    assert report.metadata is not None
    if "batch_audit" in (report.metadata or {}):
        ba = report.metadata["batch_audit"]
        assert "n_total" in ba
        assert "n_fdr_passed" in ba


def test_e2e_certificate_package_roundtrip() -> None:
    """Test certificate package write/read."""
    certs = [
        FactorEvaluationCertificate(
            factor_id="f1", factor_name="factor_a", status="pass", grade="A",
            final_score=88.0, ic={"ic_mean": 0.05, "ic_ir": 0.8},
        ).to_dict(),
        FactorEvaluationCertificate(
            factor_id="f2", factor_name="factor_b", status="fail", grade="F",
            final_score=30.0, failure_reasons=["OOS failed"],
        ).to_dict(),
    ]
    batch_report = {"n_candidates": 2, "n_pass": 1, "n_watch": 0, "n_fail": 1}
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
        index=factor1.index, columns=factor1.columns,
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
        index=factor1.index, columns=factor1.columns,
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
        batch_id=batch_id, source="qsearch", n_candidates=2, horizon=1,
    )
    pkg = CandidatePackage(manifest=manifest, candidates=candidates)
    PackageIO.write_candidate_package(pkg, str(incoming_dir))
    assert (incoming_dir / "manifest.json").exists()

    picked = ed.pick_next_incoming()
    assert picked == batch_id
    processing_dir = ed.processing_path(batch_id)
    assert processing_dir.exists()

    evaluator = FullFactorEvaluator(
        FullEvaluationConfig(
            periods=(1, 5),
            top_k=15,
            min_coverage=0.1,
            min_oos_windows=1,
            min_oos_sharpe=-10.0,
            max_decay=1.0,
            min_direction_consistency=0.0,
            do_pit_audit=True,
            do_orthogonality=True,
            do_batch_audit=True,
        )
    )
    candidates_loaded = [FactorCandidate.from_dict(c) for c in candidates]
    report = evaluator.evaluate_batch(candidates_loaded, factors_data, close)
    assert report.n_candidates == 2

    cp = CertificatePackage(
        batch_id=batch_id,
        certificates=[c.to_dict() for c in report.certificates],
        batch_report={
            "n_candidates": report.n_candidates,
            "n_pass": report.n_pass,
            "n_watch": report.n_watch,
            "n_fail": report.n_fail,
        },
        manifest=manifest,
    )
    PackageIO.write_certificate_package(cp, str(ed.completed_path(batch_id)))
    ed.complete_batch(batch_id)

    completed_pkg = PackageIO.read_certificate_package(str(ed.completed_path(batch_id)))
    assert completed_pkg.batch_id == batch_id
    assert len(completed_pkg.certificates) == 2
    for c in completed_pkg.certificates:
        assert c["status"] in {"pass", "watch", "fail"}

    batches = ed.list_batches("completed")
    assert any(b.batch_id == batch_id for b in batches)
