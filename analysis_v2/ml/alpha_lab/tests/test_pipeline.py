"""End-to-end pipeline tests for alpha_lab."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


def test_full_pipeline_minimal():
    """Minimal alpha_lab pipeline run (small scale, 2026 only)."""
    from analysis_v2.ml.alpha_lab.config import AlphaLabConfig
    from analysis_v2.ml.alpha_lab.pipeline import run

    cfg = AlphaLabConfig(
        years=(2026,),
        train_years=(2026,),
        oos_year=2026,
        population_size=10,
        n_generations=2,
        max_depth=2,
        top_k=5,
        corr_threshold=0.95,
        pools=["HS300", "ALL"],
        min_coverage=0.5,
    )
    out = Path("/Users/fengzhi/Downloads/git2/analysis_v2/.tmp/al_test_pipeline")
    result = run(cfg, output_dir=out)
    assert result is not None
    assert result.n_candidates_evaluated > 0
    assert result.n_after_dedup > 0
    assert isinstance(result.n_a_plus, int)
    assert result.elapsed_seconds > 0
    assert (out / "result.json").exists()


def test_report_generation():
    """Test that report generation works on a saved result.json."""
    from analysis_v2.ml.alpha_lab.config import AlphaLabConfig
    from analysis_v2.ml.alpha_lab.pipeline import run
    from analysis_v2.ml.alpha_lab.reporting import generate_report

    cfg = AlphaLabConfig(
        years=(2026,),
        train_years=(2026,),
        oos_year=2026,
        population_size=5,
        n_generations=1,
        max_depth=2,
        top_k=3,
        corr_threshold=0.95,
        pools=["ALL"],
        min_coverage=0.5,
    )
    out = Path("/Users/fengzhi/Downloads/git2/analysis_v2/.tmp/al_test_report")
    out.mkdir(parents=True, exist_ok=True)
    result = run(cfg, output_dir=out)
    assert result is not None
    report_path = out / "report.md"
    generate_report(result, report_path)
    assert report_path.exists()
    content = report_path.read_text()
    assert "Alpha Lab Report" in content
    assert "Pipeline Summary" in content


def test_registry_register_and_list():
    """Test ALChampionRegistry works."""
    import tempfile

    from analysis_v2.ml.alpha_lab.grading.a_plus_grader import APlusScore
    from analysis_v2.ml.alpha_lab.registry import ALChampionRegistry
    with tempfile.TemporaryDirectory() as tmp:
        reg = ALChampionRegistry(storage_path=tmp)
        score = APlusScore(
            name="test_alpha_1",
            expression="rank(roe_ttm)",
            total_score=96.0,
            grade="A+",
            is_a_plus=True,
            reasons_pass=["score", "ir"],
            reasons_fail=[],
        )
        c = reg.register_a_plus(name="test_alpha_1", expression="rank(roe_ttm)", score=score)
        assert c.name == "test_alpha_1"
        assert c.metrics.get("a_plus") is True
        assert c.metrics.get("is_grade") == "A+"
        assert c.metrics.get("a_plus_score") == 96.0

        a_plus_list = reg.list_a_plus()
        assert len(a_plus_list) == 1
        assert a_plus_list[0].name == "test_alpha_1"

        top_a_plus = reg.list_top_a_plus(top_k=5)
        assert len(top_a_plus) == 1

        all_champs = reg.list_all()
        assert len(all_champs) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
