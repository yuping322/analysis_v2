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


# ─────────────────────────────────────────────────────────────────────────
# Fix 1: _compute_avg_ic 不被缺失字段的 0 默认值污染
# ─────────────────────────────────────────────────────────────────────────


class TestComputeAvgIc:
    """验证 _compute_avg_ic 不会把缺失 ic_mean 的 period 当成 0 计入均值。

    旧实现: ``np.mean([s.get("ic_mean", 0) for s in period_stats.values()])``
    新实现: 跳过缺失字段,空集返回 0.0
    """

    def test_all_have_ic_mean(self):
        """所有 period 都有 ic_mean,正常平均。"""
        from analysis_v2.ml.alpha_lab.pipeline import _compute_avg_ic

        period_stats = {
            "2024": {"ic_mean": 0.06},
            "2025": {"ic_mean": 0.04},
            "2026": {"ic_mean": 0.02},
        }
        assert _compute_avg_ic(period_stats) == pytest.approx(0.04)

    def test_some_missing_ic_mean_not_polluted(self):
        """部分 period 缺失 ic_mean,不应被当成 0 拉低均值。"""
        from analysis_v2.ml.alpha_lab.pipeline import _compute_avg_ic

        period_stats = {
            "2024": {"ic_mean": 0.05},
            "2025": {"ic_mean": 0.03},
            "2026": {},  # 缺 ic_mean
        }
        # 旧实现会算 (0.05 + 0.03 + 0) / 3 = 0.0267
        # 新实现应算 (0.05 + 0.03) / 2 = 0.04
        result = _compute_avg_ic(period_stats)
        assert result == pytest.approx(0.04)
        assert result > 0.0267, "缺失字段不应被当成 0 污染均值"

    def test_all_missing_returns_zero(self):
        """全部缺失时返回 0.0(不是 NaN)。"""
        from analysis_v2.ml.alpha_lab.pipeline import _compute_avg_ic

        period_stats = {"a": {}, "b": {}, "c": {}}
        assert _compute_avg_ic(period_stats) == 0.0

    def test_empty_dict_returns_zero(self):
        """空 dict 返回 0.0。"""
        from analysis_v2.ml.alpha_lab.pipeline import _compute_avg_ic

        assert _compute_avg_ic({}) == 0.0

    def test_negative_avg_triggers_flip(self):
        """全负 IC 应当触发 f_w = -f_w 的反向逻辑(avg_ic < 0)。"""
        from analysis_v2.ml.alpha_lab.pipeline import _compute_avg_ic

        period_stats = {
            "2024": {"ic_mean": -0.05},
            "2025": {"ic_mean": -0.03},
        }
        assert _compute_avg_ic(period_stats) < 0  # 触发反向

    def test_none_ic_mean_treated_as_missing(self):
        """ic_mean 显式为 None 时也应被跳过(不是被当成 0)。"""
        from analysis_v2.ml.alpha_lab.pipeline import _compute_avg_ic

        period_stats = {
            "2024": {"ic_mean": 0.10},
            "2025": {"ic_mean": None},  # 显式 None
            "2026": {"ic_mean": -0.10},
        }
        # 旧实现:(0.10 + 0 + (-0.10)) / 3 = 0 (错误)
        # 新实现:(0.10 + (-0.10)) / 2 = 0 (巧合一致),但至少不应是 NaN
        result = _compute_avg_ic(period_stats)
        assert result == 0.0
        assert not np_isnan(result)

    def test_direction_decision_unaffected_by_missing(self):
        """关键场景: 缺失字段不改变方向判断。

        旧实现下,3 个 period (0.05, 0.03, 缺失) → avg = 0.0267 (正, 不翻转)
        新实现下,3 个 period (0.05, 0.03, 缺失) → avg = 0.04 (正, 不翻转)
        行为一致(都是正)。

        但如果是 (-0.05, -0.03, 缺失) → 旧 avg = -0.0267 (翻转),新 avg = -0.04 (翻转)
        同样一致。

        真正暴露 bug 的是: 全部缺失时,旧返回 0,新返回 0;或 1/3 缺失但其他 2/3 都负时,
        旧实现被 0 拉成接近 0 的负数,新实现保持原负数。
        """
        from analysis_v2.ml.alpha_lab.pipeline import _compute_avg_ic

        # 1 正 + 1 缺失 (旧被 0 拉低,新保持)
        period_stats = {"a": {"ic_mean": 0.06}, "b": {}}
        new_avg = _compute_avg_ic(period_stats)
        assert new_avg == pytest.approx(0.06)  # 不被 0 污染


def np_isnan(x: float) -> bool:
    import math

    return math.isnan(x)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
