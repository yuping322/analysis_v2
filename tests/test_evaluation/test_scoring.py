"""Tests for evaluation/scoring.py"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import FactorScorer, FactorSelector, QualityGate, compute_ic_weight, rank_factors
from analysis_v2.evaluation.scoring import DYNAMIC_THRESHOLDS, get_grade


class TestGetGrade:
    def test_a(self):
        assert get_grade(96) == "A"

    def test_a_minus(self):
        assert get_grade(87) == "A-"

    def test_c(self):
        assert get_grade(30) == "C"

    def test_d(self):
        assert get_grade(15) == "D"


class TestDynamicThresholds:
    def test_turnover_threshold_stricter_for_short_periods(self):
        assert DYNAMIC_THRESHOLDS[1]["turn"] > DYNAMIC_THRESHOLDS[20]["turn"]

    def test_all_periods_present(self):
        for p in [1, 5, 10, 20]:
            assert p in DYNAMIC_THRESHOLDS
            for key in ["ic", "ir", "ret", "mono", "turn", "tau", "sharpe", "net_ir", "cap"]:
                assert key in DYNAMIC_THRESHOLDS[p]


class TestFactorScorer:
    def test_strong_factor_high_score(self, strong_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        score = FactorScorer().score(qg, period=1)
        assert score.total_score > 60, f"Expected >60, got {score.total_score}"
        assert score.grade not in ("D", "C-", "C", "C+")
        for dim in ("ic", "ir", "spread", "stability", "capacity"):
            assert dim in score.dimension_scores

    def test_random_factor_low_score(self, random_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10}).validate_factor(
            random_factor_panel, returns_panel
        )
        score = FactorScorer().score(qg, period=1)
        assert score.total_score < 60

    def test_score_batch_sorted(
        self, strong_factor_panel, random_factor_panel, returns_panel
    ):
        qg_good = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        qg_bad = QualityGate(config={"min_periods": 10}).validate_factor(
            random_factor_panel, returns_panel
        )
        df = FactorScorer().score_batch({"good": qg_good, "bad": qg_bad})
        assert df.iloc[0]["factor_name"] == "good"
        assert df.iloc[0]["total_score"] >= df.iloc[1]["total_score"]

    def test_custom_weights(self, strong_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        scorer = FactorScorer(
            weights={"ic": 1.0, "ir": 0.0, "spread": 0.0, "stability": 0.0}
        )
        score = scorer.score(qg, period=1)
        assert score.total_score > 0

    def test_score_with_factor_name(self, strong_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        score = FactorScorer().score(qg, period=1, factor_name="my_factor")
        assert score.factor_name == "my_factor"


class TestFactorSelector:
    def test_select_top(self, strong_factor_panel, random_factor_panel, returns_panel):
        qg_good = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        qg_bad = QualityGate(config={"min_periods": 10}).validate_factor(
            random_factor_panel, returns_panel
        )
        df = FactorScorer().score_batch({"good": qg_good, "bad": qg_bad})
        selected = FactorSelector.select(df, min_score=60)
        assert isinstance(selected, list)

    def test_select_max_count(self, strong_factor_panel, returns_panel):
        qg = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        df = FactorScorer().score_batch({"a": qg, "b": qg, "c": qg})
        selected = FactorSelector.select(df, min_score=0, max_count=2)
        assert len(selected) == 2

    def test_rank_by_dimension(
        self, strong_factor_panel, random_factor_panel, returns_panel
    ):
        qg_good = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        qg_bad = QualityGate(config={"min_periods": 10}).validate_factor(
            random_factor_panel, returns_panel
        )
        df = FactorScorer().score_batch({"good": qg_good, "bad": qg_bad})
        ranked = FactorSelector.rank(df, by="total_score")
        assert ranked.iloc[0]["total_score"] >= ranked.iloc[1]["total_score"]


class TestComputeICWeight:
    def test_positive_ic_positive_weight(self):
        ic = pd.Series(np.random.randn(100) * 0.02 + 0.05)
        w = compute_ic_weight(ic, ema_span=20, ic_floor=0.02)
        assert w > 0

    def test_negative_ic_zero_weight(self):
        ic = pd.Series(np.random.randn(100) * 0.02 - 0.05)
        w = compute_ic_weight(ic, ema_span=20, ic_floor=0.02)
        assert w == 0.0

    def test_empty_series(self):
        assert compute_ic_weight(pd.Series([], dtype=float)) == 0.0

    def test_volatility_penalty(self):
        low_vol = pd.Series(np.random.randn(100) * 0.01 + 0.05)
        high_vol = pd.Series(np.random.randn(100) * 0.1 + 0.05)
        w_low = compute_ic_weight(low_vol, vol_penalty=5.0)
        w_high = compute_ic_weight(high_vol, vol_penalty=5.0)
        assert w_low >= w_high


class TestRankFactors:
    def test_basic_ranking(
        self, strong_factor_panel, random_factor_panel, returns_panel
    ):
        qg_good = QualityGate(config={"min_periods": 10}).validate_factor(
            strong_factor_panel, returns_panel
        )
        qg_bad = QualityGate(config={"min_periods": 10}).validate_factor(
            random_factor_panel, returns_panel
        )
        df = rank_factors({"good": qg_good, "bad": qg_bad})
        assert df.iloc[0]["factor_name"] == "good"
