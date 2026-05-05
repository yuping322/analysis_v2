"""Tests for evaluation/fdr.py"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import DataMiningResult, FDRController, OutOfSampleResult, QualityGate

# FDRController default min_tests = 10
MIN_TESTS = 10


class TestFDRController:
    def _make_fdr(self, min_tests=4):
        return FDRController(config={"min_tests": min_tests})

    def test_bh_correction_fewer_rejected(self):
        pvals = [0.001, 0.01, 0.04, 0.05, 0.06, 0.1, 0.2, 0.3, 0.4, 0.5]
        fdr = self._make_fdr()
        result = fdr.correct_multiple_testing(pvals)
        uncorrected = sum(p < 0.05 for p in pvals)
        assert result.num_rejected <= uncorrected

    def test_bonferroni_correction(self):
        pvals = [0.001, 0.01, 0.02, 0.5, 0.8]
        fdr = self._make_fdr(min_tests=4)
        result = fdr.correct_multiple_testing(pvals, method="bonferroni")
        assert result.method == "bonferroni"

    def test_holm_correction(self):
        pvals = [0.001, 0.01, 0.02, 0.5, 0.8]
        fdr = self._make_fdr(min_tests=4)
        result = fdr.correct_multiple_testing(pvals, method="holm")
        assert result.method == "holm"

    def test_by_correction(self):
        pvals = [0.001, 0.01, 0.02, 0.5, 0.8]
        fdr = self._make_fdr(min_tests=4)
        result = fdr.correct_multiple_testing(pvals, method="benjamini_yekutieli")
        assert result.method == "benjamini_yekutieli"

    def test_few_tests_no_correction(self):
        """Fewer than min_tests → no correction applied."""
        pvals = [0.001, 0.01]
        fdr = FDRController()  # default min_tests=10
        result = fdr.correct_multiple_testing(pvals)
        assert result.method == "none"

    def test_invalid_method(self):
        pvals = [0.001, 0.01, 0.02, 0.5, 0.8]
        fdr = self._make_fdr(min_tests=4)
        with pytest.raises(ValueError, match="不支持的校正方法"):
            fdr.correct_multiple_testing(pvals, method="invalid")

    def test_detect_data_mining(self):
        fdr = FDRController()
        results = [{"pvalue": 0.001}] * 50
        dm = fdr.detect_data_mining(results, total_tests=1000)
        assert isinstance(dm, DataMiningResult)
        assert len(dm.warnings) > 0

    def test_detect_data_mining_empty(self):
        fdr = FDRController()
        dm = fdr.detect_data_mining([], total_tests=0)
        assert dm.overfitting_score == 0
        assert dm.warnings == []

    def test_oos_strong_factor(self, strong_factor_panel, returns_panel):
        fdr = FDRController()
        # Align panels
        cd = strong_factor_panel.index.intersection(returns_panel[1].index)
        cs = strong_factor_panel.columns.intersection(returns_panel[1].columns)
        fp = strong_factor_panel.loc[cd, cs]
        rp = returns_panel[1].loc[cd, cs]
        result = fdr.out_of_sample_test(fp, rp)
        assert isinstance(result, OutOfSampleResult)
        assert result.oos_performance > 0

    def test_oos_random_factor(self, random_factor_panel, returns_panel):
        fdr = FDRController()
        cd = random_factor_panel.index.intersection(returns_panel[1].index)
        cs = random_factor_panel.columns.intersection(returns_panel[1].columns)
        fp = random_factor_panel.loc[cd, cs]
        rp = returns_panel[1].loc[cd, cs]
        result = fdr.out_of_sample_test(fp, rp)
        assert isinstance(result.stability_score, float)
        assert result.stability_score >= -10  # sanity check, not crash

    def test_oos_minimal_data(self):
        dates = pd.date_range("2024-01-01", periods=10)
        symbols = [f"S{i}" for i in range(20)]
        fp = pd.DataFrame(np.random.randn(10, 20), index=dates, columns=symbols)
        rp = pd.DataFrame(np.random.randn(10, 20), index=dates, columns=symbols)
        fdr = FDRController()
        result = fdr.out_of_sample_test(fp, rp)
        assert isinstance(result.stability_score, float)

    def test_multiple_testing_bias(self):
        fdr = self._make_fdr(min_tests=4)
        pvals = [0.001, 0.01, 0.02, 0.5, 0.8, 0.1, 0.2, 0.3, 0.4, 0.6]
        bias = fdr._calculate_multiple_testing_bias(pvals)
        assert 0 <= bias <= 1

    def test_p_hacking_detected(self):
        fdr = FDRController()
        pvals = [
            0.041, 0.045, 0.049, 0.051, 0.055, 0.042, 0.048,
            0.052, 0.058, 0.044, 0.046, 0.043, 0.047, 0.053,
            0.057, 0.01, 0.5, 0.8, 0.2, 0.3,
        ]
        prob = fdr._calculate_p_hacking_probability(pvals, total_tests=100)
        assert prob > 0

    def test_p_hacking_not_detected(self):
        fdr = FDRController()
        pvals = np.random.uniform(0, 1, 50).tolist()
        prob = fdr._calculate_p_hacking_probability(pvals, total_tests=100)
        assert prob < 0.5


class TestFDRIntegration:
    def test_fdr_after_quality_gate(
        self, strong_factor_panel, returns_panel, random_factor_panel
    ):
        qg = QualityGate(config={"min_periods": 10})
        good = qg.validate_factor(strong_factor_panel, returns_panel)
        bad = qg.validate_factor(random_factor_panel, returns_panel)
        corrected = qg.apply_fdr_correction([good, bad])
        assert len(corrected) == 2
        passed = sum(1 for r in corrected if r.status == "PASSED")
        assert passed <= 1
