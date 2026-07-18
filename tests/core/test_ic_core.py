"""core/ic_core.py::block_bootstrap_ic_test 测试。

从已退役的 ml/platform/evaluators/bootstrap.py（git tag pre-mining-retirement）
移植而来 —— 该函数是唯一实现 moving-block bootstrap（保留 IC 序列自相关结构）
的显著性检验工具，与 ic_confidence_interval（i.i.d. bootstrap）互补。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import block_bootstrap_ic_test


class TestBlockBootstrapICTest:
    def test_strong_signal_is_significant(self) -> None:
        rng = np.random.RandomState(42)
        ic = pd.Series(rng.randn(200) * 0.05 + 0.03)
        result = block_bootstrap_ic_test(ic, n_bootstrap=200)
        assert result["is_significant"] is True
        assert result["p_value"] < 0.1
        assert result["bootstrap_p_value"] < 0.1
        assert result["mean_ic"] > 0

    def test_no_signal_is_not_significant(self) -> None:
        rng = np.random.RandomState(7)
        ic = pd.Series(rng.randn(200) * 0.05)
        result = block_bootstrap_ic_test(ic, n_bootstrap=200)
        assert result["is_significant"] is False

    def test_returns_expected_keys(self) -> None:
        rng = np.random.RandomState(42)
        ic = pd.Series(rng.randn(100) * 0.1 + 0.02)
        result = block_bootstrap_ic_test(ic, n_bootstrap=100)
        assert isinstance(result, dict)
        for key in (
            "mean_ic",
            "std_ic",
            "t_stat",
            "p_value",
            "bootstrap_p_value",
            "is_significant",
            "n_periods",
        ):
            assert key in result
        assert 0.0 <= result["p_value"] <= 1.0
        assert 0.0 <= result["bootstrap_p_value"] <= 1.0

    def test_short_series_returns_nan_without_raising(self) -> None:
        ic = pd.Series([0.01, 0.02])
        result = block_bootstrap_ic_test(ic, n_bootstrap=10)
        assert np.isnan(result["p_value"])
        assert result["is_significant"] is False
        assert result["n_periods"] == 2

    def test_empty_series_returns_nan_without_raising(self) -> None:
        result = block_bootstrap_ic_test(pd.Series([], dtype=float), n_bootstrap=10)
        assert np.isnan(result["p_value"])
        assert result["n_periods"] == 0

    def test_deterministic_given_random_state(self) -> None:
        rng = np.random.RandomState(1)
        ic = pd.Series(rng.randn(60) * 0.05 + 0.01)
        r1 = block_bootstrap_ic_test(ic, n_bootstrap=50, random_state=123)
        r2 = block_bootstrap_ic_test(ic, n_bootstrap=50, random_state=123)
        assert r1 == r2

    def test_dropna_before_computing(self) -> None:
        rng = np.random.RandomState(42)
        clean = pd.Series(rng.randn(100) * 0.05 + 0.02)
        with_nans = pd.concat(
            [clean, pd.Series([np.nan] * 20)], ignore_index=True
        ).sample(frac=1, random_state=0)
        result = block_bootstrap_ic_test(with_nans, n_bootstrap=100)
        assert result["n_periods"] == 100
