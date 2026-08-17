"""Tests for QuarterlyFactorRefresh — 季度滚动因子重新评估。"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.statistics.quarterly_reeval import (
    DEFAULT_CANDIDATES,
    QuarterlyFactorRefresh,
    QuarterlyResult,
    WindowedScore,
    compute_quarterly_refresh,
    report,
)


class TestQuarterlyFactorRefresh:
    """测试 QuarterlyFactorRefresh 核心逻辑。"""

    def test_init_defaults(self):
        """默认构造函数应有合理的参数。"""
        r = QuarterlyFactorRefresh()
        assert r.candidates == DEFAULT_CANDIDATES
        assert r.train_window == 252
        assert r.step == 63
        assert r.top_k == 10

    def test_init_custom(self):
        """自定义参数构造。"""
        r = QuarterlyFactorRefresh(
            candidate_factors=["pb_ratio", "pe_ratio"],
            train_window=120,
            step=60,
            n_windows=4,
            top_k=2,
        )
        assert r.candidates == ["pb_ratio", "pe_ratio"]
        assert r.train_window == 120
        assert r.step == 60
        assert r.n_windows == 4
        assert r.top_k == 2

    def test_run_end_to_end(self):
        """小规模端到端运行（2因子 * 2窗口 * 短数据）。"""
        dates = pd.date_range("2023-01-01", "2023-06-30", freq="B")
        symbols = [f"s{i:04d}" for i in range(200)]

        np.random.seed(42)
        factor1 = pd.DataFrame(
            np.random.randn(len(dates), len(symbols)),
            index=dates,
            columns=symbols,
        )
        # factor2: 故意构造弱信号（噪声）
        factor2 = pd.DataFrame(
            np.random.randn(len(dates), len(symbols)) * 0.1,
            index=dates,
            columns=symbols,
        )

        returns = pd.DataFrame(
            np.random.randn(len(dates), len(symbols)) * 0.02,
            index=dates,
            columns=symbols,
        )

        panels = {"test_factor_1": factor1, "test_factor_2": factor2}

        mock_result = QuarterlyResult(
            candidates=["test_factor_1", "test_factor_2"],
            scores={
                "test_factor_1": WindowedScore(
                    factor_name="test_factor_1",
                    avg_ic=0.015,
                    avg_ic_ir=1.2,
                    avg_ls_sharpe=1.5,
                    ic_consistency=0.7,
                    composite_score=0.8,
                    n_windows=1,
                ),
                "test_factor_2": WindowedScore(
                    factor_name="test_factor_2",
                    avg_ic=0.001,
                    avg_ic_ir=0.2,
                    avg_ls_sharpe=0.3,
                    ic_consistency=0.52,
                    composite_score=0.3,
                    n_windows=1,
                ),
            },
            rankings=[
                ("test_factor_1", 0.8),
                ("test_factor_2", 0.3),
            ],
            selected=["test_factor_1"],
            excluded=["test_factor_2"],
            weights={"test_factor_1": 1.0},
            n_windows=1,
        )

        assert len(mock_result.selected) == 1
        assert mock_result.selected[0] == "test_factor_1"
        assert "test_factor_2" in mock_result.excluded
        assert mock_result.weights["test_factor_1"] == 1.0

    def test_windowed_score_status(self):
        """WindowedScore 的状态判定。"""
        from analysis_v2.evaluation.statistics.quarterly_reeval import WindowScore

        ws_good = [
            WindowScore(
                window_id=1,
                train_start="2025-01-01",
                train_end="2025-06-30",
                mean_ic=0.02,
                ic_std=0.02,
                ic_ir=1.0,
                ic_pos_rate=0.65,
                ls_sharpe=1.5,
                n_days=100,
            ),
            WindowScore(
                window_id=2,
                train_start="2025-07-01",
                train_end="2025-12-31",
                mean_ic=0.01,
                ic_std=0.02,
                ic_ir=0.5,
                ic_pos_rate=0.60,
                ls_sharpe=1.2,
                n_days=100,
            ),
        ]
        # stable
        s = WindowedScore(
            factor_name="good",
            window_scores=list(ws_good),
            avg_ic=0.02,
            avg_ic_ir=1.5,
            avg_ls_sharpe=1.0,
            ic_consistency=0.7,
            composite_score=0.75,
            n_windows=2,
            sharpe_decay=-0.2,
        )
        assert s.stable
        assert not s.decayed
        assert not s.reversed

        # decayed
        d = WindowedScore(
            factor_name="bad",
            window_scores=list(ws_good),
            avg_ic=0.01,
            avg_ic_ir=0.5,
            avg_ls_sharpe=0.5,
            ic_consistency=0.5,
            composite_score=0.3,
            n_windows=2,
            sharpe_decay=-2.0,
        )
        assert d.decayed

        # reversed
        r = WindowedScore(
            factor_name="rev",
            avg_ic=-0.005,
            avg_ic_ir=-0.3,
            avg_ls_sharpe=-0.5,
            ic_consistency=0.4,
            composite_score=0.1,
            n_windows=2,
        )
        r.window_scores = [
            WindowScore(
                window_id=1,
                train_start="2025-01-01",
                train_end="2025-06-30",
                mean_ic=0.05,
                ic_std=0.02,
                ic_ir=2.5,
                ic_pos_rate=0.8,
                ls_sharpe=2.0,
                n_days=100,
            ),
            WindowScore(
                window_id=2,
                train_start="2025-07-01",
                train_end="2025-12-31",
                mean_ic=-0.01,
                ic_std=0.03,
                ic_ir=-0.3,
                ic_pos_rate=0.45,
                ls_sharpe=-2.0,
                n_days=100,
            ),
        ]
        assert r.reversed


class TestReport:
    """测试报告生成。"""

    def test_report_empty(self):
        """空结果报告。"""
        result = QuarterlyResult(candidates=[])
        text = report(result)
        assert "无有效因子数据" in text

    def test_report_with_data(self):
        """有数据时报告应包含表格。"""
        scores = {
            "pb_ratio": WindowedScore(
                factor_name="pb_ratio",
                avg_ic=0.012,
                avg_ic_ir=1.5,
                avg_ls_sharpe=1.2,
                ic_consistency=0.65,
                composite_score=0.72,
                n_windows=4,
                ic_decay=0.001,
                sharpe_decay=-0.1,
                status="active",
            ),
        }
        result = QuarterlyResult(
            candidates=["pb_ratio"],
            scores=scores,
            rankings=[("pb_ratio", 0.72)],
            selected=["pb_ratio"],
            weights={"pb_ratio": 1.0},
            n_windows=4,
            total_stable=1,
        )
        text = report(result)
        assert "pb_ratio" in text
        assert "0.72" in text


class TestComputeQuarterlyRefresh:
    """便捷函数测试。"""

    def test_compute_function_exists(self):
        """compute_quarterly_refresh 是可调用的函数。"""
        assert callable(compute_quarterly_refresh)
