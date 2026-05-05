"""Integration tests: factor computation output → evaluation module pipeline."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import (
    Evaluator, EvaluationResult, FactorScorer, QualityGateResult,
    align_panels, build_factor_panel, build_returns_panel,
    create_tear_sheet, multiindex_to_panel, panel_to_multiindex,
)


class TestFactorComputerOutputToEvaluation:
    """Test: FactorComputer FactorResult(df=DataFrame, errors=[]) → evaluation.data"""

    def test_factor_computer_output_to_factor_panel(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C"]
        rng = np.random.default_rng(42)

        long_rows = []
        for d in dates:
            for s in symbols:
                long_rows.append({
                    "date": d,
                    "symbol": s,
                    "ma5": rng.normal(0, 1),
                    "rsi_14": rng.uniform(30, 70),
                })
        fc_df = pd.DataFrame(long_rows)

        ma5_panel = fc_df.pivot(index="date", columns="symbol", values="ma5")
        assert ma5_panel.shape == (10, 3)

        result = build_factor_panel(ma5_panel)
        assert result.shape == (10, 3)
        pd.testing.assert_frame_equal(result, ma5_panel)

    def test_extract_and_build_single_factor(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        symbols = ["X", "Y"]
        rng = np.random.default_rng(99)

        rows = []
        for d in dates:
            for s in symbols:
                rows.append({"date": d, "symbol": s, "ma5": rng.normal(0, 1), "rsi_14": rng.uniform(30, 70)})
        fc_df = pd.DataFrame(rows)

        for col in ["ma5", "rsi_14"]:
            panel = fc_df.pivot(index="date", columns="symbol", values=col)
            result = build_factor_panel(panel)
            assert result.shape == (5, 2)
            assert list(result.columns) == symbols
            assert all(result.index == dates)


class TestFactorAPIOutputToEvaluation:
    """Test: FactorAPI FactorResult(data={name: DataFrame}) → evaluation.data"""

    def test_factor_result_data_dict_to_factor_panel(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C"]
        rng = np.random.default_rng(42)

        factor_result = {
            "ma5": pd.DataFrame(rng.normal(0, 1, (10, 3)), index=dates, columns=symbols),
            "rsi_14": pd.DataFrame(rng.uniform(30, 70, (10, 3)), index=dates, columns=symbols),
        }

        panel = build_factor_panel(factor_result, factor_name="ma5")
        assert panel.shape == (10, 3)
        pd.testing.assert_frame_equal(panel, factor_result["ma5"])

    def test_to_wide_multiindex_build_factor_panel(self):
        from analysis_v2.factors.api.result import FactorResult as APIFactorResult

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = ["A", "B", "C"]
        rng = np.random.default_rng(42)

        api_result = APIFactorResult(
            data={
                "ma5": pd.DataFrame(rng.normal(0, 1, (10, 3)), index=dates, columns=symbols),
                "rsi_14": pd.DataFrame(rng.uniform(30, 70, (10, 3)), index=dates, columns=symbols),
            },
        )

        wide = api_result.to_wide()
        assert isinstance(wide.columns, pd.MultiIndex)
        assert wide.columns.nlevels == 2

        panel = build_factor_panel(wide, factor_name="ma5")
        assert panel.shape == (10, 3)
        assert list(panel.columns) == symbols

    def test_factor_result_get_method(self):
        from analysis_v2.factors.api.result import FactorResult as APIFactorResult

        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        symbols = ["A", "B"]
        rng = np.random.default_rng(1)

        api_result = APIFactorResult(
            data={"ma5": pd.DataFrame(rng.normal(0, 1, (5, 2)), index=dates, columns=symbols)},
        )
        df = api_result.get("ma5")
        panel = build_factor_panel(df)
        assert panel.shape == (5, 2)


class TestPanelRoundTrip:
    """panel_to_multiindex → multiindex_to_panel 往返一致性"""

    def test_roundtrip_exact(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        symbols = ["A", "B"]
        rng = np.random.default_rng(42)
        original = pd.DataFrame(rng.normal(0, 1, (5, 2)), index=dates, columns=symbols)

        s = panel_to_multiindex(original, "test_factor")
        restored = multiindex_to_panel(s)

        assert restored.shape == original.shape
        assert list(restored.index) == list(original.index)
        assert list(restored.columns) == list(original.columns)
        original_clean = original.copy()
        original_clean.index.name = None
        original_clean.columns.name = None
        restored_clean = restored.copy()
        restored_clean.index.name = None
        restored_clean.columns.name = None
        pd.testing.assert_frame_equal(restored_clean, original_clean)

    def test_roundtrip_with_nans(self):
        dates = pd.date_range("2024-01-01", periods=4, freq="D")
        symbols = ["A", "B", "C"]
        original = pd.DataFrame(
            [[1.0, np.nan, 3.0],
             [np.nan, 5.0, 6.0],
             [7.0, 8.0, np.nan],
             [np.nan, np.nan, 12.0]],
            index=dates, columns=symbols,
        )
        s = panel_to_multiindex(original, "f")
        restored = multiindex_to_panel(s)

        restored_aligned = restored.reindex(index=original.index, columns=original.columns)
        pd.testing.assert_frame_equal(restored_aligned.fillna(0), original.fillna(0))
        assert restored.shape == original.shape


class TestReturnsPanelCalculation:
    """手动验证 build_returns_panel 的前向收益计算"""

    def test_forward_returns_period_1(self):
        close = pd.DataFrame({
            "A": [100, 102, 105, 103, 101, 99, 97, 100, 103, 106],
            "B": [50, 51, 52, 49, 48, 50, 51, 53, 55, 54],
        }, index=pd.date_range("2024-01-01", periods=10, freq="D"))

        rp = build_returns_panel(close, periods=[1])
        assert 1 in rp
        assert rp[1].shape == (9, 2)

        expected_a_0 = 102.0 / 100.0 - 1.0
        assert abs(rp[1].iloc[0, 0] - expected_a_0) < 1e-10

        expected_a_7 = 100.0 / 97.0 - 1.0
        assert abs(rp[1].iloc[6, 0] - expected_a_7) < 1e-10

    def test_forward_returns_period_3_and_5(self):
        close = pd.DataFrame({
            "A": [100, 102, 105, 103, 101, 99, 97, 100, 103, 106],
            "B": [50, 51, 52, 49, 48, 50, 51, 53, 55, 54],
        }, index=pd.date_range("2024-01-01", periods=10, freq="D"))

        rp = build_returns_panel(close, periods=[1, 3, 5])
        assert len(rp) == 3

        assert rp[1].shape == (9, 2)
        assert rp[3].shape == (7, 2)
        assert rp[5].shape == (5, 2)

        expected_a_p3 = 103.0 / 100.0 - 1.0
        assert abs(rp[3].iloc[0, 0] - expected_a_p3) < 1e-10

        expected_a_p5 = 99.0 / 100.0 - 1.0
        assert abs(rp[5].iloc[0, 0] - expected_a_p5) < 1e-10


class TestAlignPanels:
    """对齐面板的正确性验证"""

    def test_align_different_shapes(self):
        n_dates_f = 100
        n_symbols_f = 50
        dates_f = pd.date_range("2024-01-01", periods=n_dates_f, freq="D")
        symbols_f = [f"S{i:04d}" for i in range(n_symbols_f)]

        rng = np.random.default_rng(42)
        factor_panel = pd.DataFrame(rng.normal(0, 1, (n_dates_f, n_symbols_f)), index=dates_f, columns=symbols_f)

        n_dates_r = 90
        n_symbols_r = 45
        dates_r = pd.date_range("2024-01-01", periods=n_dates_r, freq="D")
        symbols_r = [f"S{i:04d}" for i in range(n_symbols_r)]
        returns_panel = pd.DataFrame(rng.normal(0, 0.02, (n_dates_r, n_symbols_r)), index=dates_r, columns=symbols_r)

        afp, arp = align_panels(factor_panel, {1: returns_panel}, min_stocks=10, periods=[1])

        assert len(afp) == n_dates_r
        assert len(afp.columns) == n_symbols_r
        assert len(arp[1]) == n_dates_r
        assert len(arp[1].columns) == n_symbols_r

    def test_align_empty_intersection(self):
        dates1 = pd.date_range("2024-01-01", periods=10, freq="D")
        dates2 = pd.date_range("2024-02-01", periods=10, freq="D")
        symbols = ["A", "B"]
        rng = np.random.default_rng(1)
        fp = pd.DataFrame(rng.normal(0, 1, (10, 2)), index=dates1, columns=symbols)
        rp = pd.DataFrame(rng.normal(0, 1, (10, 2)), index=dates2, columns=symbols)

        afp, arp = align_panels(fp, {1: rp}, min_stocks=1, periods=[1])
        assert len(afp) == 0

    def test_align_min_stocks_filter(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = [f"S{i}" for i in range(50)]
        rng = np.random.default_rng(1)
        fp = pd.DataFrame(rng.normal(0, 1, (10, 50)), index=dates, columns=symbols)
        rp = pd.DataFrame(rng.normal(0, 1, (10, 50)), index=dates, columns=symbols)
        fp.iloc[3, :] = np.nan

        afp, arp = align_panels(fp, {1: rp}, min_stocks=40, periods=[1])
        assert fp.index[3] not in afp.index


class TestFullEvaluate:
    """完整的 Evaluator.evaluate() 调用"""

    def test_evaluate_with_synthetic_data(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        log_rets = rng.normal(0, 0.02, (150, 50))
        log_prices = np.cumsum(log_rets, axis=0)
        close = 100 * np.exp(log_prices)
        close = pd.DataFrame(close, index=dates, columns=symbols)

        fwd_1 = close.pct_change().shift(-1).iloc[:-1]
        noise = rng.normal(0, 0.01, fwd_1.shape)
        factor = pd.DataFrame(2.0 * fwd_1.values + noise, index=fwd_1.index, columns=fwd_1.columns)

        evaluator = Evaluator()
        result = evaluator.evaluate(factor, close, factor_name="test_momentum")

        assert isinstance(result, EvaluationResult)
        assert result.quality_gate is not None
        assert result.score is not None
        assert result.overfitting is not None
        assert result.rolling_monitor is not None

    def test_summary_non_empty(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        log_rets = rng.normal(0, 0.02, (150, 50))
        close = 100 * np.exp(np.cumsum(log_rets, axis=0))
        close = pd.DataFrame(close, index=dates, columns=symbols)

        fwd = close.pct_change().shift(-1).iloc[:-1]
        noise = rng.normal(0, 0.01, fwd.shape)
        factor = pd.DataFrame(2.0 * fwd.values + noise, index=fwd.index, columns=fwd.columns)

        evaluator = Evaluator()
        result = evaluator.evaluate(factor, close, factor_name="test")
        summary = result.summary()
        assert isinstance(summary, pd.DataFrame)
        assert not summary.empty
        assert "factor_name" in summary.columns
        assert "ic_mean" in summary.columns
        assert "grade" in summary.columns
        assert "total_score" in summary.columns

    def test_to_dict_contains_all_fields(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (150, 50)), axis=0))
        close = pd.DataFrame(close, index=dates, columns=symbols)

        fwd = close.pct_change().shift(-1).iloc[:-1]
        noise = rng.normal(0, 0.01, fwd.shape)
        factor = pd.DataFrame(2.0 * fwd.values + noise, index=fwd.index, columns=fwd.columns)

        evaluator = Evaluator()
        result = evaluator.evaluate(factor, close, factor_name="test")
        d = result.to_dict()
        assert "factor_name" in d
        assert "quality_gate" in d
        assert "score" in d
        assert "overfitting" in d
        assert "rolling_monitor" in d
        assert d["factor_name"] == "test"


class TestEvaluateBatch:
    """Evaluator.evaluate_batch() 多因子"""

    def test_batch_multiple_factors(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (150, 50)), axis=0))
        close = pd.DataFrame(close, index=dates, columns=symbols)
        fwd = close.pct_change().shift(-1).iloc[:-1]

        rng_a = np.random.default_rng(1)
        rng_b = np.random.default_rng(2)
        rng_c = np.random.default_rng(3)

        factors = {
            "momentum": pd.DataFrame(2.0 * fwd.values + rng_a.normal(0, 0.01, fwd.shape), index=fwd.index, columns=fwd.columns),
            "reversal": pd.DataFrame(-1.5 * fwd.values + rng_b.normal(0, 0.01, fwd.shape), index=fwd.index, columns=fwd.columns),
            "noise": pd.DataFrame(rng_c.normal(0, 1, fwd.shape), index=fwd.index, columns=fwd.columns),
        }

        evaluator = Evaluator()
        results = evaluator.evaluate_batch(factors, close)

        assert len(results) == 3
        for name in ["momentum", "reversal", "noise"]:
            assert name in results
            assert results[name].quality_gate is not None

    def test_batch_each_has_quality_gate(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (150, 50)), axis=0))
        close = pd.DataFrame(close, index=dates, columns=symbols)
        fwd = close.pct_change().shift(-1).iloc[:-1]

        f1 = pd.DataFrame(rng.normal(0, 1, fwd.shape), index=fwd.index, columns=fwd.columns)
        f2 = pd.DataFrame(rng.normal(0, 1, fwd.shape), index=fwd.index, columns=fwd.columns)
        f3 = pd.DataFrame(rng.normal(0, 1, fwd.shape), index=fwd.index, columns=fwd.columns)

        evaluator = Evaluator()
        results = evaluator.evaluate_batch(
            {"a": f1, "b": f2, "c": f3}, close
        )

        for name in ["a", "b", "c"]:
            assert results[name].quality_gate is not None


class TestQuickScore:
    """Evaluator.quick_score() 快速评分"""

    def test_quick_score_returns_all_fields(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (150, 50)), axis=0))
        close = pd.DataFrame(close, index=dates, columns=symbols)
        fwd = close.pct_change().shift(-1).iloc[:-1]
        factor = pd.DataFrame(2.0 * fwd.values + rng.normal(0, 0.01, fwd.shape), index=fwd.index, columns=fwd.columns)

        evaluator = Evaluator()
        score = evaluator.quick_score(factor, close, factor_name="momentum")

        expected_keys = ["factor_name", "ic_mean", "ic_ir", "spread_return", "annualized_spread", "total_score", "grade"]
        for key in expected_keys:
            assert key in score, f"Missing key: {key}"

        assert score["factor_name"] == "momentum"
        assert isinstance(score["total_score"], (int, float))
        assert isinstance(score["grade"], str)

    def test_quick_score_values_in_reasonable_range(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (150, 50)), axis=0))
        close = pd.DataFrame(close, index=dates, columns=symbols)
        fwd = close.pct_change().shift(-1).iloc[:-1]
        factor = pd.DataFrame(2.0 * fwd.values + rng.normal(0, 0.01, fwd.shape), index=fwd.index, columns=fwd.columns)

        evaluator = Evaluator()
        score = evaluator.quick_score(factor, close, factor_name="momentum")

        assert -1.0 <= score["ic_mean"] <= 1.0
        assert 0 <= score["total_score"] <= 100
        assert score["grade"] in ["S+", "A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D"]


class TestCreateTearSheet:
    """create_tear_sheet 生成图表"""

    def test_tear_sheet_returns_figure(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (150, 50)), axis=0))
        close = pd.DataFrame(close, index=dates, columns=symbols)
        fwd = close.pct_change().shift(-1).iloc[:-1]
        factor = pd.DataFrame(2.0 * fwd.values + rng.normal(0, 0.01, fwd.shape), index=fwd.index, columns=fwd.columns)

        evaluator = Evaluator()
        result = evaluator.evaluate(factor, close, factor_name="test")

        assert result.quality_gate is not None

        fig = create_tear_sheet(result.quality_gate)
        assert fig is not None

        import matplotlib.figure
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_tear_sheet_save_to_temp(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (150, 50)), axis=0))
        close = pd.DataFrame(close, index=dates, columns=symbols)
        fwd = close.pct_change().shift(-1).iloc[:-1]
        factor = pd.DataFrame(2.0 * fwd.values + rng.normal(0, 0.01, fwd.shape), index=fwd.index, columns=fwd.columns)

        evaluator = Evaluator()
        result = evaluator.evaluate(factor, close, factor_name="test")
        assert result.quality_gate is not None

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            path = tmp.name

        try:
            fig = create_tear_sheet(result.quality_gate, save_path=path)
            saved = Path(path)
            assert saved.exists()
            assert saved.stat().st_size > 0
        finally:
            Path(path).unlink(missing_ok=True)


class TestFactorScorerScoreBatch:
    """FactorScorer.score_batch 排序"""

    def test_score_batch_ranks_strong_first(self):
        dates = pd.date_range("2024-01-01", periods=150, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)

        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (150, 50)), axis=0))
        close = pd.DataFrame(close, index=dates, columns=symbols)
        fwd = close.pct_change().shift(-1).iloc[:-1]

        rng_s = np.random.default_rng(1)
        rng_w = np.random.default_rng(99)

        strong = pd.DataFrame(2.0 * fwd.values + rng_s.normal(0, 0.01, fwd.shape), index=fwd.index, columns=fwd.columns)
        weak = pd.DataFrame(rng_w.normal(0, 1, fwd.shape), index=fwd.index, columns=fwd.columns)

        fwd_dict = build_returns_panel(close, periods=[1, 5, 10, 20])

        qg = QualityGate(config={"min_periods": 10})

    def test_factor_computer_to_reporting_to_tear_sheet(self):
        """End-to-end: FactorComputer output → reporting.create_tear_sheet"""
        n, m = 100, 20
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        symbols = [f"S{i:04d}" for i in range(m)]
        close = pd.DataFrame(np.random.randn(n, m) + 100, index=dates, columns=symbols)
        factor = pd.DataFrame(np.random.randn(n, m), index=dates, columns=symbols)

        # Simulate FactorComputer output
        from collections import namedtuple

        FactorResult = namedtuple("FactorResult", ["df", "errors"])
        result = FactorResult(df=factor, errors=[])

        # Data prep
        panels = align_panels(factor, close)
        fwd_dict = build_returns_panel(close, periods=[1, 5, 10, 20])

        qg = QualityGate(config={"min_periods": 10})
        qg_strong = qg.validate_factor(strong, fwd_dict)
        qg_weak = qg.validate_factor(weak, fwd_dict)

        scorer = FactorScorer()
        df = scorer.score_batch({"strong": qg_strong, "weak": qg_weak}, period=5)

        assert "rank" in df.index.names or df.index.name == "rank"
        scores = df["total_score"].values
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
