"""新模块测试：覆盖所有新实现的模块。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ── 测试数据 ──────────────────────────────────────────────────────────────────


def _make_panel(n_dates: int = 5, n_stocks: int = 10) -> pd.DataFrame:
    """生成测试用日频面板数据。"""
    rows = []
    dates = pd.date_range("2025-01-02", periods=n_dates, freq="B")
    for d in dates:
        for i in range(n_stocks):
            rows.append(
                {
                    "trade_date": str(d.date()),
                    "instrument": f"S{i:03d}",
                    "close": 10.0 + i + np.random.randn() * 0.5,
                    "volume": 1000 * (i + 1),
                    "is_suspended": 1 if i == 0 and d == dates[1] else 0,
                    "is_st": 1 if i == 1 and d == dates[2] else 0,
                    "risk_flag": 0,
                    "future_return_1d": np.random.randn() * 0.02,
                    "feat_mom": np.random.randn(),
                    "feat_quality": np.random.randn(),
                    "circulating_market_cap": (i + 1) * 1e9,
                    "industry": ["tech", "fin", "med"][i % 3],
                }
            )
    df = pd.DataFrame(rows)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


# ── 换手率计算测试 ────────────────────────────────────────────────────────────


class TestTurnoverCalculation:
    def test_first_day_turnover_is_half(self):
        """首日建仓换手率 = 总权重 / 2。"""
        from analysis_v2.ml.v3.backtest.engine_daily import _compute_turnover

        weights = pd.DataFrame(
            {
                "trade_date": ["2025-01-02"] * 3,
                "instrument": ["A", "B", "C"],
                "weight": [0.4, 0.4, 0.2],
            }
        )
        turnover = _compute_turnover(weights)
        assert abs(turnover["2025-01-02"] - 0.5) < 1e-6

    def test_no_change_zero_turnover(self):
        """权重不变时换手率为 0。"""
        from analysis_v2.ml.v3.backtest.engine_daily import _compute_turnover

        weights = pd.DataFrame(
            {
                "trade_date": ["2025-01-02", "2025-01-02", "2025-01-03", "2025-01-03"],
                "instrument": ["A", "B", "A", "B"],
                "weight": [0.5, 0.5, 0.5, 0.5],
            }
        )
        turnover = _compute_turnover(weights)
        assert turnover["2025-01-03"] == 0.0

    def test_full_replacement_turnover_is_one(self):
        """完全换仓时换手率 = 1.0。"""
        from analysis_v2.ml.v3.backtest.engine_daily import _compute_turnover

        weights = pd.DataFrame(
            {
                "trade_date": ["2025-01-02", "2025-01-02", "2025-01-03", "2025-01-03"],
                "instrument": ["A", "B", "C", "D"],
                "weight": [0.5, 0.5, 0.5, 0.5],
            }
        )
        turnover = _compute_turnover(weights)
        assert abs(turnover["2025-01-03"] - 1.0) < 1e-6


# ── ML 模型推理测试 ───────────────────────────────────────────────────────────


class TestModelInference:
    def test_equal_weight_score_baseline(self):
        """等权打分基线：无模型时应返回有效打分。"""
        from analysis_v2.ml.v3.ml.model_inference import score_cross_section

        df = _make_panel(3, 8)
        result = score_cross_section(df, feature_cols=["feat_mom", "feat_quality"])
        assert "ml_score" in result.columns
        assert "score_rank" in result.columns
        assert result["ml_score"].notna().all()

    def test_score_rank_starts_at_one(self):
        """每个截面的最高排名应为 1。"""
        from analysis_v2.ml.v3.ml.model_inference import score_cross_section

        df = _make_panel(3, 8)
        result = score_cross_section(df, feature_cols=["feat_mom", "feat_quality"])
        min_rank_per_date = result.groupby("trade_date")["score_rank"].min()
        assert (min_rank_per_date == 1).all()

    def test_empty_feature_cols_raises(self):
        from analysis_v2.ml.v3.ml.model_inference import score_cross_section

        df = _make_panel(3, 5)
        with pytest.raises(ValueError):
            score_cross_section(df, feature_cols=[])


# ── 数据摄取测试 ──────────────────────────────────────────────────────────────


class TestDataIngest:
    def test_load_from_csv(self, tmp_path):
        """CSV 加载：列名映射正确。"""
        from analysis_v2.ml.v3.data.ingest_daily import load_from_csv

        df = pd.DataFrame(
            {
                "Unnamed: 0": ["S001", "S002"],
                "date": ["2025-01-02", "2025-01-03"],
                "pchg": [0.01, -0.02],
                "close": [10.0, 11.0],
            }
        )
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        result = load_from_csv(csv_path)
        assert "instrument" in result.columns
        assert "trade_date" in result.columns
        assert "pchg_proxy" in result.columns

    def test_ingest_daily_date_filter(self, tmp_path):
        """日期过滤功能。"""
        from analysis_v2.ml.v3.data.ingest_daily import ingest_daily

        df = pd.DataFrame(
            {
                "instrument": ["A"] * 5,
                "trade_date": pd.date_range("2025-01-01", periods=5),
                "close": range(5),
            }
        )
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        result = ingest_daily(csv_path, start_date="2025-01-03", end_date="2025-01-04")
        assert len(result) == 2


# ── 底表构建测试 ──────────────────────────────────────────────────────────────


class TestBuildBasePanel:
    def test_tradable_mask_filters_st(self):
        """ST 股票应被过滤。"""
        from analysis_v2.ml.v3.data.build_base_panel import build_tradable_mask

        df = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2025-01-02"] * 3),
                "instrument": ["A", "B", "C"],
                "is_st": [0, 1, 0],
            }
        )
        mask = build_tradable_mask(df, new_stock_cooldown_days=0)
        assert mask[df["instrument"] == "B"].values[0] == False  # noqa: E712
        assert mask.sum() == 2

    def test_future_returns_built_from_close(self):
        """从 close 构建未来收益。"""
        from analysis_v2.ml.v3.data.build_base_panel import build_future_returns

        df = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(
                    ["2025-01-02", "2025-01-03", "2025-01-06"]
                ),
                "instrument": ["A"] * 3,
                "close": [10.0, 11.0, 10.5],
            }
        )
        result = build_future_returns(df, horizons=[1])
        assert "future_return_1d" in result.columns
        assert abs(result.iloc[0]["future_return_1d"] - 0.1) < 1e-6


# ── 质量检查测试 ──────────────────────────────────────────────────────────────


class TestQualityChecks:
    def test_primary_key_uniqueness_pass(self):
        from analysis_v2.ml.v3.data.quality_checks import check_primary_key_uniqueness

        df = pd.DataFrame(
            {
                "trade_date": ["2025-01-02", "2025-01-02"],
                "instrument": ["A", "B"],
            }
        )
        passed, msg = check_primary_key_uniqueness(df)
        assert passed

    def test_primary_key_uniqueness_fail(self):
        from analysis_v2.ml.v3.data.quality_checks import check_primary_key_uniqueness

        df = pd.DataFrame(
            {
                "trade_date": ["2025-01-02", "2025-01-02"],
                "instrument": ["A", "A"],
            }
        )
        passed, msg = check_primary_key_uniqueness(df)
        assert not passed

    def test_run_quality_checks_returns_result(self):
        from analysis_v2.ml.v3.data.quality_checks import run_quality_checks

        df = _make_panel(3, 5)
        result = run_quality_checks(df)
        assert hasattr(result, "passed")
        assert hasattr(result, "checks")
        assert len(result.messages) > 0


# ── 因子后处理测试 ────────────────────────────────────────────────────────────


class TestFactorPostprocess:
    def test_winsorize_clips_outliers(self):
        from analysis_v2.ml.v3.factors.factor_postprocess import winsorize_cross_section

        df = pd.DataFrame(
            {
                "trade_date": ["2025-01-02"] * 5,
                "instrument": list("ABCDE"),
                "feat": [1.0, 2.0, 3.0, 4.0, 100.0],
            }
        )
        result = winsorize_cross_section(df, ["feat"])
        assert result["feat"].max() < 100.0

    def test_rank_standardize_range(self):
        from analysis_v2.ml.v3.factors.factor_postprocess import rank_standardize

        df = pd.DataFrame(
            {
                "trade_date": ["2025-01-02"] * 5,
                "instrument": list("ABCDE"),
                "feat": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        result = rank_standardize(df, ["feat"])
        assert result["feat"].between(-0.5, 0.5).all()

    def test_impute_fills_nan(self):
        from analysis_v2.ml.v3.factors.factor_postprocess import impute_cross_section

        df = pd.DataFrame(
            {
                "trade_date": ["2025-01-02"] * 4,
                "instrument": list("ABCD"),
                "feat": [1.0, np.nan, 3.0, np.nan],
            }
        )
        result = impute_cross_section(df, ["feat"])
        assert result["feat"].notna().all()


# ── 标签构建测试 ──────────────────────────────────────────────────────────────


class TestLabelBuilder:
    def test_build_labels_from_close(self):
        from analysis_v2.ml.v3.ml.label_builder import build_labels

        df = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(
                    ["2025-01-02", "2025-01-03", "2025-01-06"]
                ),
                "instrument": ["A"] * 3,
                "close": [10.0, 11.0, 10.5],
            }
        )
        result = build_labels(df, horizon=1)
        assert "label_1d" in result.columns
        assert abs(result.iloc[0]["label_1d"] - 0.1) < 1e-6

    def test_build_labels_rank_type(self):
        from analysis_v2.ml.v3.ml.label_builder import build_labels

        df = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2025-01-02"] * 4),
                "instrument": list("ABCD"),
                "future_return_1d": [0.01, 0.02, -0.01, 0.03],
            }
        )
        result = build_labels(df, horizon=1, label_type="rank")
        assert "label_1d" in result.columns
        assert result["label_1d"].between(-0.5, 0.5).all()


# ── 评估指标测试 ──────────────────────────────────────────────────────────────


class TestMetricsDaily:
    def test_sharpe_positive_returns(self):
        from analysis_v2.ml.v3.evaluation.metrics_daily import compute_sharpe

        returns = pd.Series([0.001] * 252)
        sharpe = compute_sharpe(returns)
        assert sharpe > 0

    def test_max_drawdown_negative(self):
        from analysis_v2.ml.v3.evaluation.metrics_daily import compute_max_drawdown

        returns = pd.Series([0.01, -0.05, 0.02, -0.03])
        mdd = compute_max_drawdown(returns)
        assert mdd < 0

    def test_compute_all_metrics_keys(self):
        from analysis_v2.ml.v3.evaluation.metrics_daily import compute_all_metrics

        returns = pd.Series(np.random.randn(100) * 0.01)
        metrics = compute_all_metrics(returns)
        for key in ("ann_return", "sharpe", "sortino", "max_drawdown", "win_rate"):
            assert key in metrics


# ── 调仓计划测试 ──────────────────────────────────────────────────────────────


class TestRebalance:
    def test_first_rebalance_all_buy(self):
        from analysis_v2.ml.v3.portfolio.rebalance import generate_rebalance_plan

        target = pd.DataFrame(
            {
                "trade_date": ["2025-01-02"] * 3,
                "instrument": ["A", "B", "C"],
                "weight": [0.4, 0.4, 0.2],
            }
        )
        plan = generate_rebalance_plan(target, current_weights=None)
        assert (plan["action"] == "buy").all()

    def test_turnover_cap_applied(self):
        from analysis_v2.ml.v3.portfolio.rebalance import generate_rebalance_plan

        target = pd.DataFrame(
            {
                "trade_date": ["2025-01-03"] * 3,
                "instrument": ["A", "B", "C"],
                "weight": [0.0, 0.5, 0.5],
            }
        )
        current = pd.DataFrame(
            {
                "instrument": ["A", "B", "C"],
                "weight": [0.5, 0.25, 0.25],
            }
        )
        plan = generate_rebalance_plan(target, current, turnover_cap=0.1)
        actual_turnover = plan["weight_change"].abs().sum() / 2
        assert actual_turnover <= 0.1 + 1e-6


# ── 完整回测 pipeline 测试 ────────────────────────────────────────────────────


class TestRunBacktestDaily:
    def test_run_backtest_daily_returns_all_keys(self):
        from analysis_v2.ml.v3.pipelines.run_backtest_daily import run_backtest_daily

        df = _make_panel(5, 10)
        result = run_backtest_daily(df, feature_cols=["feat_mom", "feat_quality"])
        for key in (
            "score",
            "rule",
            "weights",
            "performance",
            "rule_report",
            "evaluation_report",
        ):
            assert key in result

    def test_performance_has_net_return(self):
        from analysis_v2.ml.v3.pipelines.run_backtest_daily import run_backtest_daily

        df = _make_panel(5, 10)
        result = run_backtest_daily(df, feature_cols=["feat_mom", "feat_quality"])
        assert "net_return" in result["performance"].columns

    def test_rule_report_has_budget_info(self):
        from analysis_v2.ml.v3.pipelines.run_backtest_daily import run_backtest_daily

        df = _make_panel(5, 10)
        result = run_backtest_daily(df, feature_cols=["feat_mom", "feat_quality"])
        rr = result["rule_report"]
        assert "block_rate" in rr
        assert "over_budget" in rr
        assert "by_reason" in rr
