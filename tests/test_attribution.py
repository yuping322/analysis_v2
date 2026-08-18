"""Tests for attribution module."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.attribution.judgment_log import JudgmentLog, JudgmentRecord
from analysis_v2.attribution.matrix import AttributionMatrix
from analysis_v2.attribution.decomposition import ReturnDecomposer
from analysis_v2.attribution.reporting import generate_attribution_report


@pytest.fixture
def tmp_db_path() -> str:
    return str(Path(tempfile.mkdtemp()) / "test_judgment.duckdb")


@pytest.fixture
def mock_market_data(tmp_path) -> str:
    """合成行情 parquet，覆盖 sample_judgments 的 symbol + 120 天窗口。

    真实回填代码路径需要 market_data_glob；不再有模拟兜底（见
    attribution/judgment_log.py 中已删除的随机数分支），测试改为注入
    这份合成行情来驱动真实计算路径。
    """
    dates = pd.date_range("2024-01-01", periods=200, freq="D")
    rows = []
    for sym, drift in [("000001.sz", 0.001), ("000002.sz", -0.001)]:
        price = 10.0
        for d in dates:
            price *= 1.0 + drift
            rows.append({"symbol": sym, "date": d.strftime("%Y-%m-%d"), "close": price})
    df = pd.DataFrame(rows)
    df.to_parquet(tmp_path / "stock_daily.parquet", index=False)
    return str(tmp_path / "*.parquet")


@pytest.fixture
def sample_judgments() -> list[JudgmentRecord]:
    return [
        JudgmentRecord(
            run_id="test_run_1",
            date="2024-01-15",
            symbol="000001.XSHE",
            theme="AI_基础设施",
            exposure="long",
            confidence=0.7,
            confirmation_score=0.6,
            action="buy",
        ),
        JudgmentRecord(
            run_id="test_run_1",
            date="2024-01-16",
            symbol="000002.XSHE",
            theme="电力瓶颈",
            exposure="short",
            confidence=0.3,
            confirmation_score=0.2,
            action="sell",
        ),
    ]


class TestJudgmentLog:
    def test_crud(self, tmp_db_path, sample_judgments):
        with JudgmentLog(tmp_db_path) as log:
            ids = log.record(sample_judgments)
            assert len(ids) >= 1

            df = log.get_by_date("2024-01-15")
            assert not df.empty
            assert "AI_基础设施" in df["theme"].values

            symbol_df = log.get_by_symbol("000001.XSHE")
            assert len(symbol_df) >= 1

    def test_dedup(self, tmp_db_path, sample_judgments):
        with JudgmentLog(tmp_db_path) as log:
            ids1 = log.record(sample_judgments)
            ids2 = log.record(sample_judgments)
            assert len(ids2) == 0

    def test_query_by_theme(self, tmp_db_path, sample_judgments):
        with JudgmentLog(tmp_db_path) as log:
            log.record(sample_judgments)
            df = log.get_by_theme("AI_基础设施")
            assert len(df) >= 1

    def test_mark_exit(self, tmp_db_path, sample_judgments):
        with JudgmentLog(tmp_db_path) as log:
            ids = log.record(sample_judgments)
            if ids:
                log.mark_exit(ids[0], "stop_loss")

    def test_compute_outcomes(self, tmp_db_path, sample_judgments, mock_market_data):
        with JudgmentLog(tmp_db_path) as log:
            ids = log.record(sample_judgments)
            assert len(ids) >= 1

            # 计算多个 horizon 的事后验证（注入合成行情，走真实计算路径）
            outcomes = log.compute_outcomes(
                horizon_days=[20, 60, 120], market_data_glob=mock_market_data
            )
            assert isinstance(outcomes, pd.DataFrame)
            assert not outcomes.empty

            # 验证列存在
            expected_cols = {
                "judgment_id",
                "horizon_days",
                "forward_return",
                "benchmark_return",
                "excess_return",
                "max_drawdown",
                "confirmed",
            }
            assert expected_cols.issubset(outcomes.columns)

            # 每个 judgment 对应 3 个 horizon
            assert len(outcomes) == len(ids) * 3

            # 空 judgment_ids 返回空 DataFrame
            empty = log.compute_outcomes(
                judgment_ids=[-1], market_data_glob=mock_market_data
            )
            assert empty.empty

    def test_compute_outcomes_no_market_data_leaves_unfilled(
        self, tmp_db_path, sample_judgments
    ):
        """无 market_data_glob 时不得写入模拟/随机 outcome，应保持未回填。"""
        with JudgmentLog(tmp_db_path) as log:
            log.record(sample_judgments)
            outcomes = log.compute_outcomes(horizon_days=[20])
            assert outcomes.empty


class TestAttributionMatrix:
    def test_build_empty(self, tmp_db_path):
        result = AttributionMatrix(tmp_db_path).build(horizon=60)
        assert result["n_judgments"] == 0

    def test_classify_failure(self):
        judgment = {
            "confidence": 0.2,
            "confirmation_score": 0.1,
            "causal_chain": "",
            "action": "buy",
        }
        outcome = {
            "forward_return": -0.05,
            "excess_return": -0.03,
            "max_drawdown": 0.05,
        }
        ftype = AttributionMatrix.classify_failure(judgment, outcome)
        assert ftype in (
            "LLM_判断错误",
            "因果链断裂",
            "未知",
            "确认信号假阳性",
            "时序太早",
            "宏观冲击",
        )

    def test_classify_macro_shock(self):
        judgment = {
            "confidence": 0.8,
            "confirmation_score": 0.9,
            "causal_chain": "",
            "action": "buy",
        }
        outcome = {
            "forward_return": -0.15,
            "excess_return": -0.12,
            "max_drawdown": 0.20,
        }
        ftype = AttributionMatrix.classify_failure(judgment, outcome)
        assert ftype == "宏观冲击"


class TestReturnDecomposer:
    def test_decompose(self):
        n = 100
        np.random.seed(42)
        port = pd.Series(np.random.randn(n) * 0.02, name="portfolio")
        bench = pd.Series(np.random.randn(n) * 0.015, name="benchmark")
        result = ReturnDecomposer().decompose(port, bench)
        assert "total_return" in result
        assert "beta_return" in result
        assert "structure_alpha" in result
        assert "residual" in result
        assert result["n_dates"] == n

    def test_insufficient_data(self):
        port = pd.Series([0.01] * 3)
        bench = pd.Series([0.005] * 3)
        result = ReturnDecomposer().decompose(port, bench)
        assert result["n_dates"] == 3


class TestAttributionReport:
    def test_report_generation(self, tmp_db_path, sample_judgments, mock_market_data):
        with JudgmentLog(tmp_db_path) as log:
            log.record(sample_judgments)
            log.compute_outcomes(horizon_days=[60], market_data_glob=mock_market_data)

        report_path = generate_attribution_report(
            log=JudgmentLog(tmp_db_path),
            output_dir=tempfile.mkdtemp(),
        )
        assert Path(report_path).exists()
        content = Path(report_path).read_text()
        assert "主题验证" in content
