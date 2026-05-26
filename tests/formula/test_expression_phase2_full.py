"""Phase 2+ 全量算子测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.expression.evaluator import (
    build_context,
    evaluate_panel_expression,
)
from analysis_v2.factors.expression.functions import EXPRESSION_FUNCS
from analysis_v2.factors.expression.compute import compute_formula
from analysis_v2.factors.expression.phase2_ops import PHASE2_FUNCS


PHASE2_UPPER = [
    "TS_SKEWNESS",
    "TS_KURTOSIS",
    "TS_IR",
    "TS_BACKFILL",
    "TS_REGRESSION",
    "NORMALIZE",
    "QUANTILE",
    "PASTEURIZE",
    "BUCKET",
    "DAYS_FROM_LAST_CHANGE",
    "LAST_DIFF_VALUE",
    "HUMPDECAY",
    "VECTOR_NEUT",
    "GROUP_NEUTRALIZE",
    "GROUP_MEAN",
    "INDNEUTRALIZE",
    "VEC_AVG",
    "VEC_SUM",
]


@pytest.fixture
def ohlcv():
    dates = pd.date_range("2026-01-01", periods=80, freq="D")
    n = len(dates)
    return pd.DataFrame(
        {
            "open": 100 + np.arange(n) * 0.1,
            "high": 105 + np.arange(n) * 0.1,
            "low": 95 + np.arange(n) * 0.1,
            "close": 100 + np.arange(n) * 0.2,
            "volume": 1_000_000 + np.arange(n) * 1000,
        },
        index=dates,
    )


class TestPhase2Registry:
    @pytest.mark.parametrize("name", PHASE2_UPPER)
    def test_in_expression_funcs(self, name: str) -> None:
        assert name in EXPRESSION_FUNCS

    def test_phase2_funcs_merged(self) -> None:
        for k in PHASE2_FUNCS:
            assert EXPRESSION_FUNCS[k] is PHASE2_FUNCS[k]


class TestPhase2SingleStock:
    def test_ts_regression_residual(self, ohlcv: pd.DataFrame) -> None:
        from analysis_v2.factors.expression.phase2_ops import ts_regression

        y = ohlcv["close"]
        x = ohlcv["volume"]
        r = ts_regression(y, x, 20, 0, 0)
        assert not r.iloc[-10:].isna().all()

    def test_ts_skewness(self, ohlcv: pd.DataFrame) -> None:
        r = compute_formula("TS_SKEWNESS(CLOSE, 10)", ohlcv)
        assert r is not None and len(r) == len(ohlcv)

    def test_normalize(self, ohlcv: pd.DataFrame) -> None:
        from analysis_v2.factors.expression.phase2_ops import normalize

        s = ohlcv["close"]
        n = normalize(s)
        assert abs(n.abs().sum() - 1.0) < 1e-6

    def test_vec_avg(self, ohlcv: pd.DataFrame) -> None:
        from analysis_v2.factors.expression.phase2_ops import vec_avg

        m = vec_avg(ohlcv["close"], ohlcv["open"])
        expected = (ohlcv["close"] + ohlcv["open"]) / 2
        pd.testing.assert_series_equal(m, expected, check_names=False)

    def test_group_rank_with_labels(self, ohlcv: pd.DataFrame) -> None:
        from analysis_v2.factors.expression.functions import group_rank

        labels = pd.Series(["A", "A", "B", "B", "A"] * (len(ohlcv) // 5 + 1))[: len(ohlcv)]
        labels.index = ohlcv.index
        r = group_rank(ohlcv["close"], labels)
        assert r.notna().any()

    def test_vector_neut(self, ohlcv: pd.DataFrame) -> None:
        from analysis_v2.factors.expression.phase2_ops import vector_neut

        y = ohlcv["close"]
        x = ohlcv["volume"]
        v = vector_neut(y, x)
        assert len(v) == len(y)


class TestPhase2Panel:
    @staticmethod
    def _raw(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
        codes = np.array(["A", "B", "C"])
        industry = pd.DataFrame(
            {
                col: codes[i % len(codes)]
                for i, col in enumerate(panel.columns)
            },
            index=panel.index,
        )
        return {
            "close": panel,
            "open": panel * 0.99,
            "volume": panel * 1000,
            "industry": industry,
        }

    def test_panel_normalize(self) -> None:
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        panel = pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]],
            index=dates,
            columns=["S1", "S2"],
        )
        r = evaluate_panel_expression(
            "normalize(close)", panel, raw_columns=self._raw(panel)
        )
        assert not r.isna().all()

    def test_panel_group_rank(self) -> None:
        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        panel = pd.DataFrame(
            [[1.0, 3.0], [2.0, 1.0], [3.0, 2.0]], index=dates, columns=["A", "B"]
        )
        raw = self._raw(panel)
        r = evaluate_panel_expression(
            "group_rank(close, industry)", panel, raw_columns=raw
        )
        assert not r.isna().all()

    def test_panel_trade_when(self) -> None:
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        panel = pd.DataFrame(np.arange(10, dtype=float).reshape(5, 2), index=dates)
        raw = self._raw(panel)
        r = evaluate_panel_expression(
            "trade_when(close > 5, close, 0)", panel, raw_columns=raw
        )
        assert not r.isna().all()

    def test_panel_ts_regression(self) -> None:
        dates = pd.date_range("2026-01-01", periods=30, freq="D")
        panel = pd.DataFrame(
            np.random.default_rng(1).random((30, 3)) * 10 + 50,
            index=dates,
            columns=["X", "Y", "Z"],
        )
        raw = self._raw(panel)
        r = evaluate_panel_expression(
            "ts_regression(close, volume, 10, 0, 1)",
            panel,
            raw_columns=raw,
        )
        assert not r.isna().all()


class TestExprEvalBridge:
    def test_safe_eval_phase2(self) -> None:
        from analysis_v2.core.expr_eval import safe_eval

        dates = pd.date_range("2026-01-01", periods=20, freq="D")
        panel = pd.DataFrame(
            np.arange(40, dtype=float).reshape(20, 2),
            index=dates,
            columns=["A", "B"],
        )
        raw = {"close": panel, "volume": panel * 10}
        r = safe_eval("ts_skewness(close, 5)", panel, raw_columns=raw)
        assert r is not None
        assert not r.isna().all()
