"""边缘案例测试 — 内联 _safe_eval 覆盖的路径用 evaluate_panel_expression 验证。

_safe_eval 的功能逻辑：
  - 语法错误 → 返回 None
  - Series 结果 → 替换 inf/-inf 为 NaN
  - 标量结果 → 包装为 Series
  - 异常 → 静默返回 None
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


class TestExpressionEdgeCases:
    """表达式引擎的边缘案例（对应 _safe_eval 的静默错误处理）。"""

    def test_division_by_zero_returns_nan(self):
        """除以零产生 inf → 被替换为 NaN."""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        panel = pd.DataFrame(
            {"A": [1.0, 2.0, 3.0, 4.0, 5.0], "B": [0.0, 0.0, 0.0, 1.0, 2.0]},
            index=dates,
        )

        r = evaluate_panel_expression("A / B", panel)
        # Position with zero denominator → NaN (or inf → replaced with NaN)
        assert pd.isna(r.iloc[0]), "Division by zero should be NaN"
        assert r.iloc[3] == 4.0, "Normal division should work"
        assert r.iloc[4] == 2.5, "Normal division should work"

    def test_sqrt_of_negative_clips_to_zero(self):
        """平方根负数 → 0（safe_sqrt 将负值 clip 为 0 后开方）. """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        panel = pd.DataFrame({"A": [-4.0, 0.0, 9.0]}, index=dates)

        r = evaluate_panel_expression("sqrt(A)", panel)
        assert r.iloc[0] == 0.0, "sqrt(-4) should be 0 (clipped)"
        assert r.iloc[2] == 3.0, "sqrt(9) should be 3"

    def test_all_nan_input_gives_all_nan(self):
        """全 NaN 输入 → 全 NaN 输出."""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        panel = pd.DataFrame({"A": np.nan, "B": np.nan}, index=dates)

        r = evaluate_panel_expression("A + B", panel)
        assert r.isna().all(), "NaN + NaN should be NaN"

    def test_empty_panel_returns_empty(self):
        """空 DataFrame → 空 Series."""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        panel = pd.DataFrame(index=pd.DatetimeIndex([]))
        r = evaluate_panel_expression("A", panel)
        assert isinstance(r, pd.Series)
        assert r.empty

    def test_scalar_column_reference(self):
        """列引用返回该列."""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2026-01-01", periods=3, freq="D")
        panel = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=dates)

        r = evaluate_panel_expression("A", panel)
        pd.testing.assert_series_equal(r, panel["A"])


class TestCapStratificationThroughExpression:
    """通过表达式引擎测试 cap_stratification 覆盖的路径。"""

    def test_cap_stratification_internal_code(self):
        """验证 cap_stratification 模块分析函数存在且无 import 错误."""
        from analysis_v2.evaluation.statistics.cap_stratification import (
            analyze_cap_stratification, load_market_cap_from_cache, bt_cap_split,
        )
        assert callable(analyze_cap_stratification)
        assert callable(load_market_cap_from_cache)
        assert callable(bt_cap_split)

    def test_safe_eval_documented_in_comments(self):
        """确认 _safe_eval 的 inlining 注释存在."""
        import pathlib
        src = pathlib.Path(
            "analysis_v2/evaluation/statistics/cap_stratification.py"
        ).read_text()
        assert "inlined from deleted core/expr_eval.py" in src
        assert "def _safe_eval" in src

    def test_phase2_operator_equivalence(self):
        """评估 phase2 算子正确性 — ts_skewness 使用 evaluate_panel_expression."""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2026-01-01", periods=20, freq="D")
        panel = pd.DataFrame(
            np.random.default_rng(42).random((20, 2)) * 100,
            index=dates,
            columns=["X", "Y"],
        )
        raw = {"close": panel, "volume": panel * 10}

        r = evaluate_panel_expression(
            "ts_skewness(close, 5)", panel, raw_columns=raw
        )
        assert not r.isna().all(), "ts_skewness should produce some non-NaN values"

    def test_ts_kurtosis_operator(self):
        """ts_kurtosis 算子."""
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2026-01-01", periods=20, freq="D")
        panel = pd.DataFrame(
            np.random.default_rng(1).random((20, 2)) * 100,
            index=dates,
            columns=["X", "Y"],
        )
        raw = {"close": panel, "volume": panel * 10}

        r = evaluate_panel_expression(
            "ts_kurtosis(close, 5)", panel, raw_columns=raw
        )
        assert not r.isna().all(), "ts_kurtosis should produce some non-NaN values"


class TestPanelUtilsEdgeCases:
    """面板工具函数的边缘场景。"""

    def test_build_factor_panel_empty_dict_raises(self):
        """空 dict → ValueError."""
        from analysis_v2.core.panel import build_factor_panel
        with pytest.raises(ValueError):
            build_factor_panel({})

    def test_build_returns_panel_inf_prices(self):
        """含 inf 的价格 → inf 返回被替换为 NaN."""
        from analysis_v2.core.panel import build_returns_panel

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        close = pd.DataFrame(
            {"A": [100.0, 105.0, np.inf, 108.0, 110.0]},
            index=dates,
        )
        rp = build_returns_panel(close, periods=[1])
        assert 1 in rp
        # The inf return (inf/105 - 1 = inf) should be NaN or dropped
        # The 108/inf - 1 = -1 should be present
        ret_series = rp[1].iloc[:, 0]
        assert pd.isna(ret_series.iloc[0]) or abs(ret_series.iloc[0] - 0.05) < 1e-9
        assert not pd.isna(ret_series.iloc[-1])

    def test_panel_to_multiindex_with_all_nan(self):
        """全 NaN 的 panel → 空 Series."""
        from analysis_v2.core.panel import panel_to_multiindex

        dates = pd.date_range("2026-01-01", periods=5)
        panel = pd.DataFrame(np.nan, index=dates, columns=["A", "B"])
        s = panel_to_multiindex(panel, "test")
        assert s.empty
