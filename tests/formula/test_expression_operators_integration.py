"""
表达式引擎 QuantGPT 算子集成 — 完整测试套件。

覆盖：注册表、词法、单票函数、MyLanguage 公式、Python 表达式、
ExpressionFactor、Panel 模式、别名等价、特殊变量。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.expression.compute import compute_formula
from analysis_v2.factors.expression.evaluator import (
    build_context,
    evaluate_expression,
    evaluate_panel_expression,
    is_safe,
)
from analysis_v2.factors.expression.functions import EXPRESSION_FUNCS
from analysis_v2.factors.expression.lexer import FUNCTIONS, tokenize
from analysis_v2.factors.expression.compiler import validate_formula

# ── 设计文档 4.x 节新增算子（MyLanguage 大写名） ──

GROUP_OPERATOR_NAMES_UPPER = ["GROUP_RANK", "GROUP_ZSCORE"]

NEW_OPERATOR_NAMES_UPPER = [
    # 元素
    "SIGN",
    "EXP",
    "TANH",
    "SIGMOID",
    "SCALE",
    # 时序
    "TS_SHIFT",
    "TS_DELTA",
    "DECAY_LINEAR",
    "TS_PRODUCT",
    "PRODUCT",
    "TS_AV_DIFF",
    "TS_ZSCORE",
    "TS_ARGMAX",
    "TS_ARGMIN",
    "TS_CORR",
    "TS_COV",
    # 二元
    "SIGN_POWER",
    "CLIP",
    "WHERE",
    # 截面
    "RANK",
    "ZSCORE",
    # 特殊
    "TRADE_WHEN",
    "BOLL_UPPER",
    "BOLL_LOWER",
    "BOLL_MID",
    "ADV",
]

# MyLanguage 可编译公式（单参数/双参数）
NEW_OPERATOR_FORMULAS: list[tuple[str, str]] = [
    ("SIGN(CLOSE)", "sign"),
    ("EXP(CLOSE)", "exp"),
    ("TANH(CLOSE)", "tanh"),
    ("SIGMOID(CLOSE)", "sigmoid"),
    ("SCALE(CLOSE)", "scale"),
    ("TS_SHIFT(CLOSE, 1)", "ts_shift"),
    ("TS_DELTA(CLOSE, 1)", "ts_delta"),
    ("DECAY_LINEAR(CLOSE, 5)", "decay_linear"),
    ("TS_PRODUCT(CLOSE, 3)", "ts_product"),
    ("TS_AV_DIFF(CLOSE, 5)", "ts_av_diff"),
    ("TS_ZSCORE(CLOSE, 5)", "ts_zscore"),
    ("TS_ARGMAX(CLOSE, 5)", "ts_argmax"),
    ("TS_ARGMIN(CLOSE, 5)", "ts_argmin"),
    ("TS_CORR(CLOSE, VOLUME, 10)", "ts_corr"),
    ("TS_COV(CLOSE, VOLUME, 10)", "ts_cov"),
    ("SIGN_POWER(CLOSE, 0.5)", "sign_power"),
    ("CLIP(CLOSE, 90, 120)", "clip"),
    ("WHERE(CLOSE > OPEN, CLOSE, OPEN)", "where"),
    ("RANK(CLOSE)", "rank"),
    ("ZSCORE(CLOSE)", "zscore"),
    ("BOLL_UPPER(CLOSE, 10)", "boll_upper"),
    ("BOLL_LOWER(CLOSE, 10)", "boll_lower"),
    ("BOLL_MID(CLOSE, 10)", "boll_mid"),
    ("ADV(VOLUME, 5)", "adv"),
    ("TRADE_WHEN(CLOSE > OPEN, CLOSE, 0)", "trade_when"),
]

PANEL_EXTRA_EXPRESSIONS = [
    "ts_product(close, 3)",
    "ts_av_diff(close, 5)",
    "adv(volume, 5)",
    "where(close > open, close, open)",
    "ts_corr(close, volume, 10)",
    "ts_cov(close, volume, 10)",
]

PANEL_SAFE_EXPRESSIONS = [
    "rank(close)",
    "zscore(close)",
    "decay_linear(close, 5)",
    "ts_zscore(close, 5)",
    "ts_delta(close, 1)",
    "ts_shift(close, 2)",
    "sign(close)",
    "exp(close)",
    "scale(close)",
    "sign_power(close, 0.5)",
    "clip(close, 40, 60)",
    "boll_upper(close, 5)",
    "boll_lower(close, 5)",
    "boll_mid(close, 5)",
    *PANEL_EXTRA_EXPRESSIONS,
]


class TestOperatorRegistry:
    """注册表与词法一致性。"""

    @pytest.mark.parametrize("name", NEW_OPERATOR_NAMES_UPPER)
    def test_registered_in_expression_funcs(self, name: str) -> None:
        assert name in EXPRESSION_FUNCS, f"{name} missing from EXPRESSION_FUNCS"

    @pytest.mark.parametrize("name", NEW_OPERATOR_NAMES_UPPER)
    def test_registered_in_lexer_functions(self, name: str) -> None:
        assert name in FUNCTIONS, f"{name} missing from lexer FUNCTIONS"

    def test_expression_funcs_count_at_least_design_target(self) -> None:
        assert len(EXPRESSION_FUNCS) >= 90

    @pytest.mark.parametrize("name", NEW_OPERATOR_NAMES_UPPER)
    def test_lexer_tokenizes_as_func(self, name: str) -> None:
        tokens = tokenize(f"{name}(CLOSE)")
        func_tokens = [v for k, v in tokens if k == "FUNC"]
        assert name in func_tokens


class TestElementwiseOperators:
    """元素级算子单元 + 公式。"""

    def test_sign_values(self) -> None:
        from analysis_v2.factors.expression.functions import sign

        s = pd.Series([-2, -1, 0, 1, 2], dtype=float)
        expected = pd.Series([-1, -1, 0, 1, 1], dtype=float)
        pd.testing.assert_series_equal(sign(s), expected)

    def test_exp_clips_large_input(self) -> None:
        from analysis_v2.factors.expression.functions import exp

        s = pd.Series([0.0, 600.0], dtype=float)
        out = exp(s)
        assert np.isfinite(out.iloc[1])

    def test_tanh_bounded(self) -> None:
        from analysis_v2.factors.expression.functions import tanh

        s = pd.Series([-100.0, 0.0, 100.0])
        out = tanh(s)
        assert out.between(-1, 1).all()

    def test_sigmoid_range(self) -> None:
        from analysis_v2.factors.expression.functions import sigmoid

        s = pd.Series([-10.0, 0.0, 10.0])
        out = sigmoid(s)
        assert out.between(0, 1).all()

    def test_scale_min_max(self) -> None:
        from analysis_v2.factors.expression.functions import scale

        s = pd.Series([10.0, 20.0, 30.0])
        out = scale(s)
        assert out.min() >= 0.0
        assert out.max() <= 1.0 + 1e-9
        assert abs(out.iloc[0]) < 1e-9
        assert abs(out.iloc[-1] - 1.0) < 1e-9

    @pytest.mark.parametrize("formula,_label", NEW_OPERATOR_FORMULAS[:5])
    def test_elementwise_formulas_compute(
        self, single_stock_ohlcv: pd.DataFrame, formula: str, _label: str
    ) -> None:
        result = compute_formula(formula, single_stock_ohlcv)
        assert result is not None
        assert len(result) == len(single_stock_ohlcv)


class TestTimeSeriesOperators:
    """时序算子。"""

    def test_decay_linear_weights(self) -> None:
        from analysis_v2.factors.expression.functions import decay_linear

        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        out = decay_linear(s, 5)
        # 窗口 [1,2,3,4,5]，权重 [1,2,3,4,5] → sum(w*x)/sum(w)
        expected = (1 * 1 + 2 * 2 + 3 * 3 + 4 * 4 + 5 * 5) / 15.0
        assert abs(out.iloc[-1] - expected) < 1e-9

    def test_ts_zscore_last_window_standardized(self) -> None:
        from analysis_v2.factors.expression.functions import ts_zscore

        s = pd.Series(np.linspace(1, 50, 50))
        z = ts_zscore(s, 10)
        # 末窗口内 z-score 相对滚动均值偏离，末值应显著为正
        assert z.iloc[-1] > 1.0
        assert not z.iloc[-10:].isna().any()

    def test_ts_product(self) -> None:
        from analysis_v2.factors.expression.functions import ts_product

        s = pd.Series([2.0, 2.0, 2.0, 2.0, 2.0])
        out = ts_product(s, 3)
        assert out.iloc[-1] == 8.0

    def test_ts_av_diff_last_value(self) -> None:
        from analysis_v2.factors.expression.functions import ts_av_diff

        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        out = ts_av_diff(s, 5)
        # 50 - mean([10,20,30,40,50]) = 20
        assert abs(out.iloc[-1] - 20.0) < 1e-9

    def test_ts_argmax_argmin(self) -> None:
        from analysis_v2.factors.expression.functions import ts_argmax, ts_argmin

        s = pd.Series([3.0, 1.0, 4.0, 2.0, 5.0])
        assert ts_argmax(s, 3).iloc[-1] == 2.0  # 窗口 [4,2,5] → argmax=2
        assert ts_argmin(s, 3).iloc[-1] == 1.0  # 窗口 [4,2,5] → argmin=1

    def test_ts_corr_perfect(self) -> None:
        from analysis_v2.factors.expression.functions import ts_corr

        s = pd.Series(range(20), dtype=float)
        out = ts_corr(s, s, 5)
        assert abs(out.iloc[-1] - 1.0) < 1e-9

    def test_ts_cov(self) -> None:
        from analysis_v2.factors.expression.functions import ts_cov

        s1 = pd.Series(range(20), dtype=float)
        s2 = pd.Series(range(20, 40), dtype=float)
        out = ts_cov(s1, s2, 5)
        assert not out.iloc[-3:].isna().all()

    @pytest.mark.parametrize(
        "formula,_label",
        [
            x
            for x in NEW_OPERATOR_FORMULAS
            if x[1].startswith("ts_") or x[1] in ("decay_linear", "product")
        ],
    )
    def test_ts_formulas_compute(
        self, single_stock_ohlcv: pd.DataFrame, formula: str, _label: str
    ) -> None:
        result = compute_formula(formula, single_stock_ohlcv)
        assert result is not None
        assert len(result) == len(single_stock_ohlcv)
        assert not result.iloc[-1:].isna().all()


class TestBinaryAndConditionalOperators:
    """二元 / 条件算子。"""

    def test_sign_power_negative_sqrt(self) -> None:
        from analysis_v2.factors.expression.functions import sign_power

        s = pd.Series([-4.0, 4.0])
        out = sign_power(s, 0.5)
        assert out.iloc[0] == -2.0
        assert out.iloc[1] == 2.0

    def test_clip(self) -> None:
        from analysis_v2.factors.expression.functions import clip

        s = pd.Series([0.0, 50.0, 100.0])
        out = clip(s, 10.0, 90.0)
        pd.testing.assert_series_equal(
            out, pd.Series([10.0, 50.0, 90.0]), check_names=False
        )

    def test_where_boolean_branch(self, single_stock_ohlcv: pd.DataFrame) -> None:
        from analysis_v2.factors.expression.functions import where

        cond = single_stock_ohlcv["close"] > single_stock_ohlcv["open"]
        w = where(cond, single_stock_ohlcv["close"], single_stock_ohlcv["open"])
        assert (w[cond] == single_stock_ohlcv["close"][cond]).all()
        assert (w[~cond] == single_stock_ohlcv["open"][~cond]).all()

    def test_power_matches_pow(self) -> None:
        from analysis_v2.factors.expression.functions import POW, power

        s = pd.Series([2.0, 3.0, 4.0])
        pd.testing.assert_series_equal(power(s, 2), POW(s, 2))


class TestCrossSectionalSingleStock:
    """单票模式截面算子（时间序列内排名）。"""

    def test_rank_percentile(self) -> None:
        from analysis_v2.factors.expression.functions import rank

        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        r = rank(s)
        assert r.iloc[-1] == 1.0
        assert r.iloc[0] == 0.2

    def test_zscore_standardized(self) -> None:
        from analysis_v2.factors.expression.functions import zscore

        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        z = zscore(s)
        assert abs(z.mean()) < 1e-9
        assert abs(z.std() - 1.0) < 1e-6


class TestSpecialOperators:
    """trade_when / Bollinger / adv。"""

    def test_trade_when_stateful(self) -> None:
        from analysis_v2.factors.expression.functions import trade_when

        cond = pd.Series([True, False, True, False, False])
        alpha = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = trade_when(cond, alpha, 0.0)
        expected = pd.Series([1.0, 1.0, 3.0, 3.0, 3.0])
        pd.testing.assert_series_equal(result, expected)

    def test_boll_ordering(self) -> None:
        from analysis_v2.factors.expression.functions import (
            boll_lower,
            boll_mid,
            boll_upper,
        )

        s = pd.Series(np.linspace(100, 120, 40))
        upper = boll_upper(s, 10)
        mid = boll_mid(s, 10)
        lower = boll_lower(s, 10)
        idx = -1
        assert lower.iloc[idx] <= mid.iloc[idx] <= upper.iloc[idx]

    def test_adv_equals_rolling_mean(self) -> None:
        from analysis_v2.factors.expression.functions import adv

        s = pd.Series(range(30), dtype=float)
        out = adv(s, 5)
        expected = s.rolling(5, min_periods=1).mean()
        pd.testing.assert_series_equal(out, expected)

    def test_trade_when_formula(self, single_stock_ohlcv: pd.DataFrame) -> None:
        result = compute_formula(
            "TRADE_WHEN(CLOSE > OPEN, CLOSE, 0)", single_stock_ohlcv
        )
        assert result is not None
        assert len(result) == len(single_stock_ohlcv)


class TestOperatorAliases:
    """别名等价性。"""

    def test_ts_shift_equals_ref(self, single_stock_ohlcv: pd.DataFrame) -> None:
        ref = compute_formula("REF(CLOSE, 3)", single_stock_ohlcv)
        shift = compute_formula("TS_SHIFT(CLOSE, 3)", single_stock_ohlcv)
        pd.testing.assert_series_equal(ref, shift)

    def test_ts_delta_formula(self, single_stock_ohlcv: pd.DataFrame) -> None:
        delta = compute_formula("TS_DELTA(CLOSE, 1)", single_stock_ohlcv)
        manual = single_stock_ohlcv["close"] - single_stock_ohlcv["close"].shift(1)
        pd.testing.assert_series_equal(delta, manual, check_names=False)


class TestSpecialContextVariables:
    """build_context 注入变量。"""

    def test_vwap_from_amount_volume(self, single_stock_ohlcv: pd.DataFrame) -> None:
        ctx = build_context(single_stock_ohlcv)
        expected = single_stock_ohlcv["amount"] / single_stock_ohlcv["volume"]
        pd.testing.assert_series_equal(ctx["vwap"], expected, check_names=False)

    def test_vwap_fallback_to_close(self) -> None:
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        df = pd.DataFrame(
            {
                "open": [1.0] * 5,
                "high": [1.0] * 5,
                "low": [1.0] * 5,
                "close": [10.0, 20.0, 30.0, 40.0, 50.0],
                "volume": [100.0] * 5,
            },
            index=dates,
        )
        ctx = build_context(df)
        pd.testing.assert_series_equal(ctx["vwap"], df["close"], check_names=False)

    def test_returns_pct_change(self, single_stock_ohlcv: pd.DataFrame) -> None:
        ctx = build_context(single_stock_ohlcv)
        expected = single_stock_ohlcv["close"].pct_change()
        pd.testing.assert_series_equal(ctx["returns"], expected, check_names=False)

    def test_cap_from_market_cap(
        self, single_stock_ohlcv_extended: pd.DataFrame
    ) -> None:
        ctx = build_context(single_stock_ohlcv_extended)
        pd.testing.assert_series_equal(
            ctx["cap"], single_stock_ohlcv_extended["market_cap"], check_names=False
        )

    def test_calendar_fields(self, single_stock_ohlcv: pd.DataFrame) -> None:
        ctx = build_context(single_stock_ohlcv)
        assert ctx["day"].iloc[0] == single_stock_ohlcv.index[0].day
        assert ctx["weekday"].iloc[0] == single_stock_ohlcv.index[0].weekday()
        assert ctx["month"].iloc[0] == single_stock_ohlcv.index[0].month

    def test_returns_via_python_expression(
        self, single_stock_ohlcv: pd.DataFrame
    ) -> None:
        result = evaluate_expression("returns", single_stock_ohlcv)
        expected = single_stock_ohlcv["close"].pct_change()
        pd.testing.assert_series_equal(result, expected, check_names=False)


class TestPythonExpressionEvaluation:
    """evaluate_expression Python 语法。"""

    @pytest.mark.parametrize(
        "expr",
        [
            "sign(close)",
            "decay_linear(close, 5)",
            "ts_zscore(volume, 10)",
            "rank(close)",
            "sign_power(close - ts_mean(close, 5), 0.5)",
            "clip(close, 90, 130)",
            "where(close > open, close, open)",
            "adv(volume, 5)",
        ],
    )
    def test_python_exprs(self, single_stock_ohlcv: pd.DataFrame, expr: str) -> None:
        result = evaluate_expression(expr, single_stock_ohlcv)
        assert isinstance(result, pd.Series)
        assert len(result) == len(single_stock_ohlcv)

    def test_vwap_expression(self, single_stock_ohlcv: pd.DataFrame) -> None:
        result = evaluate_expression("vwap / close", single_stock_ohlcv)
        assert not result.dropna().empty


class TestMyLanguageAllNewFormulas:
    """全部新算子 MyLanguage 公式可编译且可计算。"""

    @pytest.mark.parametrize("formula,label", NEW_OPERATOR_FORMULAS)
    def test_formula_validates(self, formula: str, label: str) -> None:
        valid, errors, _warnings = validate_formula(formula)
        assert valid, f"{label} validation failed: {errors}"

    @pytest.mark.parametrize("formula,label", NEW_OPERATOR_FORMULAS)
    def test_formula_computes(
        self, single_stock_ohlcv: pd.DataFrame, formula: str, label: str
    ) -> None:
        result = compute_formula(formula, single_stock_ohlcv)
        assert result is not None, f"{label} returned None"
        assert len(result) == len(single_stock_ohlcv)


class TestExpressionFactorIntegration:
    """ExpressionFactor 端到端。"""

    @pytest.mark.parametrize(
        "expression",
        [
            "decay_linear(close, 5)",
            "ts_zscore(close, 10)",
            "sign_power(close, 0.5)",
            "trade_when(close > open, close, 0)",
            "rank(close)",
            "returns",
            "vwap",
        ],
    )
    def test_expression_factor_compute(
        self, single_stock_ohlcv: pd.DataFrame, expression: str
    ) -> None:
        from analysis_v2.factors.base import ExpressionFactor

        factor = ExpressionFactor(name=f"test_{expression[:12]}", expression=expression)
        result = factor._evaluate_expression(single_stock_ohlcv)
        assert result is not None
        assert len(result) == len(single_stock_ohlcv)


class TestPanelOperators:
    """Panel 模式（截面 + 时序）。"""

    @staticmethod
    def _eval_panel(expr: str, panel: pd.DataFrame) -> pd.Series:
        raw = {
            "close": panel,
            "open": panel * 0.99,
            "high": panel * 1.01,
            "low": panel * 0.98,
            "volume": panel * 1000.0,
        }
        return evaluate_panel_expression(expr, panel, raw_columns=raw)

    @pytest.mark.parametrize("expr", PANEL_SAFE_EXPRESSIONS)
    def test_panel_exprs_not_all_nan(
        self, close_panel: pd.DataFrame, expr: str
    ) -> None:
        assert is_safe(expr)
        result = self._eval_panel(expr, close_panel)
        assert isinstance(result, pd.Series)
        assert not result.isna().all(), f"{expr} produced all NaN"

    def test_panel_rank_cross_sectional(
        self, close_panel_deterministic: pd.DataFrame
    ) -> None:
        result = self._eval_panel("rank(close)", close_panel_deterministic)
        # 首日 C=3 最大 → pct rank = 1.0
        first_date = close_panel_deterministic.index[0]
        assert result.loc[(first_date, "C")] == pytest.approx(1.0)
        assert result.loc[(first_date, "A")] == pytest.approx(1.0 / 3.0)

    def test_panel_zscore_cross_sectional(
        self, close_panel_deterministic: pd.DataFrame
    ) -> None:
        result = self._eval_panel("zscore(close)", close_panel_deterministic)
        first_date = close_panel_deterministic.index[0]
        row = result.loc[first_date]
        assert abs(row.mean()) < 1e-9

    def test_panel_decay_linear(self, close_panel: pd.DataFrame) -> None:
        result = self._eval_panel("decay_linear(close, 3)", close_panel)
        assert not result.isna().all()

    def test_panel_rank_sanitizes_inf(self) -> None:
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        panel = pd.DataFrame(
            [[1.0, 2.0], [np.inf, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]],
            index=dates,
            columns=["A", "B"],
        )
        result = self._eval_panel("rank(close)", panel)
        assert not result.isna().all()
        assert np.isfinite(result.dropna()).all()


class TestPanelExcludedOperators:
    """不应在 Panel 白名单工作的算子。"""

    def test_trade_when_in_panel(self, close_panel: pd.DataFrame) -> None:
        raw = {
            "close": close_panel,
            "open": close_panel * 0.99,
        }
        result = evaluate_panel_expression(
            "trade_when(close > open, close, 0)",
            close_panel,
            raw_columns=raw,
        )
        assert not result.isna().all()

    def test_ts_corr_in_panel(self, close_panel: pd.DataFrame) -> None:
        raw = {
            "close": close_panel,
            "volume": close_panel * 1000.0,
        }
        result = evaluate_panel_expression(
            "ts_corr(close, volume, 5)",
            close_panel,
            raw_columns=raw,
        )
        assert not result.isna().all()


class TestSprint1Alignments:
    """Sprint 1 文档对齐项。"""

    @pytest.mark.parametrize("name", GROUP_OPERATOR_NAMES_UPPER)
    def test_group_ops_registered(self, name: str) -> None:
        assert name in EXPRESSION_FUNCS

    def test_group_rank_equals_rank(self) -> None:
        from analysis_v2.factors.expression.functions import group_rank, rank

        s = pd.Series([3.0, 1.0, 4.0, 2.0, 5.0])
        pd.testing.assert_series_equal(group_rank(s), rank(s))

    def test_group_zscore_equals_zscore(self) -> None:
        from analysis_v2.factors.expression.functions import group_zscore, zscore

        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        pd.testing.assert_series_equal(group_zscore(s), zscore(s))

    def test_ts_delta_equals_diff(self) -> None:
        from analysis_v2.factors.expression.functions import DIFF, ts_delta

        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        pd.testing.assert_series_equal(ts_delta(s, 2), DIFF(s, 2))

    def test_exp_bilateral_clip(self) -> None:
        from analysis_v2.factors.expression.functions import exp

        out = exp(pd.Series([-600.0, 600.0]))
        assert np.isfinite(out).all()

    def test_cap_fallback_close_only(self) -> None:
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        df = pd.DataFrame(
            {
                "open": [1.0] * 5,
                "high": [1.0] * 5,
                "low": [1.0] * 5,
                "close": [10.0, 20.0, 30.0, 40.0, 50.0],
                "volume": [100.0] * 5,
            },
            index=dates,
        )
        ctx = build_context(df)
        pd.testing.assert_series_equal(ctx["cap"], df["close"], check_names=False)

    def test_cap_prefers_market_cap(
        self, single_stock_ohlcv_extended: pd.DataFrame
    ) -> None:
        ctx = build_context(single_stock_ohlcv_extended)
        pd.testing.assert_series_equal(
            ctx["cap"],
            single_stock_ohlcv_extended["market_cap"],
            check_names=False,
        )

    def test_cap_close_times_shares(self) -> None:
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        df = pd.DataFrame(
            {
                "open": [1.0] * 5,
                "high": [1.0] * 5,
                "low": [1.0] * 5,
                "close": [10.0, 20.0, 30.0, 40.0, 50.0],
                "volume": [100.0] * 5,
                "total_shares": [1e6] * 5,
            },
            index=dates,
        )
        ctx = build_context(df)
        pd.testing.assert_series_equal(
            ctx["cap"], df["close"] * df["total_shares"], check_names=False
        )

    def test_calendar_uppercase_aliases(self, single_stock_ohlcv: pd.DataFrame) -> None:
        ctx = build_context(single_stock_ohlcv)
        pd.testing.assert_series_equal(ctx["day"], ctx["DAY"], check_names=False)
        pd.testing.assert_series_equal(
            ctx["weekday"], ctx["WEEKDAY"], check_names=False
        )
        pd.testing.assert_series_equal(ctx["month"], ctx["MONTH"], check_names=False)

    def test_group_rank_formula(self, single_stock_ohlcv: pd.DataFrame) -> None:
        r1 = compute_formula("RANK(CLOSE)", single_stock_ohlcv)
        r2 = compute_formula("GROUP_RANK(CLOSE)", single_stock_ohlcv)
        pd.testing.assert_series_equal(r1, r2)


class TestFactorRegistryExpression:
    """FactorRegistry.register_expression 全链路。"""

    def test_register_and_compute_decay_linear(
        self, single_stock_ohlcv: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from analysis_v2.data.context import DataSourceContext
        from analysis_v2.factors.base import FactorRegistry

        name = "_pytest_decay_linear_tmp"
        FactorRegistry.unregister(name)

        class _FakeDS:
            def get_stock_daily(self, symbol, end_date=None, count=252, **kwargs):
                del symbol, end_date, count, kwargs
                return single_stock_ohlcv.copy()

        fake = _FakeDS()
        monkeypatch.setattr(
            DataSourceContext,
            "get_data_source",
            classmethod(lambda cls: fake),
        )

        FactorRegistry.register_expression(
            name=name,
            expression="decay_linear(close, 5)",
            description="pytest",
        )
        factor = FactorRegistry.get(name)
        result = factor.compute("000001.SZ")
        FactorRegistry.unregister(name)

        assert isinstance(result, pd.Series)
        assert len(result) == len(single_stock_ohlcv)
        assert not result.iloc[-1:].isna().all()


class TestCompoundAdvPattern:
    """adv20 → adv(volume, 20) 模式解析。"""

    def test_try_adv_pattern(self, single_stock_ohlcv: pd.DataFrame) -> None:
        from analysis_v2.factors.compound import _try_adv_pattern
        from analysis_v2.factors.expression.functions import adv

        resolved = _try_adv_pattern("adv20", single_stock_ohlcv)
        expected = adv(single_stock_ohlcv["volume"], 20)
        assert resolved is not None
        pd.testing.assert_series_equal(resolved, expected, check_names=False)


class TestCompilerAvailableFunctions:
    def test_includes_new_group_ops(self) -> None:
        from analysis_v2.factors.expression.compiler import get_available_functions

        funcs = get_available_functions()
        assert "GROUP_RANK" in funcs
        assert "DECAY_LINEAR" in funcs


class TestPanelExtendedOperators:
    @staticmethod
    def _raw(close_panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
        return {
            "close": close_panel,
            "open": close_panel * 0.99,
            "volume": close_panel * 1000.0,
        }

    @pytest.mark.parametrize("expr", PANEL_EXTRA_EXPRESSIONS)
    def test_panel_extra_exprs(self, close_panel: pd.DataFrame, expr: str) -> None:
        raw = self._raw(close_panel)
        result = evaluate_panel_expression(expr, close_panel, raw_columns=raw)
        assert isinstance(result, pd.Series)
        assert not result.isna().all(), f"{expr} all NaN"


class TestBackwardCompatibility:
    """既有算子不受影响。"""

    LEGACY_FORMULAS = [
        "SMA(CLOSE, 5)",
        "EMA(CLOSE, 10)",
        "REF(CLOSE, 1)",
        "DIFF(CLOSE, 1)",
        "IF(CLOSE > OPEN, 1, 0)",
        "POW(CLOSE, 2)",
        "TS_MEAN(VOLUME, 20)",
        "TS_RANK(CLOSE, 10)",
    ]

    @pytest.mark.parametrize("formula", LEGACY_FORMULAS)
    def test_legacy_formulas_still_work(
        self, single_stock_ohlcv: pd.DataFrame, formula: str
    ) -> None:
        result = compute_formula(formula, single_stock_ohlcv)
        assert result is not None
        assert len(result) == len(single_stock_ohlcv)
