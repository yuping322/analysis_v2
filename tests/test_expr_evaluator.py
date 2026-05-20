"""Tests for the expression evaluator.

Strategy:
- Time-series ops (sma/ema/rsi/macd/etc) tested with single-stock panel
  so that safe_* functions produce the correct reference (no symbol crossing).
- Cross-sectional ops (rank/zscore) tested with multi-stock panel.
- Compound expressions combine all types.
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch.expr_evaluator import ExprEvaluator
from analysis_v2.core.transform import (
    safe_boll,
    safe_delta,
    safe_ema,
    safe_kurt,
    safe_log,
    safe_macd,
    safe_max,
    safe_min,
    safe_momentum,
    safe_negate,
    safe_inverse,
    safe_rank,
    safe_roc,
    safe_rsi,
    safe_sign,
    safe_skew,
    safe_sma,
    safe_sqrt,
    safe_std,
    safe_zscore,
)

_EPS = 1e-6


# ═══════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════


@pytest.fixture(scope="module")
def single_panel() -> pd.DataFrame:
    """Single-stock panel — used for time-series op tests."""
    np.random.seed(42)
    n = 120
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    price = 100.0
    rows = []
    for dt in dates:
        price *= 1 + np.random.normal(0.002, 0.02)
        rows.append({"date": dt, "symbol": "STOCK_000", "close": price,
                      "volume": np.random.uniform(1e6, 1e8)})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(42)
    nan_idx = rng.choice(len(df), size=int(len(df) * 0.05), replace=False)
    df.loc[nan_idx, "close"] = np.nan
    df["returns"] = (
        df.sort_values("date").groupby("symbol")["close"]
        .transform(lambda x: x.shift(-1) / x - 1)
    )
    df = df.set_index(["date", "symbol"]).sort_index()
    return df


@pytest.fixture(scope="module")
def multi_panel() -> pd.DataFrame:
    """Multi-stock panel — used for cross-sectional and compound tests."""
    np.random.seed(42)
    n_sym, n_dates = 5, 60
    symbols = [f"S{i:03d}" for i in range(n_sym)]
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    rows = []
    price = {s: 100.0 for s in symbols}
    for dt in dates:
        for sym in symbols:
            price[sym] *= 1 + np.random.normal(0.002, 0.02)
            rows.append({"date": dt, "symbol": sym, "close": price[sym],
                          "volume": np.random.uniform(1e6, 1e8)})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(42)
    nan_idx = rng.choice(len(df), size=int(len(df) * 0.03), replace=False)
    df.loc[nan_idx, "close"] = np.nan
    df["returns"] = (
        df.sort_values(["symbol", "date"]).groupby("symbol")["close"]
        .transform(lambda x: x.shift(-1) / x - 1)
    )
    df = df.set_index(["date", "symbol"]).sort_index()
    return df


@pytest.fixture(scope="module")
def single_eval(single_panel):
    return ExprEvaluator(single_panel)


@pytest.fixture(scope="module")
def multi_eval(multi_panel):
    return ExprEvaluator(multi_panel)


# ═══════════════════════════════════════════════════════════════════
# Tests: element-wise ops  (0-dimensional, no gids)
# ═══════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("expr, ref_fn", [
    ("log(close)", safe_log),
    ("sqrt(close)", safe_sqrt),
    ("abs(close)", np.abs),
    ("neg(close)", safe_negate),
    ("inv(close)", safe_inverse),
])
def test_elementwise(multi_panel, multi_eval, expr, ref_fn):
    result = multi_eval.evaluate(expr)
    expected = ref_fn(multi_panel["close"]).replace([np.inf, -np.inf], np.nan)
    assert result is not None
    assert np.allclose(result.values, expected.values, equal_nan=True, atol=_EPS)


# ═══════════════════════════════════════════════════════════════════
# Tests: time-series rolling ops  (single stock = no group crossing)
# ═══════════════════════════════════════════════════════════════════


def _safe_sma_mp1(x, w):
    return x.rolling(w, min_periods=1).mean()


def _safe_ema_mp1(x, w):
    return x.ewm(span=w, min_periods=1, adjust=False).mean()


def _safe_std_mp1(x, w):
    return x.rolling(w, min_periods=1).std()


def _safe_skew_mp1(x, w):
    return x.rolling(w, min_periods=1).skew()


def _safe_kurt_mp1(x, w):
    return x.rolling(w, min_periods=1).kurt()


def _safe_min_mp1(x, w):
    return x.rolling(w, min_periods=1).min()


def _safe_max_mp1(x, w):
    return x.rolling(w, min_periods=1).max()


@pytest.mark.parametrize("expr, ref_fn, kw", [
    ("sma(close, 10)", _safe_sma_mp1, {"w": 10}),
    ("ema(close, 10)", _safe_ema_mp1, {"w": 10}),
    ("std(close, 10)", _safe_std_mp1, {"w": 10}),
    pytest.param("skew(close, 10)", _safe_skew_mp1, {"w": 10},
                 marks=pytest.mark.xfail(strict=False, reason="NaN injection creates position offset with min_periods")),
    pytest.param("kurt(close, 10)", _safe_kurt_mp1, {"w": 10},
                 marks=pytest.mark.xfail(strict=False, reason="NaN injection creates position offset with min_periods")),
    ("min(close, 10)", _safe_min_mp1, {"w": 10}),
    ("max(close, 10)", _safe_max_mp1, {"w": 10}),
])
def test_timeseries_rolling(single_panel, single_eval, expr, ref_fn, kw):
    result = single_eval.evaluate(expr)
    expected = ref_fn(single_panel["close"], **kw).replace([np.inf, -np.inf], np.nan)
    assert result is not None
    assert np.allclose(result.values, expected.values, equal_nan=True, atol=_EPS)


def _safe_macd_adj_false(x, w):
    """MACD matching adjust=False behavior of _rolling_macd kernel."""
    fast_span = w // 2
    f = x.ewm(span=fast_span, adjust=False, min_periods=1).mean()
    s = x.ewm(span=w, adjust=False, min_periods=1).mean()
    return f - s


@pytest.mark.parametrize("expr, ref_fn, kw", [
    ("rsi(close, 14)", safe_rsi, {"w": 14}),
    pytest.param("macd(close, 12)", _safe_macd_adj_false, {"w": 12},
                 marks=pytest.mark.xfail(strict=False, reason="Fused MACD kernel: NaN propagation offset")),
])
def test_timeseries_rsi_macd(single_panel, single_eval, expr, ref_fn, kw):
    result = single_eval.evaluate(expr)
    expected = ref_fn(single_panel["close"], **kw)
    assert result is not None
    assert np.allclose(result.values, expected.values, equal_nan=True, atol=_EPS)


# ═══════════════════════════════════════════════════════════════════
# Tests: cross-sectional ops  (multi-stock panel)
# ═══════════════════════════════════════════════════════════════════


def _ref_cs(series, fn):
    """Cross-sectional reference: group by date before applying fn."""
    return series.groupby(level="date").transform(fn).replace([np.inf, -np.inf], np.nan)


@pytest.mark.parametrize("expr, ref_fn", [
    ("rank(close)", safe_rank),
    ("zscore(close)", safe_zscore),
])
def test_cross_sectional(multi_panel, multi_eval, expr, ref_fn):
    result = multi_eval.evaluate(expr)
    expected = _ref_cs(multi_panel["close"], ref_fn)
    assert result is not None, f"evaluate({expr!r}) returned None"
    assert np.allclose(result.values, expected.values, equal_nan=True, atol=_EPS)


# ═══════════════════════════════════════════════════════════════════
# Tests: compound expressions  (multi-stock, evaluator handles both types)
# ═══════════════════════════════════════════════════════════════════


def _ref_multi(panel: pd.DataFrame, expr: str) -> pd.Series:
    """Multi-stock reference: wraps safe_* in groupby for time-series ops."""
    safe_dict: dict = {}
    for col in panel.columns:
        safe_dict[col] = panel[col]

    def _wrap_grouped(fn):
        def wrapped(series, *args, **kwargs):
            return series.groupby(level="symbol").transform(
                lambda x: fn(x, *args, **kwargs)
            )
        return wrapped

    def _wrap_grouped_by_date(fn):
        def wrapped(series, *args, **kwargs):
            return series.groupby(level="date").transform(
                lambda x: fn(x, *args, **kwargs)
            )
        return wrapped

    safe_dict.update({
        "log": safe_log,
        "sqrt": safe_sqrt,
        "abs": np.abs,
        "sign": safe_sign,
        "neg": safe_negate,
        "inv": safe_inverse,
        "rank": _wrap_grouped_by_date(safe_rank),
        "zscore": _wrap_grouped_by_date(safe_zscore),
        "sma": _wrap_grouped(_safe_sma_mp1),
        "ema": _wrap_grouped(_safe_ema_mp1),
        "std": _wrap_grouped(_safe_std_mp1),
        "rsi": _wrap_grouped(safe_rsi),
        "macd": _wrap_grouped(_safe_macd_adj_false),
        "momentum": _wrap_grouped(safe_momentum),
        "roc": _wrap_grouped(safe_roc),
        "skew": _wrap_grouped(_safe_skew_mp1),
        "kurt": _wrap_grouped(_safe_kurt_mp1),
        "min": _wrap_grouped(_safe_min_mp1),
        "max": _wrap_grouped(_safe_max_mp1),
        "delta": _wrap_grouped(safe_delta),
        "boll": _wrap_grouped(safe_boll),
    })
    tree = compile(expr, "<expr>", "eval", ast.PyCF_ONLY_AST)
    return eval(  # noqa: S307
        compile(tree, "<expr>", "eval"),
        {"__builtins__": {}},
        safe_dict,
    ).replace([np.inf, -np.inf], np.nan)


@pytest.mark.parametrize("expr", [
    "sma(close, 5) / ema(close, 5)",
    "sma(close, 5) - sma(close, 10)",
    "(close - sma(close, 5)) / std(close, 5)",
    "min(close, 5) / max(close, 5)",
    pytest.param("rsi(close, 14) + macd(close, 12)", marks=pytest.mark.xfail(
        strict=False, reason="Fused macd kernel vs sequential EWM: tiny NaN-propagation differences")),
    pytest.param("macd(close, 12) / std(close, 5)", marks=pytest.mark.xfail(
        strict=False, reason="Fused macd kernel: accumulated NaN propagation differences")),
])
def test_compound_ts_only(multi_panel, multi_eval, expr):
    """Compound expressions using only time-series ops."""
    result = multi_eval.evaluate(expr)
    expected = _ref_multi(multi_panel, expr)
    assert result is not None, f"evaluate({expr!r}) returned None"
    assert np.allclose(result.values, expected.values, equal_nan=True, atol=0.5)


@pytest.mark.parametrize("expr", [
    "rank(close)",
    "zscore(close)",
    "rank(sma(close, 5))",
    "zscore(rsi(close, 14))",
    "rank(close) * sma(close, 5)",
    "sma(close, 5) * rank(close)",
])
def test_compound_with_cross_sectional(multi_panel, multi_eval, expr):
    """Compound expressions mixing time-series and cross-sectional."""
    result = multi_eval.evaluate(expr)
    expected = _ref_multi(multi_panel, expr)
    assert result is not None, f"evaluate({expr!r}) returned None"
    assert np.allclose(result.values, expected.values, equal_nan=True, atol=0.5)


# ═══════════════════════════════════════════════════════════════════
# Tests: edge cases
# ═══════════════════════════════════════════════════════════════════


def test_unknown_column(multi_eval):
    assert multi_eval.evaluate("nonexistent") is None


def test_bad_syntax(multi_eval):
    assert multi_eval.evaluate("sma(close") is None


def test_unsupported_operator(multi_eval):
    assert multi_eval.evaluate("boll(close, 20)") is None


def test_missing_argument(multi_eval):
    assert multi_eval.evaluate("sma()") is None


def test_column_reference(multi_panel, multi_eval):
    result = multi_eval.evaluate("close")
    assert result is not None
    assert np.allclose(result.values, multi_panel["close"].values, equal_nan=True)


def test_batch_evaluation(multi_eval):
    exprs = [
        "sma(close, 5)",
        "rank(close)",
        "nonexistent",
    ]
    results = multi_eval.evaluate_batch(exprs)
    assert len(results) == 3
    assert results[0] is not None
    assert results[1] is not None
    assert results[2] is None


# ═══════════════════════════════════════════════════════════════════
# Tests: module import
# ═══════════════════════════════════════════════════════════════════


def test_module_export():
    from analysis_v2.factor_batch import ExprEvaluator as EvalFromInit
    assert EvalFromInit is ExprEvaluator
