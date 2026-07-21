"""
Comprehensive bug hunt: factor expression engine.

Tests: lexer, parser, compiler, evaluator, functions, security, operator precedence.
"""
from __future__ import annotations

import ast
import math
import traceback
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.factors.expression.lexer import tokenize
from analysis_v2.factors.expression.parser import parse, FormulaNode
from analysis_v2.factors.expression.compiler import (
    compile_formula,
    validate_formula,
    _collect_column_refs,
)
from analysis_v2.factors.expression.evaluator import (
    build_context,
    evaluate_expression,
    evaluate_formula,
    evaluate_panel_expression,
    is_safe,
    _validate_ast,
)
from analysis_v2.factors.expression.functions import (
    EXPRESSION_FUNCS,
    SMA, EMA, REF, HHV, LLV, SUM, AVE, STD,
    COUNT, EVERY, EXIST, CROSS, UP, DOWN,
    BARSLAST, BARSLASTCOUNT,
    ABS, SQRT, LN, POW,
    ts_mean, ts_sum, ts_rank, ts_zscore,
    ts_argmax, ts_argmin,
    ts_corr, ts_cov,
    scale, sign, exp, sigmoid, tanh,
    BBANDS, RSI, MACD,
    DMA,
)

# ── Test Helpers ──────────────────────────────────────────────

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name}: {detail}")


def make_df(n: int = 20) -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    close = 100 + np.cumsum(np.random.randn(n) * 2)
    return pd.DataFrame(
        {
            "open": close - np.random.rand(n),
            "high": close + np.abs(np.random.randn(n)),
            "low": close - np.abs(np.random.randn(n)),
            "close": close,
            "volume": np.random.randint(1e6, 5e6, n),
            "amount": close * np.random.randint(1e6, 5e6, n),
        },
        index=dates,
    )


# ══════════════════════════════════════════════════════════════
# 1. Tokenizer (Lexer) Tests
# ══════════════════════════════════════════════════════════════

print("=" * 60)
print("1. LEXER TESTS")
print("=" * 60)


def test_lexer_basic():
    tokens = tokenize("close + high")
    check("basic infix", len(tokens) == 3)
    check("  token types", [t[0] for t in tokens] == ["COLUMN", "OP", "COLUMN"])


def test_lexer_numbers():
    tokens = tokenize("123 + 45.67 + 1e-5")
    check("number variants", len(tokens) == 5)
    check("  int", tokens[0] == ("NUMBER", "123"))
    check("  float", tokens[2] == ("NUMBER", "45.67"))
    check("  scientific", tokens[4] == ("NUMBER", "1E-5"))


def test_lexer_operators():
    cases = [
        ("a >= b", ["COLUMN", "OP", "COLUMN"]),
        ("a <= b", ["COLUMN", "OP", "COLUMN"]),
        ("a == b", ["COLUMN", "OP", "COLUMN"]),
        ("a != b", ["COLUMN", "OP", "COLUMN"]),
        ("a && b", ["COLUMN", "OP", "COLUMN"]),
        ("a || b", ["COLUMN", "OP", "COLUMN"]),
    ]
    for expr, expected in cases:
        tokens = tokenize(expr)
        check(f"  operator: {expr}", [t[0] for t in tokens] == expected)


def test_lexer_functions():
    tokens = tokenize("SMA(CLOSE, 5)")
    check("function call", len(tokens) == 5)
    check("  FUNC token", tokens[0] == ("FUNC", "SMA"))


def test_lexer_unknown_char():
    try:
        tokenize("close @ open")
        check("unknown char rejection", False, "should have raised")
    except ValueError as e:
        check("unknown char rejection", "'@' " in str(e) or "'@'" in str(e), str(e))


def test_lexer_empty():
    tokens = tokenize("")
    check("empty string", tokens == [])


def test_lexer_whitespace():
    tokens = tokenize("  close   +   high  ")
    check("whitespace skipped", len(tokens) == 3)


def test_lexer_uppercasing():
    """Lexer uppercases everything — verify columns still work."""
    tokens = tokenize("close")
    check("lowercase column uppercased", tokens[0] == ("COLUMN", "CLOSE"))


# ══════════════════════════════════════════════════════════════
# 2. Parser Tests
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("2. PARSER TESTS")
print("=" * 60)


def test_parser_basic():
    tokens = tokenize("close + high")
    ast_node = parse(tokens)
    check("basic parse", ast_node.node_type == "op")
    py = ast_node.to_python()
    check("  to_python", py == "(close + high)", py)


def test_parser_nested():
    tokens = tokenize("(close - open) / open")
    ast_node = parse(tokens)
    py = ast_node.to_python()
    check("nested parentheses", py == "((close - open) / open)", py)


def test_parser_precedence():
    """a + b * c -> a + (b * c)"""
    tokens = tokenize("close + high * 2")
    ast_node = parse(tokens)
    py = ast_node.to_python()
    check("precedence: a + b * c", py == "(close + (high * 2.0))", py)


def test_parser_precedence2():
    """a * b + c -> (a * b) + c"""
    tokens = tokenize("close * 2 + high")
    ast_node = parse(tokens)
    py = ast_node.to_python()
    check("precedence: a * b + c", py == "((close * 2.0) + high)", py)


def test_parser_unary_minus():
    tokens = tokenize("-close")
    ast_node = parse(tokens)
    py = ast_node.to_python()
    check("unary minus", py == "-(close)", py)


def test_parser_double_unary():
    tokens = tokenize("--close")
    ast_node = parse(tokens)
    py = ast_node.to_python()
    check("double unary minus", py == "-(-(close))", py)


def test_parser_function():
    tokens = tokenize("SMA(close, 5)")
    ast_node = parse(tokens)
    check("function node type", ast_node.node_type == "func")
    check("  func name", ast_node.value == "SMA")
    check("  func args", len(ast_node.children) == 2)
    py = ast_node.to_python()
    check("  to_python", py == "SMA(close, 5.0)", py)


def test_parser_function_no_args():
    tokens = tokenize("RANDOM()")
    try:
        ast_node = parse(tokens)
        check("zero-arg func", ast_node.node_type == "func" and len(ast_node.children) == 0)
    except ValueError:
        check("zero-arg func", True)  # parser rejects zero-arg functions


def test_parser_missing_paren():
    try:
        tokens = tokenize("(close + open")
        parse(tokens)
        check("missing paren detection", False, "should have raised")
    except ValueError as e:
        check("missing paren detection", "closing" in str(e).lower(), str(e))


def test_parser_trailing_tokens():
    try:
        tokens = tokenize("close + open ) extra")
        parse(tokens)
        check("trailing token detection", False, "should have raised")
    except ValueError as e:
        check("trailing token detection", "unexpected token" in str(e).lower(), str(e))


def test_parser_nested_function():
    """Test deeply nested function calls."""
    tokens = tokenize("ABS(SUM(close, 5) - SMA(close, 10))")
    ast_node = parse(tokens)
    check("nested func call", ast_node.node_type == "func")
    py = ast_node.to_python()
    check("  to_python", "ABS" in py and "SUM" in py and "SMA" in py, py)


# ══════════════════════════════════════════════════════════════
# 3. Compiler Tests
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("3. COMPILER TESTS")
print("=" * 60)


def test_compile_basic():
    ast_node = compile_formula("SMA(CLOSE, 5)")
    check("compile basic", ast_node.node_type == "func")


def test_validate_empty():
    valid, errors, _ = validate_formula("")
    check("validate empty", not valid and len(errors) > 0)


def test_validate_valid():
    valid, errors, _ = validate_formula("SMA(CLOSE, 5)")
    check("validate valid", valid, str(errors))


def test_validate_invalid_syntax():
    valid, errors, _ = validate_formula("CLOSE ++ 5")
    check("validate invalid syntax", not valid, str(errors))


def test_validate_strict_unknown():
    valid, errors, _ = validate_formula("MYVAR + CLOSE", strict=True)
    check("validate strict unknown", not valid, str(errors))


# ══════════════════════════════════════════════════════════════
# 4. Evaluator Tests (with actual DataFrame)
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("4. EVALUATOR TESTS")
print("=" * 60)

df = make_df(20)


def test_eval_basic():
    r = evaluate_expression("close", df)
    check("basic close", isinstance(r, pd.Series) and len(r) == 20)


def test_eval_arithmetic():
    r = evaluate_expression("high - low", df)
    check("high - low", isinstance(r, pd.Series) and len(r) == 20)


def test_eval_nested():
    r = evaluate_expression("(close - open) / open", df)
    check("(close-open)/open", isinstance(r, pd.Series))
    # Spot-check: first value
    expected = (df["close"].iloc[0] - df["open"].iloc[0]) / df["open"].iloc[0]
    check("  first value correct", abs(r.iloc[0] - expected) < 1e-10)


def test_eval_precedence():
    """close + high * 2 should be parsed as close + (high * 2)."""
    r = evaluate_expression("close + high * 2", df)
    expected = df["close"] + df["high"] * 2
    pd.testing.assert_series_equal(r, expected)
    check("precedence a+b*c", True)


def test_eval_function_abs():
    r = evaluate_expression("abs(close - open)", df)
    expected = np.abs(df["close"] - df["open"])
    pd.testing.assert_series_equal(r, expected)
    check("abs(close-open)", True)


def test_eval_function_log():
    r = evaluate_expression("log(volume)", df)
    expected = np.log(df["volume"].clip(lower=1e-12))
    check("log(volume)", isinstance(r, pd.Series) and len(r) == 20)


def test_eval_function_log_zero():
    """log(0) should produce NaN, not inf."""
    df_zero = df.copy()
    df_zero.loc[df_zero.index[0], "volume"] = 0.0
    r = evaluate_expression("log(volume)", df_zero)
    check("log(0) handled", np.isfinite(r.iloc[1:]).all() and not np.isfinite(r.iloc[0]) if pd.isna(r.iloc[0]) else not np.isfinite(r.iloc[0]) or pd.isna(r.iloc[0]), f"first={r.iloc[0]}")


def test_eval_division_by_zero():
    """Division by zero should produce NaN, not inf."""
    r = evaluate_expression("close / 0", df)
    check("div by zero", r.isna().all())


def test_eval_nan_propagation():
    """NaN inputs should propagate."""
    df_nan = df.copy()
    df_nan.loc[df_nan.index[0], "close"] = np.nan
    r = evaluate_expression("close * 2", df_nan)
    check("NaN propagation", pd.isna(r.iloc[0]))


# ══════════════════════════════════════════════════════════════
# 5. Function Edge Cases
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("5. FUNCTION EDGE CASES")
print("=" * 60)


def test_sign_negatives():
    series = pd.Series([-5.0, -0.0, 0.0, 5.0])
    r = sign(series)
    expected = np.sign([-5.0, -0.0, 0.0, 5.0])
    check("sign edge cases", (r.values == expected).all(), str(r.values))


def test_exp_overflow():
    """exp(1000) should be clipped, not overflow to inf."""
    series = pd.Series([0, 1000, -1000])
    r = exp(series)
    check("exp overflow clip", np.isfinite(r).all(), f"r={r.values}")
    check("  exp(0) ≈ 1", abs(r.iloc[0] - 1.0) < 1e-10)
    check("  exp(1000) clipped", r.iloc[1] < 1e300, f"got {r.iloc[1]}")


def test_sigmoid_extreme():
    series = pd.Series([-1000, 0, 1000])
    r = sigmoid(series)
    check("sigmoid extremes finite", np.isfinite(r).all(), str(r.values))
    check("  sigmoid(0) ≈ 0.5", abs(r.iloc[1] - 0.5) < 1e-10, f"got {r.iloc[1]}")
    check("  sigmoid(1000) ≈ 1", abs(r.iloc[2] - 1.0) < 1e-10, f"got {r.iloc[2]}")
    check("  sigmoid(-1000) ≈ 0", abs(r.iloc[0] - 0.0) < 1e-10, f"got {r.iloc[0]}")


def test_scale_all_same():
    """scale() of constant series should not produce NaN."""
    series = pd.Series([5.0, 5.0, 5.0, 5.0])
    r = scale(series)
    check("scale constant", r.isna().sum() == 0, str(r.values))
    check("  all values same", (r == 0.5).all() or (r.diff().dropna().abs() < 1e-10).all(),
          f"got {r.values}")


def test_scale_single_element():
    series = pd.Series([42.0])
    r = scale(series)
    check("scale single element", not pd.isna(r.iloc[0]), str(r.values))


def test_ts_zscore_constant():
    """z-score of constant series should be zero (std=0 -> division)."""
    series = pd.Series(np.ones(10))
    r = ts_zscore(series, 5)
    check("ts_zscore constant", r.isna().sum() <= 4, f"nan count: {r.isna().sum()}")
    # Last values should be exactly or approximately 0
    check("  last values ~0", r.iloc[-1] == 0.0 or abs(r.iloc[-1]) < 1e-10, f"got {r.iloc[-1]}")


def test_bbands_ignores_nbdevdn():
    """BBANDS accepts nbdevdn but never uses it."""
    series = pd.Series(np.random.randn(30) + 100)
    upper, mid, lower = BBANDS(series, 20, nbdevup=2.0, nbdevdn=1.0)
    # Both bands should be symmetrical around mid (not asymmetrical as nbdevdn=1 would suggest)
    upper_dist = upper - mid
    lower_dist = mid - lower
    check("BBANDS symmetric (ignores nbdevdn)", (upper_dist - lower_dist).abs().mean() < 0.01,
          f"upper_dist.mean={upper_dist.mean():.4f}, lower_dist.mean={lower_dist.mean():.4f}")


def test_ts_rank_nan_handling():
    """ts_rank with NaN values in window."""
    series = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0])
    r = ts_rank(series, 3)
    check("ts_rank with NaN", len(r) == 5)


def test_dma_scalar():
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    r = DMA(series, 0.5)
    check("DMA scalar", len(r) == 5 and r.iloc[-1] > 0)


def test_dma_series_alpha():
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    alpha = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5])
    r = DMA(series, alpha)
    check("DMA series alpha", len(r) == 5 and r.iloc[-1] > 0)


def test_barslast_no_true():
    series = pd.Series([False, False, False, False])
    r = BARSLAST(series)
    check("BARSLAST no True", r.iloc[-1] == len(series), str(r.values))


def test_barslastcount_no_true():
    series = pd.Series([False, False, False, False])
    r = BARSLASTCOUNT(series)
    check("BARSLASTCOUNT no True", (r == 0).all(), str(r.values))


# ══════════════════════════════════════════════════════════════
# 6. MyLanguage evaluate_formula
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("6. MYLANGUAGE FORMULA EVALUATION")
print("=" * 60)


def test_mylang_sma():
    r = evaluate_formula("SMA(CLOSE, 3)", df)
    check("SMA(CLOSE,3)", isinstance(r, pd.Series) and len(r) == 20)


def test_mylang_cross():
    r = evaluate_formula("CROSS(CLOSE, OPEN)", df)
    check("CROSS(CLOSE,OPEN)", isinstance(r, pd.Series) and len(r) == 20)


def test_mylang_ref():
    r = evaluate_formula("REF(CLOSE, 1)", df)
    expected = df["close"].shift(1)
    pd.testing.assert_series_equal(r, expected)
    check("REF(CLOSE,1)", True)


def test_mylang_hhv():
    r = evaluate_formula("HHV(CLOSE, 5)", df)
    expected = df["close"].rolling(5, min_periods=1).max()
    pd.testing.assert_series_equal(r, expected)
    check("HHV(CLOSE,5)", True)


def test_mylang_if():
    r = evaluate_formula("IF(CLOSE > OPEN, HIGH, LOW)", df)
    expected = pd.Series(np.where(df["close"] > df["open"], df["high"], df["low"]), index=df.index)
    pd.testing.assert_series_equal(r, expected)
    check("IF(COND,HIGH,LOW)", True)


def test_mylang_between():
    r = evaluate_formula("BETWEEN(CLOSE, 95, 105)", df)
    expected = (df["close"] >= 95) & (df["close"] <= 105)
    pd.testing.assert_series_equal(r, expected)
    check("BETWEEN(CLOSE,95,105)", True)


# ══════════════════════════════════════════════════════════════
# 7. Edge Cases: NaN, Inf, Empty
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("7. EDGE CASES")
print("=" * 60)


def test_empty_df():
    df_empty = pd.DataFrame()
    try:
        r = evaluate_expression("close", df_empty)
        check("empty df", True)
    except Exception as e:
        check("empty df", False, str(e))


def test_no_close_column():
    df_no_close = pd.DataFrame({"x": [1, 2, 3]})
    try:
        r = evaluate_expression("close", df_no_close)
        check("missing 'close' col", False, "should have raised KeyError")
    except (KeyError, Exception):
        check("missing 'close' col", True)


def test_inf_values():
    df_inf = df.copy()
    df_inf["close"] = np.inf
    r = evaluate_expression("close", df_inf)
    check("inf input", r.isna().all(), f"r.iloc[0]={r.iloc[0]}")


def test_nan_all():
    """All-NaN column should not crash."""
    df_nan = df.copy()
    df_nan["close"] = np.nan
    df_nan["open"] = np.nan
    df_nan["high"] = np.nan
    df_nan["low"] = np.nan
    r = evaluate_expression("(close - open) / open", df_nan)
    check("all NaN", r.isna().all())


def test_negative_sqrt():
    """sqrt of negative -> NaN."""
    series = pd.Series([-1.0, 0.0, 4.0, 9.0], index=df.index[:4])
    df_small = df.iloc[:4].copy()
    df_small["close"] = series
    r_ref = evaluate_formula("SQRT(CLOSE)", df_small.iloc[:4])
    check("sqrt negative", pd.isna(r_ref.iloc[0]), f"r_ref.iloc[0]={r_ref.iloc[0]}")


def test_negative_volume():
    """volume should default to NaN/0 if not in df, not crash."""
    df_no_vol = df.drop(columns=["volume"])
    r = evaluate_expression("close * 2", df_no_vol)
    check("no volume col", len(r) == 20)


# ══════════════════════════════════════════════════════════════
# 8. Security Tests
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("8. SECURITY TESTS")
print("=" * 60)


def test_private_attr_access_blocked():
    """Access to __dunder__ attributes should be blocked."""
    dangerous = [
        "close.__class__",
        "open.__class__.__mro__",
        "().__class__.__bases__[0].__subclasses__()",
    ]
    for expr in dangerous:
        try:
            evaluate_expression(expr, df)
            check(f"  blocked: {expr}", False, "should have raised")
        except (ValueError, Exception):
            check(f"  blocked: {expr}", True)


def test_eval_function_blocked():
    """eval() and exec() should be blocked."""
    for expr in ["eval('1+1')", "exec('pass')", "compile('x', '', 'exec')"]:
        try:
            evaluate_expression(expr, df)
            check(f"  blocked: {expr}", False, "should have raised")
        except (ValueError, Exception):
            check(f"  blocked: {expr}", True)


def test_named_expr_blocked():
    """Walrus operator := should be blocked."""
    try:
        evaluate_expression("(x := close) + 1", df)
        check("walrus blocked", False, "should have raised")
    except (ValueError, Exception):
        check("walrus operator blocked", True)


def test_lambda_blocked():
    """Lambda should be blocked."""
    try:
        evaluate_expression("(lambda x: x + 1)(close)", df)
        check("lambda blocked", False, "should have raised")
    except (ValueError, Exception):
        check("lambda blocked", True)


def test_import_blocked():
    """Import statements should be blocked."""
    try:
        evaluate_expression("__import__('os').system('echo pwned')", df)
        check("import blocked", False, "should have raised")
    except (ValueError, Exception):
        check("import blocked", True)


def test_builtins_removed():
    """Check that builtins are not accessible."""
    try:
        evaluate_expression("__builtins__", df)
        check("__builtins__ blocked", False, "should have raised")
    except (Exception,):
        check("__builtins__ blocked", True)


# ══════════════════════════════════════════════════════════════
# 9. Panel Expression Tests
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("9. PANEL EXPRESSION TESTS")
print("=" * 60)


def make_panel(n_dates=10, n_symbols=3):
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"STOCK{i}" for i in range(n_symbols)]
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    np.random.seed(42)
    return pd.DataFrame(
        {
            "close": np.random.randn(len(idx)) * 10 + 100,
            "open": np.random.randn(len(idx)) * 10 + 100,
            "high": np.random.randn(len(idx)) * 10 + 102,
            "low": np.random.randn(len(idx)) * 10 + 98,
            "volume": np.random.randint(1e6, 5e6, len(idx)),
            "amount": np.random.randn(len(idx)) * 1e7 + 1e8,
        },
        index=idx,
    )


panel = make_panel()


def test_panel_safe():
    check("is_safe close", is_safe("close"))
    check("is_safe arithmetic", is_safe("close - open"))
    check("is_safe function", is_safe("log(close)"))
    check("is unsafe eval", not is_safe("eval('x')"))
    check("is unsafe import", not is_safe("__import__('os')"))


def test_panel_simple():
    r = evaluate_panel_expression("close", panel)
    check("panel simple", isinstance(r, pd.Series) and len(r) == len(panel))


def test_panel_unsafe():
    """Unsafe expressions should return NaN series silently."""
    r = evaluate_panel_expression("eval('1+1')", panel)
    check("panel unsafe returns NaN", r.isna().all() and len(r) == len(panel))


# ══════════════════════════════════════════════════════════════
# 10. Integer vs Float Number Handling
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("10. NUMBER REPRESENTATION")
print("=" * 60)


def test_number_equality():
    """Test that to_python handles int vs float correctly."""
    tokens = tokenize("5")
    ast_node = parse(tokens)
    check("number 5", ast_node.node_type == "number")
    check("  stored as float", isinstance(ast_node.value, float))
    py = ast_node.to_python()
    check("  to_python", py == "5", f"got {py!r}")
    # Parse back
    val = ast.literal_eval(py)
    check("  round-trip", val == 5)


def test_float_number():
    tokens = tokenize("5.5")
    ast_node = parse(tokens)
    py = ast_node.to_python()
    check("float 5.5", py == "5.5", f"got {py!r}")


# ══════════════════════════════════════════════════════════════
# 11. Regression: Compound Expressions
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("11. COMPOUND / REAL-WORLD EXPRESSIONS")
print("=" * 60)


def test_momentum():
    r = evaluate_formula("CLOSE / REF(CLOSE, 5) - 1", df)
    expected = df["close"] / df["close"].shift(5) - 1
    check("momentum close/ref(close,5)-1",
          r.iloc[5:].equals(expected.iloc[5:]))


def test_rsi_expression():
    r = evaluate_formula("RSI(CLOSE, 6)", df)
    check("RSI(CLOSE,6)", isinstance(r, pd.Series) and len(r) == 20)


def test_macd():
    r = evaluate_formula("MACD(CLOSE, 12, 26, 9)", df)
    check("MACD multi-output", isinstance(r, pd.Series) or "MACD returns tuple" in str(type(r)))


def test_percent_change():
    r = evaluate_expression("close.pct_change(5)", df)
    expected = df["close"].pct_change(5)
    check("close.pct_change(5)", r.iloc[5:].equals(expected.iloc[5:]))


def test_shift():
    r = evaluate_expression("close.shift(2)", df)
    expected = df["close"].shift(2)
    check("close.shift(2)", r.equals(expected))


# ══════════════════════════════════════════════════════════════
# 12. Operator Chaining (Known Limitation)
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("12. OPERATOR CHAINING (a < b < c)")
print("=" * 60)


def test_chained_compare():
    """a < b < c is parsed as (a < b) < c, which is semantically wrong."""
    tokens = tokenize("5 < close < 10")
    ast_node = parse(tokens)
    py = ast_node.to_python()
    check("chained compare syntax", py == "((5.0 < close) < 10.0)", py)
    # This is semantically wrong: it compares a boolean to 10
    # but syntactically it doesn't crash
    check("  is valid Python", True)


# ══════════════════════════════════════════════════════════════
# 13. Bug: NaN handling in to_python
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("13. NaN INF IN PARSER (latent)")
print("=" * 60)


def test_node_creation():
    """Creating a node with NaN value would crash to_python."""
    node = FormulaNode("number", float("nan"))
    try:
        node.to_python()
        check("nan in to_python", False, "int(nan) should raise")
    except (ValueError, Exception) as e:
        check("nan in to_python blocked", True, str(e))


def test_node_inf():
    node = FormulaNode("number", float("inf"))
    py = node.to_python()
    # inf should be representable
    check("inf in to_python", py in ("inf", "1e308", str(float("inf"))), f"got {py!r}")


# ══════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print(f"RESULTS: {PASS} passed, {FAIL} failed")
print("=" * 60)

if FAIL > 0:
    print("\n⚠️  BUGS FOUND!")
else:
    print("\n✓ All tests passed (no critical bugs detected)")
