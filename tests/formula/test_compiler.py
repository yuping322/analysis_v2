"""Tests for MyLanguage formula compiler."""

from analysis_v2.factors.expression.compiler import (
    compile_formula,
    get_available_functions,
    validate_formula,
)
from analysis_v2.factors.expression.compute import compute_formula
from analysis_v2.factors.expression.lexer import tokenize
from tests.fixtures_integration import sample_ohlcv_data


def test_parse_simple_formula():
    expr = "(CLOSE - REF(CLOSE, 5)) / REF(CLOSE, 5)"
    valid, errors, _warnings = validate_formula(expr)
    assert valid, f"Validation failed: {errors}"
    ast = compile_formula(expr)
    assert ast is not None


def test_parse_sma_function():
    expr = "SMA(CLOSE, 5)"
    valid, errors, _ = validate_formula(expr)
    assert valid, f"Failed: {errors}"


def test_parse_rsi_function():
    expr = "RSI(CLOSE, 14)"
    valid, errors, _ = validate_formula(expr)
    assert valid, f"Failed: {errors}"


def test_parse_macd_function():
    expr = "MACD(CLOSE, 12, 26, 9)"
    valid, errors, _ = validate_formula(expr)
    assert valid, f"Failed: {errors}"


def test_parse_ema_function():
    expr = "EMA(CLOSE, 20)"
    valid, errors, _ = validate_formula(expr)
    assert valid, f"Failed: {errors}"


def test_invalid_syntax_returns_error():
    expr = "CLOSE +"
    valid, errors, _ = validate_formula(expr)
    assert not valid
    assert len(errors) > 0


def test_unknown_function_returns_error():
    expr = "INVALID_FUNC(X)"
    valid, errors, _ = validate_formula(expr)
    assert not valid
    assert len(errors) > 0


def test_deeply_nested_expressions():
    expr = "SMA(SMA(SMA(CLOSE, 5), 10), 20)"
    valid, errors, _ = validate_formula(expr)
    assert valid, f"Failed: {errors}"


def test_tokenize():
    tokens = tokenize("(CLOSE + OPEN) / 2")
    assert len(tokens) > 0
    assert any(t[0] == "LPAREN" for t in tokens)
    assert any(t[0] == "RPAREN" for t in tokens)
    assert any(t[0] == "OP" for t in tokens)


def test_get_available_functions():
    funcs = get_available_functions()
    assert "SMA" in funcs
    assert "EMA" in funcs
    assert "RSI" in funcs
    assert "REF" in funcs


def test_compute_sma():
    ohlcv = sample_ohlcv_data(n_stocks=1, n_days=50)
    result = compute_formula("SMA(CLOSE, 5)", ohlcv)
    assert result is not None
    assert len(result) > 0
    assert result.iloc[-1] > 0
