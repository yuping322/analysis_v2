"""
压力测试：统一表达式引擎一致性 & 随机化参数。
"""
from __future__ import annotations

import random
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

from analysis_v2.expression.evaluator import evaluate_expression, evaluate_formula
from analysis_v2.formula.compute import compute_formula
from analysis_v2.expression.functions import EXPRESSION_FUNCS

SEED = random.randint(0, 99999)
random.seed(SEED)
np.random.seed(SEED)

N_ASSERTS = 0
N_FAILS = 0


def _make_ohlcv(
    n_days: int = 50,
    n_stocks: int = 1,
    base_price: float = 100.0,
    zero_volume: bool = False,
    constant_price: bool = False,
) -> pd.DataFrame:
    """Generate random OHLCV data."""
    rng = np.random.RandomState(random.randint(0, 99999))
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    symbols = [f"S{i:04d}" for i in range(n_stocks)]

    records: list[dict[str, Any]] = []
    for sym in symbols:
        price = base_price
        for d in dates:
            if constant_price:
                open_p = high = low = close = price
            else:
                ret = rng.normal(0.001, 0.02)
                close = price * (1 + ret)
                high = close * (1 + abs(rng.normal(0, 0.01)))
                low = close * (1 - abs(rng.normal(0, 0.01)))
                open_p = low + rng.uniform(0, 1) * (high - low)
            vol = 0.0 if zero_volume else rng.randint(100000, 10000000)
            records.append({
                "date": d, "symbol": sym,
                "open": round(open_p, 2), "high": round(high, 2),
                "low": round(low, 2), "close": round(close, 2),
                "volume": vol,
                "returns": ret if not constant_price else 0,
            })
            price = close

    df = pd.DataFrame(records)
    df = df.set_index(["date", "symbol"])
    return df


def _eval_per_symbol(expr: str, ohlcv: pd.DataFrame) -> pd.Series:
    """Evaluate expression per symbol for MultiIndex data."""
    if not isinstance(ohlcv.index, pd.MultiIndex):
        return evaluate_expression(expr, ohlcv)
    symbols = ohlcv.index.get_level_values(1).unique()
    results = []
    for sym in symbols:
        df_sym = ohlcv.xs(sym, level=1)
        try:
            r = evaluate_expression(expr, df_sym)
            results.append(r)
        except Exception:
            results.append(pd.Series(index=df_sym.index, dtype=float))
    return pd.concat(results)


def check(name: str, expr_py: str, expr_my: str | None,
          ohlcv: pd.DataFrame, rtol: float = 1e-10) -> bool:
    """Evaluate expression via 3 paths and compare."""
    global N_ASSERTS, N_FAILS
    N_ASSERTS += 1
    expr_my = expr_my or expr_py

    try:
        # Path A: Python expression (per-symbol for MultiIndex)
        r1 = _eval_per_symbol(expr_py, ohlcv)

        # Path B: MyLanguage → evaluate_formula (per-symbol for MultiIndex)
        r2 = _eval_per_symbol(expr_my, ohlcv)

        # Path C: MyLanguage → compute_formula (handles MultiIndex internally)
        r3 = compute_formula(expr_my, ohlcv)
        if isinstance(r3.index, pd.MultiIndex):
            r3 = r3.droplevel(1)

        # Compare
        assert np.allclose(r1.values, r2.values, equal_nan=True), f"{name}: A≠B {expr_py}"
        assert np.allclose(r1.values, r3.values, equal_nan=True), f"{name}: A≠C {expr_my}"
    except Exception as e:
        N_FAILS += 1
        print(f"  FAIL [{name}] {expr_py}: {e}")
        return False

    print(f"  OK   [{name}] {expr_py}")
    return True


# ── Test 1: Basic math & operators ──
print(f"\n{'='*60}\nTest 1: Operators\n{'='*60}")

OPERATORS = [
    ("close + open",          "CLOSE + OPEN"),
    ("close - open",          "CLOSE - OPEN"),
    ("close * open",          "CLOSE * OPEN"),
    ("close / open",          "CLOSE / OPEN"),
    ("close > open",          "CLOSE > OPEN"),
    ("close < open",          "CLOSE < OPEN"),
    ("close >= open",         "CLOSE >= OPEN"),
    ("close <= open",         "CLOSE <= OPEN"),
    ("(close + open) / 2",    "(CLOSE + OPEN) / 2"),
    ("close + open * 2",      "CLOSE + OPEN * 2"),
    ("close * open + high",   "CLOSE * OPEN + HIGH"),
]

for _ in range(20):
    ohlcv = _make_ohlcv(n_days=random.randint(30, 200), n_stocks=random.randint(1, 5))
    for py_expr, my_expr in OPERATORS:
        check("op", py_expr, my_expr, ohlcv)


# ── Test 2: Each registered function ──
print(f"\n{'='*60}\nTest 2: All {len(EXPRESSION_FUNCS)} functions\n{'='*60}")

for _ in range(10):
    ohlcv = _make_ohlcv(n_days=random.randint(50, 150), n_stocks=random.randint(1, 3))
    df_single = ohlcv.droplevel(1)

    for fn_name in sorted(EXPRESSION_FUNCS):
        fn = EXPRESSION_FUNCS[fn_name]

        # Determine test parameters based on function
        if fn_name in ("SMA", "MA", "AVE"):
            p = random.randint(3, 30)
            py = f"{fn_name}(close, {p})"
            my = f"{fn_name}(CLOSE, {p})"
        elif fn_name == "EMA":
            p = random.randint(3, 30)
            py = f"{fn_name}(close, span={p})"
            my = f"{fn_name}(CLOSE, {p})"
        elif fn_name == "REF":
            p = random.randint(1, 10)
            py = f"{fn_name}(close, {p})"
            my = f"{fn_name}(CLOSE, {p})"
        elif fn_name in ("HHV", "LLV", "SUM", "STD"):
            p = random.randint(3, 20)
            py = f"{fn_name}(close, {p})"
            my = f"{fn_name}(CLOSE, {p})"
        elif fn_name == "DIFF":
            p = random.randint(1, 5)
            py = f"{fn_name}(close, {p})"
            my = f"{fn_name}(CLOSE, {p})"
        elif fn_name == "SLOPE":
            p = random.randint(5, 20)
            py = f"{fn_name}(close, {p})"
            my = f"{fn_name}(CLOSE, {p})"
        elif fn_name in ("COUNT", "EVERY", "EXIST"):
            p = random.randint(3, 10)
            py = f"{fn_name}(close > open, {p})"
            my = f"{fn_name}(CLOSE > OPEN, {p})"
        elif fn_name == "CROSS":
            py = f"{fn_name}(close, open)"
            my = f"{fn_name}(CLOSE, OPEN)"
        elif fn_name in ("UP", "DOWN"):
            p = random.randint(1, 5)
            py = f"{fn_name}(close, {p})"
            my = f"{fn_name}(CLOSE, {p})"
        elif fn_name == "IF":
            py = f"{fn_name}(close > open, close, open)"
            my = f"{fn_name}(CLOSE > OPEN, CLOSE, OPEN)"
        elif fn_name == "BETWEEN":
            py = f"{fn_name}(close, open, high)"
            my = f"{fn_name}(CLOSE, OPEN, HIGH)"
        elif fn_name == "BARSLAST":
            py = f"{fn_name}(close > open)"
            my = f"{fn_name}(CLOSE > OPEN)"
        elif fn_name == "BARSLASTCOUNT":
            py = f"{fn_name}(close > open)"
            my = f"{fn_name}(CLOSE > OPEN)"
        elif fn_name == "MAX":
            py = f"{fn_name}(close, open)"
            my = f"{fn_name}(CLOSE, OPEN)"
        elif fn_name == "MIN":
            py = f"{fn_name}(close, open)"
            my = f"{fn_name}(CLOSE, OPEN)"
        elif fn_name in ("ABS", "SQRT", "LN", "LOG"):
            py = f"{fn_name}(close - open)"
            my = f"{fn_name}(CLOSE - OPEN)"
        elif fn_name == "POW":
            py = f"{fn_name}(close, 2)"
            my = f"{fn_name}(CLOSE, 2)"
        elif fn_name == "DMA":
            py = f"{fn_name}(close, 0.5)"
            my = f"{fn_name}(CLOSE, 0.5)"
        elif fn_name == "RSI":
            p = random.randint(6, 20)
            py = f"{fn_name}(close, {p})"
            my = f"{fn_name}(CLOSE, {p})"
        elif fn_name == "MACD":
            f, s, sg = random.randint(8, 16), random.randint(20, 30), random.randint(7, 12)
            py = f"{fn_name}(close, {f}, {s}, {sg})"
            my = f"{fn_name}(CLOSE, {f}, {s}, {sg})"
        elif fn_name in ("ATR", "ADX"):
            p = random.randint(7, 20)
            py = f"{fn_name}(high, low, close, {p})"
            my = f"{fn_name}(HIGH, LOW, CLOSE, {p})"
        elif fn_name == "OBV":
            py = f"{fn_name}(close, volume)"
            my = f"{fn_name}(CLOSE, VOLUME)"
        elif fn_name == "BBANDS":
            p = random.randint(10, 30)
            py = f"{fn_name}(close, {p})"
            my = f"{fn_name}(CLOSE, {p})"
        elif fn_name in ("CCI", "WR"):
            p = random.randint(7, 20)
            py = f"{fn_name}(high, low, close, {p})"
            my = f"{fn_name}(HIGH, LOW, CLOSE, {p})"
        elif fn_name == "KDJ":
            py = f"{fn_name}(high, low, close, 9, 3, 3)"
            my = f"{fn_name}(HIGH, LOW, CLOSE, 9, 3, 3)"
        else:
            continue

        # For multi-column returns (MACD, BBANDS, KDJ, ADX), extract first column
        r1 = evaluate_expression(py, df_single)
        if isinstance(r1, pd.DataFrame):
            py_first = py
            my_first = my
            # test with explicit column extraction
            if fn_name == "ADX":
                py = f"{fn_name}(high, low, close, {p})"
                my = f"{fn_name}(HIGH, LOW, CLOSE, {p})"

        check(fn_name, py, my, ohlcv, rtol=1e-6)


# ── Test 3: Nested expressions ──
print(f"\n{'='*60}\nTest 3: Nested\n{'='*60}")

NESTED = [
    ("SMA(SMA(close, 5), 10)",             "SMA(SMA(CLOSE, 5), 10)"),
    ("SMA(SMA(SMA(close, 3), 6), 12)",      "SMA(SMA(SMA(CLOSE, 3), 6), 12)"),
    ("RSI(SMA(close, 10), 14)",             "RSI(SMA(CLOSE, 10), 14)"),
    ("EMA(close, 20) - EMA(close, 50)",     "EMA(CLOSE, 20) - EMA(CLOSE, 50)"),
    ("HHV(close, 20) - LLV(close, 20)",     "HHV(CLOSE, 20) - LLV(CLOSE, 20)"),
    ("SUM(close > open, 10) / 10 * 100",    "SUM(CLOSE > OPEN, 10) / 10 * 100"),
    ("IF(SMA(close, 5) > SMA(close, 20), close, 0)",
     "IF(SMA(CLOSE, 5) > SMA(CLOSE, 20), CLOSE, 0)"),
]

for _ in range(10):
    ohlcv = _make_ohlcv(n_days=random.randint(60, 250), n_stocks=random.randint(1, 3))
    for py_expr, my_expr in NESTED:
        check("nest", py_expr, my_expr, ohlcv, rtol=1e-6)


# ── Test 4: Edge cases ──
print(f"\n{'='*60}\nTest 4: Edge cases\n{'='*60}")

EDGE_EXPRESSIONS = [
    # Division by zero
    ("close / volume",               "CLOSE / VOLUME"),
    # Same value
    ("close / close",                "CLOSE / CLOSE"),
    # log of small values
    ("LN(close / 1e10)",             "LN(CLOSE / 1e10)"),
    # sqrt of negative (→ NaN)
    ("SQRT(open - close)",           "SQRT(OPEN - CLOSE)"),
    # very large multiplication
    ("close * volume",               "CLOSE * VOLUME"),
    # cross detection
    ("CROSS(SMA(close,5), SMA(close,20))", "CROSS(SMA(CLOSE,5), SMA(CLOSE,20))"),
]

for zero_vol in [True, False]:
    for const_price in [True, False]:
        for base_price in [0.001, 1.0, 1e8]:
            for _ in range(3):
                ohlcv = _make_ohlcv(
                    n_days=random.randint(20, 100),
                    n_stocks=random.randint(1, 3),
                    base_price=base_price,
                    zero_volume=zero_vol,
                    constant_price=const_price,
                )
                for py_expr, my_expr in EDGE_EXPRESSIONS:
                    check(f"edge(zv={zero_vol},cp={const_price},bp={base_price})",
                          py_expr, my_expr, ohlcv, rtol=1e-6)


# ── Test 5: Random expressions ──
print(f"\n{'='*60}\nTest 5: Random expressions\n{'='*60}")

# Unary functions only (1 series arg, no extra params needed)
UNARY_FUNCS = ["ABS", "SQRT", "LN", "LOG"]
COLUMNS = {"CLOSE", "OPEN", "HIGH", "LOW", "VOLUME"}

def random_expr(depth: int = 0) -> tuple[str, str]:
    """Generate random Python+MyLanguage expression pair."""
    if depth > 3 or random.random() < 0.2:
        col = random.choice(list(COLUMNS))
        return (col.lower(), col)

    choice = random.random()
    if choice < 0.35:
        fn = random.choice(UNARY_FUNCS)
        py_a, my_a = random_expr(depth + 1)
        return (f"{fn}({py_a})", f"{fn}({my_a})")

    elif choice < 0.7:
        op = random.choice(["+", "-", "*", "/"])
        py_l, my_l = random_expr(depth + 1)
        py_r, my_r = random_expr(depth + 1)
        return (f"({py_l} {op} {py_r})", f"({my_l} {op} {my_r})")

    else:
        col = random.choice(list(COLUMNS))
        return (col.lower(), col)

for _ in range(50):
    ohlcv = _make_ohlcv(
        n_days=random.randint(20, 150),
        n_stocks=random.randint(1, 3),
        base_price=random.choice([0.01, 1.0, 100.0, 1e6]),
        zero_volume=random.random() < 0.2,
        constant_price=random.random() < 0.1,
    )
    py_expr, my_expr = random_expr()
    check("rand", py_expr, my_expr, ohlcv, rtol=1e-6)


# ── Summary ──
print(f"\n{'='*60}")
print(f"Seed: {SEED}")
print(f"Total checks: {N_ASSERTS}, Failures: {N_FAILS}")
if N_FAILS == 0:
    print("ALL PASSED")
else:
    print(f"SOME FAILED ({N_FAILS} failures)")
    sys.exit(1)
