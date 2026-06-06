"""expression_bank — alpha_lab 算子集合与种子表达式。"""

from __future__ import annotations

UNARY_OPS = [
    "log",
    "sqrt",
    "abs",
    "rank",
    "zscore",
    "sign",
    "neg",
    "inv",
]

ROLLING_OPS = [
    "sma",
    "ema",
    "std",
    "rsi",
    "macd",
    "momentum",
    "roc",
    "skew",
    "kurt",
    "min",
    "max",
    "delta",
    "boll",
]

BINARY_OPS = ["+", "-", "*", "/"]

ALLOWED_WINDOWS = [3, 5, 10, 20, 30, 60, 120, 240]


SEED_EXPRESSIONS: list[str] = [
    "rank(close)",
    "-rank(market_cap)",
    "rank(roc(close, 20))",
    "-rank(volatility_20)",
    "rank(cash_flow_to_price_ratio)",
    "rank(roe_ttm)",
    "-rank(book_to_price_ratio)",
    "zscore(roc(close, 60))",
    "rank(sma(close, 20) - sma(close, 60))",
    "rank(std(close, 20))",
    "-rank(turnover_volatility)",
    "rank(net_profit_ttm / market_cap)",
    "rank(ema(close, 12) - ema(close, 26))",
    "rank(skew(close, 20))",
    "-rank(kurt(close, 20))",
    "rank(macd(close))",
    "rank(rsi(close, 14))",
    "rank(momentum(close, 20))",
    "rank(net_operate_cash_flow_to_operate_income)",
    "rank(operating_profit_to_operating_revenue)",
]


def seed_expressions() -> list[str]:
    """返回种子表达式列表。"""
    return list(SEED_EXPRESSIONS)


__all__ = [
    "ALLOWED_WINDOWS",
    "BINARY_OPS",
    "ROLLING_OPS",
    "SEED_EXPRESSIONS",
    "UNARY_OPS",
    "seed_expressions",
]
