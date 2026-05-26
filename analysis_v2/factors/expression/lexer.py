"""MyLanguage formula lexer — tokenize formula expressions."""

from __future__ import annotations

import re

FUNCTIONS = {
    "REF",
    "SMA",
    "EMA",
    "HHV",
    "LLV",
    "SUM",
    "AVE",
    "STD",
    "RSI",
    "MACD",
    "BBANDS",
    "ADX",
    "ATR",
    "MAX",
    "MIN",
    "ABS",
    "POW",
    "SQRT",
    "LOG",
    "MA",
    "DMA",
    "DIFF",
    "SLOPE",
    "COUNT",
    "EVERY",
    "EXIST",
    "CROSS",
    "UP",
    "DOWN",
    "IF",
    "BETWEEN",
    "BARSLAST",
    "BARSLASTCOUNT",
    "LN",
    "OBV",
    "CCI",
    "KDJ",
    "WR",
    "WMA",
    "TS_MEAN",
    "TS_SUM",
    "TS_STD",
    "TS_MAX",
    "TS_MIN",
    "TS_RANK",
    # 扩展时序
    "TS_SHIFT",
    "TS_DELTA",
    "TS_PRODUCT",
    "PRODUCT",
    "DECAY_LINEAR",
    "TS_AV_DIFF",
    "TS_ZSCORE",
    "TS_ARGMAX",
    "TS_ARGMIN",
    "TS_CORR",
    "TS_COV",
    # 截面
    "RANK",
    "ZSCORE",
    # 元素
    "SIGN",
    "EXP",
    "TANH",
    "SIGMOID",
    "SCALE",
    # 二元 / 特殊
    "SIGN_POWER",
    "CLIP",
    "WHERE",
    "TRADE_WHEN",
    # Bollinger 快捷
    "BOLL_UPPER",
    "BOLL_LOWER",
    "BOLL_MID",
    # 特殊变量
    "ADV",
}

TOKEN_SPEC = [
    ("NUMBER", r"\d+(\.\d*)?([eE][+\-]?\d+)?"),
    ("FUNC", "|".join(rf"\b{fn}\b" for fn in sorted(FUNCTIONS, key=len, reverse=True))),
    ("COLUMN", r"[A-Z_][A-Z_0-9]*"),
    ("OP", r">=|<=|==|!=|&&|\|\||[+\-*/<>!&|]"),
    ("COMMA", r","),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("WS", r"\s+"),
    ("MISMATCH", r"."),
]

TOKEN_RE = re.compile(
    "|".join(f"(?P<{name}>{pattern})" for name, pattern in TOKEN_SPEC)
)


def tokenize(expression: str) -> list[tuple[str, str]]:
    """Tokenize a MyLanguage formula expression.

    Args:
        expression: Formula string (case-insensitive — will be normalized to uppercase)

    Returns:
        List of (token_type, token_value) tuples
    """
    expression = expression.upper()
    tokens: list[tuple[str, str]] = []
    for match in TOKEN_RE.finditer(expression):
        kind = match.lastgroup
        value = match.group()
        if kind == "WS":
            continue
        if kind == "MISMATCH":
            raise ValueError(f"Unexpected character: {value!r}")
        tokens.append((kind, value))
    return tokens
