"""MyLanguage formula parser — recursive descent parser."""

from __future__ import annotations

from typing import Any


class FormulaNode:
    """AST node for formula expressions."""

    def __init__(self, node_type: str, value: Any = None, children: list | None = None):
        self.node_type = node_type
        self.value = value
        self.children = children or []

    _OP_MAP = {
        "&&": "&",
        "||": "|",
        ">": ">",
        "<": "<",
        ">=": ">=",
        "<=": "<=",
        "==": "==",
        "!=": "!=",
        "+": "+",
        "-": "-",
        "*": "*",
        "/": "/",
    }

    _COLUMN_MAP = {
        "CLOSE": "close",
        "OPEN": "open",
        "HIGH": "high",
        "LOW": "low",
        "VOLUME": "volume",
        "AMOUNT": "amount",
    }

    def to_python(self) -> str:
        """将 MyLanguage AST 转换为 Python 表达式字符串。"""
        import math

        if self.node_type == "number":
            v = self.value
            # Bug 9: 非有限值（NaN/inf/-inf）转 'nan'/'inf'/'-inf' 字符串，
            # 避免 int(NaN) 抛 ValueError
            if isinstance(v, float) and not math.isfinite(v):
                return repr(v)
            return str(int(v)) if v == int(v) else str(v)
        if self.node_type == "column":
            return self._COLUMN_MAP.get(self.value, self.value.lower())
        if self.node_type == "func":
            args = ", ".join(c.to_python() for c in self.children)
            return f"{self.value}({args})"
        if self.node_type == "op":
            left = self.children[0].to_python()
            right = self.children[1].to_python()
            op = self._OP_MAP.get(self.value, self.value)
            return f"({left} {op} {right})"
        if self.node_type == "unary_op":
            return f"-({self.children[0].to_python()})"
        return self.value

    def __repr__(self):
        if self.node_type == "column":
            return f"Column({self.value})"
        if self.node_type == "number":
            return f"Num({self.value})"
        if self.node_type == "func":
            args = ", ".join(repr(c) for c in self.children)
            return f"{self.value}({args})"
        if self.node_type == "op":
            left = repr(self.children[0]) if len(self.children) > 0 else "?"
            right = repr(self.children[1]) if len(self.children) > 1 else "?"
            return f"({left} {self.value} {right})"
        return f"{self.node_type}({self.value})"


_COMPARE_OPS = {">", "<", ">=", "<=", "==", "!="}
_ARITH_OPS = {"+", "-"}
_TERM_OPS = {"*", "/"}


def parse(tokens: list[tuple[str, str]]) -> FormulaNode:
    """Parse token list into AST.

    Grammar:
        expr       → compare
        compare    → arith_expr (('>' | '<' | '>=' | '<=' | '==' | '!=') arith_expr)*
        arith_expr → term (('+' | '-') term)*
        term       → factor (('*' | '/') factor)*
        factor     → NUMBER | COLUMN | FUNC '(' expr (',' expr)* ')' | '(' expr ')'
    """
    pos = [0]

    def peek() -> tuple[str, str] | None:
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def consume(expected: str | None = None) -> tuple[str, str]:
        t = peek()
        if t is None:
            msg = "Unexpected end of expression"
            raise ValueError(msg)
        if expected and t[0] != expected:
            raise ValueError(f"Expected {expected}, got {t[0]}({t[1]})")
        pos[0] += 1
        return t

    def parse_expr() -> FormulaNode:
        return parse_compare()

    def parse_compare() -> FormulaNode:
        left = parse_arith()
        while peek() and peek()[0] == "OP" and peek()[1] in _COMPARE_OPS:
            op = consume()[1]
            right = parse_arith()
            left = FormulaNode("op", op, [left, right])
        return left

    def parse_arith() -> FormulaNode:
        left = parse_term()
        while peek() and peek()[0] == "OP" and peek()[1] in _ARITH_OPS:
            op = consume()[1]
            right = parse_term()
            left = FormulaNode("op", op, [left, right])
        return left

    def parse_term() -> FormulaNode:
        left = parse_factor()
        while peek() and peek()[0] == "OP" and peek()[1] in _TERM_OPS:
            op = consume()[1]
            right = parse_factor()
            left = FormulaNode("op", op, [left, right])
        return left

    def parse_factor() -> FormulaNode:
        t = peek()
        if t is None:
            msg = "Unexpected end of expression"
            raise ValueError(msg)

        if t[0] == "OP" and t[1] == "-":
            consume()
            operand = parse_factor()
            return FormulaNode("unary_op", "UMINUS", [operand])

        if t[0] == "NUMBER":
            consume()
            return FormulaNode("number", float(t[1]))

        if t[0] == "COLUMN":
            consume()
            return FormulaNode("column", t[1])

        if t[0] == "FUNC":
            func_name = consume()[1]
            consume("LPAREN")
            args = []
            while peek() and peek()[0] != "RPAREN":
                if args:
                    consume("COMMA")
                args.append(parse_expr())
            consume("RPAREN")
            return FormulaNode("func", func_name, args)

        if t[0] == "LPAREN":
            consume()
            node = parse_expr()
            if peek() and peek()[0] == "RPAREN":
                consume()
            else:
                raise ValueError(
                    f"Missing closing parenthesis at token position {pos[0]}"
                )
            return node

        raise ValueError(f"Unexpected token: {t}")

    result = parse_expr()
    if pos[0] < len(tokens):
        remaining = tokens[pos[0] :]
        raise ValueError(f"Unexpected tokens after expression: {remaining}")
    return result
