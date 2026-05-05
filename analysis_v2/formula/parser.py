"""MyLanguage formula parser — recursive descent parser."""
from __future__ import annotations

from typing import Any


class FormulaNode:
    """AST node for formula expressions."""

    def __init__(self, node_type: str, value: Any = None, children: list | None = None):
        self.node_type = node_type
        self.value = value
        self.children = children or []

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


def parse(tokens: list[tuple[str, str]]) -> FormulaNode:
    """Parse token list into AST.

    Grammar:
        expr   → term (('+' | '-') term)*
        term   → factor (('*' | '/') factor)*
        factor → NUMBER | COLUMN | FUNC '(' expr (',' expr)* ')' | '(' expr ')'
    """
    pos = [0]

    def peek() -> tuple[str, str] | None:
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def consume(expected: str | None = None) -> tuple[str, str]:
        t = peek()
        if t is None:
            raise ValueError("Unexpected end of expression")
        if expected and t[0] != expected:
            raise ValueError(f"Expected {expected}, got {t[0]}({t[1]})")
        pos[0] += 1
        return t

    def parse_expr() -> FormulaNode:
        left = parse_term()
        while peek() and peek()[0] == "OP" and peek()[1] in ("+", "-"):
            op = consume()[1]
            right = parse_term()
            left = FormulaNode("op", op, [left, right])
        return left

    def parse_term() -> FormulaNode:
        left = parse_factor()
        while peek() and peek()[0] == "OP" and peek()[1] in ("*", "/"):
            op = consume()[1]
            right = parse_factor()
            left = FormulaNode("op", op, [left, right])
        return left

    def parse_factor() -> FormulaNode:
        t = peek()
        if t is None:
            raise ValueError("Unexpected end of expression")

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
            return node

        raise ValueError(f"Unexpected token: {t}")

    result = parse_expr()
    if pos[0] < len(tokens):
        remaining = tokens[pos[0]:]
        raise ValueError(f"Unexpected tokens after expression: {remaining}")
    return result
