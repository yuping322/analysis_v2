"""F — 因子声明 API 命名空间。

提供 inputs 声明辅助函数和 panel 级计算算子引用。
"""

from __future__ import annotations


class _F:
    """命名空间，挂载 inputs 声明函数和算子引用。"""

    # ── inputs 声明 ──
    @staticmethod
    def ohlcv(field: str) -> tuple[str, str, str]:
        """声明需要 ohlcv 字段."""
        return ("ohlcv", field, "qfq")

    @staticmethod
    def financial(table: str, cols: list[str] | None = None) -> dict:
        """声明需要财务数据."""
        return {"table": table, "cols": cols or []}

    @staticmethod
    def index(field: str) -> tuple[str, str]:
        """声明需要指数数据."""
        return ("index", field)


F = _F()
