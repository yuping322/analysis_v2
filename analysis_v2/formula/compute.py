"""MyLanguage formula evaluator — compute formula results against OHLCV data.

委托统一求值器完成实际计算，本模块只保留 MultiIndex 数据归一化逻辑。
"""
from __future__ import annotations

import pandas as pd

from .compiler import compile_formula
from ..expression.evaluator import evaluate_expression


def compute_formula(expression: str, ohlcv: pd.DataFrame) -> pd.Series:
    """Compile and evaluate a formula against OHLCV data.

    MyLanguage 公式先编译为 AST，再翻译为 Python 表达式，
    由统一求值器 evaluate_expression 完成实际计算。

    对于 MultiIndex (date, symbol) 输入的复杂数据：
    - 单股票：直接求值
    - 多股票：逐股票拆解后求值再拼接

    Args:
        expression: MyLanguage formula string
        ohlcv: MultiIndex (date, symbol) DataFrame with OHLCV columns

    Returns:
        Series of computed factor values
    """
    ast = compile_formula(expression)
    python_expr = ast.to_python()

    if isinstance(ohlcv.index, pd.MultiIndex):
        symbols = ohlcv.index.get_level_values(1).unique()
        if len(symbols) == 1:
            return evaluate_expression(python_expr, ohlcv.droplevel(1))
        results = []
        for sym in symbols:
            df_sym = ohlcv.xs(sym, level=1)
            try:
                r = evaluate_expression(python_expr, df_sym)
                results.append(r)
            except Exception:
                results.append(pd.Series(index=df_sym.index, dtype=float))
        return pd.concat(results)
    return evaluate_expression(python_expr, ohlcv)
