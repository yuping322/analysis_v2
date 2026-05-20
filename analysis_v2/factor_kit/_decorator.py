"""@factor 装饰器 — 声明式因子注册。

将纯函数自动包装为 FactorBase 子类并注册到 FactorRegistry。
"""

from __future__ import annotations

import inspect
import logging
from functools import wraps
from typing import Any

logger = logging.getLogger(__name__)


def factor(
    name: str,
    category: str = "custom",
    inputs: dict | None = None,
    history: int = 0,
    expression: str | None = None,
    deps: tuple[str, ...] | None = None,
    output_dtype: str = "float32",
    description: str = "",
):
    """装饰器：声明式因子注册。

    Args:
        name: 因子名称
        category: 类别
        inputs: 输入字段声明（由 F.ohlcv / F.financial 等生成）
        history: 需要的最小历史天数
        expression: 表达式（mining 产物），与函数体二选一
        deps: 依赖的其他因子
        output_dtype: 输出类型
        description: 描述
    """
    if deps is None:
        deps = ()

    def decorator(func):
        from ..factors.base import FactorBase, FactorRegistry

        _history = history
        _inputs = inputs or {}
        _expression = expression
        _deps = deps
        _output_dtype = output_dtype
        _description = description or func.__doc__ or ""

        class _DeclaredFactor(FactorBase):
            name = name
            category = category
            description = _description
            min_history = _history
            expression = _expression

            def compute(self, symbol, end_date=None, **kwargs):
                count = kwargs.get("count")
                fetch_count = max(count + 30, _history + 60) if count else _history + 60
                df = self.data_source.get_stock_daily(
                    symbol, end_date=end_date, count=fetch_count, adjust="qfq"
                )
                if df.empty:
                    return pd.Series(dtype=float)
                if _expression:
                    from ..evaluator import evaluate_expression
                    ctx = _build_context(df)
                    val = evaluate_expression(_expression, ctx)
                    return _trim(val, count)
                result = func(df)
                return _trim(result, count) if isinstance(result, pd.Series) else result

            def batch_input_map(self):
                return _inputs

        # 注册到 Registry
        try:
            FactorRegistry.register(_DeclaredFactor)
            logger.debug("Registered declared factor: %s", name)
        except Exception:
            logger.warning("Failed to register declared factor: %s", name, exc_info=True)

        return _DeclaredFactor

    return decorator


def _build_context(df):
    """为表达式求值构建上下文。"""
    import pandas as pd
    ctx = {}
    for col in df.columns:
        ctx[col] = df[col]
        ctx[col.upper()] = df[col]
    return ctx


def _trim(result, count):
    import pandas as pd
    if count is not None and isinstance(result, pd.Series):
        return result.tail(count) if len(result) > count else result
    return result


import pandas as pd  # noqa: E402
