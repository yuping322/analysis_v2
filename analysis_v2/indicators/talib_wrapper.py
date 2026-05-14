"""
TA-Lib 通用封装器

自动将 TA-Lib 所有函数包装为 pandas 友好的接口:
- 所有函数以 talib_ 前缀导出
- 输入支持 DataFrame (自动提取 OHLCV 列) 或 Series
- 输出统一返回 pandas Series 或 Series 元组
- 保留原始索引
"""

from __future__ import annotations

try:
    import talib
    import talib.abstract

    _TALIB_AVAILABLE = True
except ImportError:
    _TALIB_AVAILABLE = False
    import logging

    logging.getLogger(__name__).debug(
        "TA-Lib not installed, talib_wrapper functions will not be available"
    )
from functools import lru_cache, wraps

import numpy as np
import pandas as pd

__all__ = []


def _wrap_result(result, index):
    """将 TA-Lib 输出包装为 pandas Series"""
    if index is None:
        return result

    if isinstance(result, dict):
        # abstract 返回 dict 格式 (多输出)
        return tuple(pd.Series(v, index=index, name=k) for k, v in result.items())

    if isinstance(result, pd.DataFrame):
        # 多输出 DataFrame
        return tuple(result[col] for col in result.columns)

    if isinstance(result, pd.Series):
        return result

    if isinstance(result, np.ndarray):
        if result.ndim == 1:
            return pd.Series(result, index=index)
        return tuple(
            pd.Series(result[:, i], index=index) for i in range(result.shape[1])
        )

    return result


@lru_cache(maxsize=128)
def _get_talib_function(func_name: str):
    return talib.abstract.Function(func_name)


def create_wrapper(func_name):
    """创建通用 TA-Lib 包装器"""

    @wraps(getattr(talib, func_name))
    def wrapper(
        data: pd.DataFrame | pd.Series | np.ndarray, **kwargs
    ) -> pd.Series | tuple:
        index = None
        if isinstance(data, (pd.Series, pd.DataFrame)):
            index = data.index

        try:
            abstract_func = _get_talib_function(func_name)

            # 调用 abstract 函数 (自动处理 DataFrame/Series)
            result = abstract_func(data, **kwargs)

            return _wrap_result(result, index)

        except Exception as e:
            raise type(e)(f"talib_{func_name} error: {e}") from e

    wrapper.__name__ = f"talib_{func_name}"
    wrapper.__doc__ = (
        f"TA-Lib {func_name} wrapper\n\nOriginal: {getattr(talib, func_name).__doc__}"
    )

    return wrapper


# ==================== 动态生成所有 talib_xxx 函数 ====================

if _TALIB_AVAILABLE:
    # 获取所有 TA-Lib 函数名 (排除内部函数和常量)
    _talib_functions = [
        name
        for name in dir(talib)
        if not name.startswith("_")
        and callable(getattr(talib, name))
        and "talib" in str(getattr(talib, name).__module__)
    ]

    for _func_name in _talib_functions:
        _wrapped_name = f"talib_{_func_name}"
        _wrapped_func = create_wrapper(_func_name)
        globals()[_wrapped_name] = _wrapped_func
        __all__.append(_wrapped_name)
        del _wrapped_name, _wrapped_func

    if _talib_functions:
        del _func_name
    del _talib_functions
