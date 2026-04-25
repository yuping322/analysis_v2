"""
因子工厂 — 快速将任意指标函数注册为因子

三种使用方式:
    1. register_factor() — 装饰器/函数，注册到 FactorRegistry
    2. create_factor()   — 工厂函数，即时创建因子实例（无需注册）
    3. IndicatorFactor   — 通用因子类，手动实例化

示例:
    # 方式1: 一行注册 talib 因子
    register_factor("rsi_14", talib_RSI, inputs=["close"],
                    params={"timeperiod": 14}, aliases=["RSI"])

    # 方式2: 一行注册手写函数
    def my_zscore(df):
        return (df["close"] - df["close"].mean()) / df["close"].std()
    register_factor("my_zscore", my_zscore, inputs=["close"])

    # 方式3: 工厂函数即时使用（无需注册）
    factor = create_factor("talib_RSI", params={"timeperiod": 14})
    result = factor.compute("000001.XSHE")

    # 方式4: 批量注册 talib 全量
    register_all_talib(category="talib")
"""

from __future__ import annotations

import inspect
from typing import Optional, List, Dict, Any, Callable, Union

import pandas as pd

from .base import FactorBase, FactorRegistry
from ..data.fetcher import get_ohlcv

# ── 列提取映射 ──────────────────────────────────────────────────

_COLS: Dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "close":  lambda df: df["close"],
    "open":   lambda df: df["open"],
    "high":   lambda df: df["high"],
    "low":    lambda df: df["low"],
    "volume": lambda df: df["volume"],
    "amount": lambda df: df["amount"],
}


# ── 通用因子类 ──────────────────────────────────────────────────

class IndicatorFactor(FactorBase):
    """将任意可调用对象包装为因子。"""

    def __init__(
        self,
        name: str,
        func: Callable,
        inputs: Optional[List[str]] = None,
        params: Optional[Dict[str, Any]] = None,
        output_names: Optional[List[str]] = None,
        category: str = "technical",
        description: str = "",
        default_count: int = 100,
    ):
        self.name = name
        self.category = category
        self.description = description
        self._func = func
        self._inputs = inputs or ["close"]
        self._params = params or {}
        self._output_names = output_names or ["value"]
        self._default_count = default_count

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        **kwargs,
    ) -> Union[pd.Series, pd.DataFrame]:
        df = get_ohlcv(symbol, end_date=end_date, count=count or self._default_count)
        if df.empty:
            return (
                pd.Series(dtype=float)
                if len(self._output_names) == 1
                else pd.DataFrame()
            )

        # 合并固定参数 + 运行时参数（运行时优先）
        params = {**self._params, **kwargs}

        # 按 inputs 提取列作为位置参数
        args = [_COLS[c](df) for c in self._inputs]
        result = self._func(*args, **params)

        # 单输出
        if len(self._output_names) == 1:
            return (
                result
                if isinstance(result, pd.Series)
                else pd.Series(result, index=df.index, name=self._output_names[0])
            )

        # 多输出 (tuple / dict)
        if isinstance(result, tuple):
            return pd.DataFrame(dict(zip(self._output_names, result)))
        if isinstance(result, dict):
            return pd.DataFrame(
                {self._output_names[i]: v for i, v in enumerate(result.values())}
            )
        return result


# ── 注册装饰器 / 函数 ──────────────────────────────────────────

def register_factor(
    name: str,
    func: Callable,
    inputs: Optional[List[str]] = None,
    params: Optional[Dict[str, Any]] = None,
    output_names: Optional[List[str]] = None,
    aliases: Optional[List[str]] = None,
    category: str = "technical",
    description: str = "",
    default_count: int = 100,
) -> IndicatorFactor:
    """
    将任意函数注册为因子。

    Args:
        name:         因子唯一标识
        func:         指标计算函数（接收 Series 或 DataFrame）
        inputs:       需要的 OHLCV 列，如 ["close"] / ["high", "low", "close"]
        params:       传给 func 的固定参数，如 {"timeperiod": 14}
        output_names: 输出列名，单输出 ["value"]，多输出 ["dif", "dea", "hist"]
        aliases:      别名列表
        category:     分类
        description:  描述
        default_count: 默认获取的 K 线根数

    Returns:
        IndicatorFactor 实例（已注册到 FactorRegistry）
    """
    factor = IndicatorFactor(
        name=name,
        func=func,
        inputs=inputs,
        params=params,
        output_names=output_names,
        category=category,
        description=description,
        default_count=default_count,
    )
    FactorRegistry._factors[name] = factor
    if aliases:
        for a in aliases:
            FactorRegistry._aliases[a.lower()] = name
    return factor


# ── 工厂函数 ────────────────────────────────────────────────────

def create_factor(
    name: Optional[str] = None,
    func: Optional[Callable] = None,
    inputs: Optional[List[str]] = None,
    params: Optional[Dict[str, Any]] = None,
    output_names: Optional[List[str]] = None,
    category: str = "technical",
    description: str = "",
    default_count: int = 100,
) -> FactorBase:
    """
    统一因子创建工厂。

    优先级:
        1. 已注册因子（name 在 FactorRegistry 中）
        2. talib 因子（name 以 talib_ 开头，自动从 indicators 导入）
        3. 自定义函数（func 可调用）

    Args:
        name:   因子名称（已注册名 或 talib_ 前缀名）
        func:   自定义函数（当 name 未注册且非 talib 时使用）
        inputs: OHLCV 列名列表
        params: 固定参数
        output_names: 输出列名
        category:     分类
        description:  描述
        default_count: 默认 K 线根数

    Returns:
        FactorBase 实例

    Examples:
        # 已注册因子
        f = create_factor("ma_5")

        # talib 因子（自动解析）
        f = create_factor("talib_RSI", params={"timeperiod": 14})

        # 自定义函数
        f = create_factor("my_factor", func=my_func, inputs=["close"])
    """
    # 1. 已注册
    if name:
        registered = FactorRegistry.get(name)
        if registered is not None:
            return registered

    # 2. talib 自动解析
    if name and name.lower().startswith("talib_"):
        return _create_talib_factor(
            name, inputs, params, output_names, category, description, default_count
        )

    # 3. 自定义函数
    if func is not None:
        return _create_custom_factor(
            name, func, inputs, params, output_names, category, description, default_count
        )

    raise ValueError(
        "必须提供已注册 name、talib_ 前缀 name、或 func 参数"
    )


def _create_talib_factor(
    name: str,
    inputs: Optional[List[str]],
    params: Optional[Dict[str, Any]],
    output_names: Optional[List[str]],
    category: str,
    description: str,
    default_count: int,
) -> IndicatorFactor:
    """从 talib 函数名自动创建因子。"""
    from ..indicators import talib_wrapper

    raw = name
    if raw.lower().startswith("talib_"):
        raw = raw[6:]

    # 尝试 talib_<NAME> 或 talib_<Name> 形式
    wrapper_name = f"talib_{raw}"
    indicator = getattr(talib_wrapper, wrapper_name, None)
    if indicator is None:
        # 尝试大写
        wrapper_name = f"talib_{raw.upper()}"
        indicator = getattr(talib_wrapper, wrapper_name, None)

    if indicator is None:
        raise ValueError(f"talib 不支持函数: {raw}（尝试了 {wrapper_name}）")

    # 自动推断 inputs
    if inputs is None:
        inputs = _infer_talib_inputs(raw)

    return IndicatorFactor(
        name=name,
        func=indicator,
        inputs=inputs,
        params=params,
        output_names=output_names,
        category=category,
        description=description,
        default_count=default_count,
    )


def _create_custom_factor(
    name: Optional[str],
    func: Callable,
    inputs: Optional[List[str]],
    params: Optional[Dict[str, Any]],
    output_names: Optional[List[str]],
    category: str,
    description: str,
    default_count: int,
) -> IndicatorFactor:
    """包装自定义函数为因子，自动检测函数签名。"""
    sig = inspect.signature(func)
    n = len(sig.parameters)

    if n == 1:
        # func(ohlcv_df) → 自动加载数据后调用
        def wrapper(symbol, end_date=None, count=None, **kw):
            df = get_ohlcv(symbol, end_date=end_date, count=count or default_count)
            return func(df, **kw)

        return IndicatorFactor(
            name=name or func.__name__,
            func=wrapper,
            inputs=["close"],
            params=params,
            output_names=output_names,
            category=category,
            description=description,
            default_count=default_count,
        )

    # 其他签名 → 直接作为 func，通过 inputs 提取列
    return IndicatorFactor(
        name=name or func.__name__,
        func=func,
        inputs=inputs,
        params=params,
        output_names=output_names,
        category=category,
        description=description,
        default_count=default_count,
    )


# ── talib 列推断 ────────────────────────────────────────────────

_HL_ONLY = {"AROON", "AROONOSC", "MEDPRICE", "MIDPRICE", "MINUS_DM", "PLUS_DM"}
_HLC = {
    "ADX", "ADXR", "DX", "PLUS_DI", "MINUS_DI",
    "WILLR", "CCI", "TYPPRICE", "WCLPRICE", "ACCBANDS",
    "TRANGE", "ATR", "NATR", "STOCH", "STOCHF",
}
_HLCV = {"MFI", "AD", "ADOSC"}
_OHLC = {"AVGPRICE"}
_OC = {"IMI"}
_CV = {"OBV"}

def _infer_talib_inputs(func_name: str) -> List[str]:
    """根据 talib 函数名推断需要的 OHLCV 列。"""
    upper = func_name.upper()
    if upper in _HL_ONLY:
        return ["high", "low"]
    if upper in _HLCV:
        return ["high", "low", "close", "volume"]
    if upper in _HLC:
        return ["high", "low", "close"]
    if upper in _OHLC:
        return ["open", "high", "low", "close"]
    if upper in _OC:
        return ["open", "close"]
    if upper in _CV:
        return ["close", "volume"]
    return ["close"]


# ── 批量注册 ────────────────────────────────────────────────────

def register_all_talib(
    category: str = "talib",
    skip: Optional[List[str]] = None,
    default_count: int = 100,
) -> List[str]:
    """
    批量注册 talib 全部函数为因子。

    Args:
        category:     分类名
        skip:         跳过的函数名列表（如 K 线形态、数学函数）
        default_count: 默认 K 线根数

    Returns:
        已注册的因子名列表
    """
    from ..indicators import talib_wrapper

    skip_set = set(skip or [])
    registered = []

    for wrapper_name in talib_wrapper.__all__:
        raw = wrapper_name.replace("talib_", "")
        # 支持 skip 中带或不带 talib_ 前缀
        if raw in skip_set or wrapper_name in skip_set:
            continue
        # 默认跳过 K 线形态和 stream_ 函数
        if "CDL" in wrapper_name or wrapper_name.startswith("talib_stream_"):
            continue

        inputs = _infer_talib_inputs(raw)
        register_factor(
            name=wrapper_name,
            func=getattr(talib_wrapper, wrapper_name),
            inputs=inputs,
            category=category,
            default_count=default_count,
        )
        registered.append(wrapper_name)

    return registered
