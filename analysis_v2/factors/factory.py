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
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ..core.config import DEFAULT_COUNT
from .base import FactorBase, FactorRegistry

# ── 列提取映射 ──────────────────────────────────────────────────

_COLS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "close": lambda df: df["close"],
    "open": lambda df: df["open"],
    "high": lambda df: df["high"],
    "low": lambda df: df["low"],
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
        inputs: list[str] | None = None,
        params: dict[str, Any] | None = None,
        output_names: list[str] | None = None,
        category: str = "talib",
        description: str = "",
        detail: str = "",
        default_count: int = DEFAULT_COUNT,
    ):
        self.name = name
        self.category = category
        self.description = description
        self.detail = detail
        self._func = func
        self._inputs = inputs or ["close"]
        self._params = params or {}
        self._output_names = output_names or ["value"]
        self._default_count = default_count

    @property
    def params(self) -> dict[str, Any]:
        """返回因子可调参数"""
        return self._params

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int | None = None,
        **kwargs,
    ) -> pd.Series | pd.DataFrame:
        # 获取数据：多取50天用于预热，避免技术指标产生NaN
        # 如果指定了count，至少取 count + 50（用于预热）
        # 如果未指定count，使用 default_count（如果为None则用DEFAULT_COUNT）
        if count is not None:
            fetch_count = max(count + 50, self._default_count or DEFAULT_COUNT)
        else:
            fetch_count = self._default_count or DEFAULT_COUNT
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count
        )
        if df.empty:
            return pd.Series(dtype=float)

        # 部分数据源不提供 high/low，talib BETA/CORREL 等需要 high/low 列
        if "high" not in df.columns:
            df["high"] = df["close"]
        if "low" not in df.columns:
            df["low"] = df["close"]

        # 合并固定参数 + 运行时参数（运行时优先）
        params = {**self._params, **kwargs}

        # 检测 talib 包装器: 其签名为 wrapper(data, **kwargs)，需要传入完整 DataFrame
        # 注意: wraps 会复制原始函数签名，所以检查函数名是否以 talib_ 开头
        if self._func.__name__.startswith("talib_"):
            result = self._func(df, **params)
        else:
            args = [_COLS[c](df) for c in self._inputs]
            result = self._func(*args, **params)

        # 如果未指定count，裁剪结果到DEFAULT_COUNT（排除warmup NaN）
        # 如果指定了count，裁剪到count
        target_count = count if count is not None else DEFAULT_COUNT
        if isinstance(result, pd.Series):
            if len(result) > target_count:
                result = result.tail(target_count)
            return result
        if isinstance(result, pd.DataFrame):
            if len(result) > target_count:
                result = result.tail(target_count)
            return result
        if isinstance(result, tuple):
            df_result = pd.DataFrame(
                dict(zip(self._output_names, result, strict=False)), index=df.index
            )
            if len(df_result) > target_count:
                df_result = df_result.tail(target_count)
            return df_result
        if isinstance(result, dict):
            df_result = pd.DataFrame(
                {self._output_names[i]: v for i, v in enumerate(result.values())},
                index=df.index,
            )
            if len(df_result) > target_count:
                df_result = df_result.tail(target_count)
            return df_result
        return pd.Series(result, index=df.index, name=self._output_names[0])

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """批量计算：使用共享 PanelContext 避免逐只 get_stock_daily。"""
        if _ctx is None:
            return super().compute_batch(
                symbols,
                end_date=end_date,
                serial=serial,
                start_date=start_date,
                **kwargs,
            )
        return self._compute_batch_from_panel(
            _ctx, symbols, end_date, start_date, **kwargs
        )

    def _compute_batch_from_panel(
        self,
        _lazy_ctx: object,
        symbols: list[str],
        end_date: str | None,
        start_date: str | None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        利用共享 PanelContext 的数据逐组计算因子值。
        talib 单输出因子走纯 numpy 路径（快）；多输出/非 talib 回退到逐只 compute。
        """
        from analysis_v2.factors._panel_ctx import get_group_labels as _get_group_labels
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        # 只透传 get_or_create_ctx 实际需要的 kwarg，避免内部参数
        # （如 data_source）与位置参数产生冲突
        _ctx_kwargs = {}
        for _k in (
            "count",
            "include_financial",
            "include_valuation",
            "include_broadcast",
            "include_events",
            "include_industry",
            "include_analyst",
        ):
            if _k in kwargs:
                _ctx_kwargs[_k] = kwargs[_k]
        ctx = get_or_create_ctx(
            _lazy_ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **_ctx_kwargs,
        )
        panel = ctx.daily
        if panel.empty:
            return pd.DataFrame()

        # ── MultiIndex columns (wide format) → fall back ──
        if isinstance(panel.columns, pd.MultiIndex):
            return super().compute_batch(
                symbols, end_date=end_date, serial=True, start_date=start_date, **kwargs
            )

        # ── 非 talib 因子回退 ──
        raw_fn = getattr(self._func, "__wrapped__", None)
        if raw_fn is None or "talib" not in getattr(raw_fn, "__module__", ""):
            return super().compute_batch(
                symbols, end_date=end_date, serial=True, start_date=start_date, **kwargs
            )

        # ── talib 向量化路径：单输出/多输出统一处理 ──
        col_map: dict[str, np.ndarray] = {}
        for c in ("close", "open", "high", "low", "volume", "amount"):
            if c in panel.columns:
                col_map[c] = np.ascontiguousarray(panel[c].to_numpy(dtype=np.float64))

        gl = _get_group_labels(panel)
        ng = int(gl.max()) + 1 if len(gl) > 0 else 0
        nan_arr = np.full(len(panel), np.nan)

        params = dict(self._params)
        for k, v in kwargs.items():
            if k not in (
                "serial",
                "count",
                "end_date",
                "start_date",
                "_ctx",
                "factor_workers",
                "skip_panel_ctx",
                "collect_errors",
                "_daily_df",
                "_df_columns",
                "_date_symbols",
                "data_source",
            ):
                params[k] = v

        input_cols = [c for c in self._inputs if c in col_map] or ["close"]
        n_outputs = len(self._output_names)
        result_arrs = {name: nan_arr.copy() for name in self._output_names}

        # P4: use contiguous group boundaries (O(N)) instead of boolean mask (O(N*G))
        change = np.where(np.diff(gl) != 0)[0] + 1
        bounds = (
            np.concatenate([[0], change, [len(gl)]]) if ng > 0 else np.array([0, 0])
        )
        for g in range(ng):
            s, e = bounds[g], bounds[g + 1]
            g_arrs = [col_map[c][s:e] for c in input_cols]
            tp = params.get("timeperiod", 0)
            min_required = tp + 1 if tp > 0 else 2
            if len(g_arrs[0]) < min_required:
                continue
            try:
                gr = raw_fn(*g_arrs, **params)
            except Exception:
                continue
            if gr is None:
                continue
            if n_outputs == 1:
                if isinstance(gr, tuple):
                    gr = gr[0]
                result_arrs[self._output_names[0]][s:e] = gr
            else:
                if isinstance(gr, tuple):
                    outputs = gr
                elif isinstance(gr, dict):
                    outputs = tuple(gr.get(name) for name in self._output_names)
                else:
                    outputs = (gr,)
                for idx, name in enumerate(self._output_names):
                    if idx < len(outputs) and outputs[idx] is not None:
                        result_arrs[name][s:e] = outputs[idx]

        if n_outputs == 1:
            only_arr = next(iter(result_arrs.values()))
            return vec_to_wide(
                only_arr, ctx, symbols, start_date, self.name, **kwargs
            )
        frames: list[pd.DataFrame] = []
        for name, arr in result_arrs.items():
            wide = vec_to_wide(
                arr, ctx, symbols, start_date, f"{self.name}_{name}", **kwargs
            )
            if not wide.empty:
                wide.columns = [f"{name}_{c}" for c in wide.columns]
                frames.append(wide)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, axis=1)


# ── 注册装饰器 / 函数 ──────────────────────────────────────────


def register_factor(
    name: str,
    func: Callable,
    inputs: list[str] | None = None,
    params: dict[str, Any] | None = None,
    output_names: list[str] | None = None,
    aliases: list[str] | None = None,
    category: str = "technical",
    description: str = "",
    default_count: int = DEFAULT_COUNT,
) -> IndicatorFactor:
    """
    @deprecated: 使用 FactorRegistry.register(name, func, ...) 替代
    将任意函数注册为因子。
    """
    return FactorRegistry.register(
        name,
        func,
        inputs=inputs,
        params=params,
        output_names=output_names,
        aliases=aliases,
        category=category,
        description=description,
        default_count=default_count,
    )


# ── 工厂函数 ────────────────────────────────────────────────────


def create_factor(
    name: str | None = None,
    func: Callable | None = None,
    inputs: list[str] | None = None,
    params: dict[str, Any] | None = None,
    output_names: list[str] | None = None,
    category: str = "technical",
    description: str = "",
    default_count: int = DEFAULT_COUNT,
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
            name,
            func,
            inputs,
            params,
            output_names,
            category,
            description,
            default_count,
        )

    msg = "必须提供已注册 name、talib_ 前缀 name、或 func 参数"
    raise ValueError(msg)


def _create_talib_factor(
    name: str,
    inputs: list[str] | None,
    params: dict[str, Any] | None,
    output_names: list[str] | None,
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
    name: str | None,
    func: Callable,
    inputs: list[str] | None,
    params: dict[str, Any] | None,
    output_names: list[str] | None,
    category: str,
    description: str,
    default_count: int,
) -> IndicatorFactor:
    """包装自定义函数为因子，自动检测函数签名。"""
    sig = inspect.signature(func)
    n = len(sig.parameters)

    if n == 1:

        def wrapper(df, **kw):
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
    "ADX",
    "ADXR",
    "DX",
    "PLUS_DI",
    "MINUS_DI",
    "WILLR",
    "CCI",
    "TYPPRICE",
    "WCLPRICE",
    "ACCBANDS",
    "TRANGE",
    "ATR",
    "NATR",
    "STOCH",
    "STOCHF",
}
_HLCV = {"MFI", "AD", "ADOSC"}
_OHLC = {"AVGPRICE"}
_OC = {"IMI"}
_CV = {"OBV"}


def _infer_talib_inputs(func_name: str) -> list[str]:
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
    skip: list[str] | None = None,
    default_count: int = DEFAULT_COUNT,
) -> list[str]:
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
            description=f"TA-Lib {raw} 指标因子",
        )
        registered.append(wrapper_name)

    return registered
