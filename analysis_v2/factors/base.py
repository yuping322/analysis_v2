"""
因子计算基类与注册表
"""

from __future__ import annotations

import ast
import logging
import os
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from ..core.config import DEFAULT_COUNT

logger = logging.getLogger(__name__)

# eval 模式下不应出现的 AST 节点（防止注入语句、闭包、海象运算符等）
_AST_FORBIDDEN: tuple[type, ...] = (
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.Delete,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.If,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Raise,
    ast.Assert,
    ast.Global,
    ast.Nonlocal,
    ast.Await,
    ast.NamedExpr,
)
try:  # Python 3.10+
    _AST_FORBIDDEN = _AST_FORBIDDEN + (ast.Match,)  # type: ignore[assignment]
except AttributeError:
    pass


class _SafeNumpyNamespace:
    """Restricted numpy namespace, backward compatible with np.xxx."""

    log = staticmethod(np.log)
    sqrt = staticmethod(np.sqrt)
    abs = staticmethod(np.abs)
    power = staticmethod(np.power)
    maximum = staticmethod(np.maximum)
    minimum = staticmethod(np.minimum)
    exp = staticmethod(np.exp)
    sign = staticmethod(np.sign)
    clip = staticmethod(np.clip)
    where = staticmethod(np.where)
    nan = np.nan
    inf = np.inf
    isnan = staticmethod(np.isnan)
    isinf = staticmethod(np.isinf)
    mean = staticmethod(np.mean)
    std = staticmethod(np.std)
    sum = staticmethod(np.sum)
    prod = staticmethod(np.prod)
    pi = np.pi


_safe_np = _SafeNumpyNamespace()


class FactorBase(ABC):
    """
    因子基类

    所有因子都应继承此类并实现 compute 方法。

    使用示例:
        @FactorRegistry.register("ma_5", aliases=["MA5"])
        class MA5Factor(FactorBase):
            name = "ma_5"
            category = "technical"
            description = "5日移动平均线"

            def compute(self, symbol, end_date=None, **kwargs):
                from ..data import get_stock_daily
                from ..indicators import ma
                df = get_stock_daily(symbol, end_date=end_date, count=DEFAULT_COUNT)
                return ma(df['close'], 5)
    """

    name: str = ""
    category: str = ""
    description: str = ""
    # 详细说明：经济含义、数据口径、符号约定、缺失与局限等（用于展示/文档化；description 保持简短不变）
    detail: str = ""
    aliases: list[str] | None = None

    # 统一错误处理策略: "strict" 严格模式, "tolerant" 容错模式(默认)
    error_policy: str = "strict"

    @abstractmethod
    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series | pd.DataFrame:
        """
        计算因子值 — 时序计算，只负责单股/单时间序列

        注意: 此方法只做时序计算，不涉及截面操作（如中性化、排名等）。
        截面处理由 FactorPipeline 统一负责。

        Args:
            symbol: 股票代码
            end_date: 结束日期
            **kwargs: 其他参数

        Returns:
            因子值序列，索引为日期

        Raises:
            根据 error_policy 决定: strict 时抛出异常, tolerant 时返回空 Series
        """

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """
        批量计算因子值（默认实现为循环调用 compute）
        子类可重写此方法以利用数据源的批量获取能力进行优化。

        错误处理策略由 error_policy 类属性控制:
            - "strict":   任何错误直接 raise，中断整个批量计算
            - "tolerant": 单股错误记录日志，继续计算其他股票，返回空值占位

        Args:
            symbols: 股票代码列表
            end_date: 结束日期
            serial: True 时顺序执行（避免嵌套线程池 GIL 竞争）
            **kwargs: 其他参数

        Returns:
            因子值矩阵 (index=Date, columns=Symbols)
            如果因子返回 DataFrame（如 macd, kdj, boll, adx），会展开为多列
        """
        start_date_str = kwargs.pop("start_date", None)
        if start_date_str and "count" not in kwargs:
            start = pd.Timestamp(start_date_str)
            end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
            estimated_trading_days = max(int((end - start).days * 0.7), 252)
            kwargs["count"] = estimated_trading_days * 4

        computed = {}
        errors = []
        error_lock = threading.Lock()
        from ..data.abstract_data_source import DataSourceContext

        _main_ds = DataSourceContext.get_data_source()

        def _compute_one(sym: str):
            try:
                DataSourceContext.set_data_source(_main_ds)
                return sym, self.compute(sym, end_date=end_date, **kwargs), None
            except Exception as e:
                with error_lock:
                    errors.append({"symbol": sym, "error": str(e)})
                return sym, pd.Series(dtype=float), e

        if not serial and len(symbols) > 8:
            try:
                self.data_source.get_stock_daily(
                    symbols,
                    end_date=end_date,
                    count=kwargs.get("count"),
                )
            except (TypeError, ValueError):
                pass

        if serial:
            for s in symbols:
                sym, result, err = _compute_one(s)
                computed[sym] = result
        else:
            workers = max(1, (os.cpu_count() or 8) // 4)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(_compute_one, s): s for s in symbols}
                for fut in as_completed(futures):
                    sym, result, err = fut.result()
                    computed[sym] = result

        if self.error_policy == "strict" and errors:
            raise FactorComputeError(
                f"Factor '{self.name}' compute failed: {errors[0]['error']}"
            )

        results = {}
        is_multi_col = False
        sub_columns = None

        for symbol, result in computed.items():
            if isinstance(result, pd.DataFrame) and not result.empty:
                if sub_columns is None:
                    sub_columns = result.columns.tolist()
                    is_multi_col = True
                if result.columns.tolist() != sub_columns:
                    continue
                for col in sub_columns:
                    if col not in results:
                        results[col] = {}
                    results[col][symbol] = result[col]
            elif isinstance(result, pd.Series):
                results[symbol] = result
            elif isinstance(result, pd.DataFrame):
                if result.empty:
                    results[symbol] = pd.Series(dtype=float)
                elif len(result.columns) == 1:
                    results[symbol] = result.iloc[:, 0]
                else:
                    results[symbol] = pd.Series(
                        result.iloc[:, 0].values, index=result.index
                    )
            elif hasattr(result, "values"):
                results[symbol] = pd.Series(result.values)
            else:
                results[symbol] = pd.Series(result)

        if errors and self.error_policy == "tolerant":
            error_count = len(errors)
            total_count = len(symbols)
            logger.warning(
                "Factor '%s' computed with %d/%d errors. First 3: %s",
                self.name,
                error_count,
                total_count,
                errors[:3],
            )
            if error_count > 3:
                logger.debug(
                    "Factor '%s' full error list (%d errors): %s",
                    self.name,
                    error_count,
                    errors,
                )

        def _filter_by_start(df: pd.DataFrame) -> pd.DataFrame:
            if start_date_str and not df.empty:
                try:
                    if df.index.inferred_type != "datetime64":
                        df.index = pd.to_datetime(df.index, errors="coerce")
                    start_ts = pd.Timestamp(start_date_str)
                    df = df.loc[df.index >= start_ts]
                except Exception:
                    pass
            return df

        if is_multi_col:
            frames = []
            for col_name, symbol_dict in results.items():
                df = pd.DataFrame(symbol_dict)
                dups = df.index.duplicated(keep="last")
                if dups.any():
                    logger.warning(
                        "Factor '%s' col '%s': dropping %d duplicate index entries",
                        self.name,
                        col_name,
                        dups.sum(),
                    )
                    df = df.loc[~dups]
                df.columns = [f"{col_name}_{c}" for c in df.columns]
                frames.append(df)
            result = pd.concat(frames, axis=1)
            return _filter_by_start(result)
        if not results:
            return pd.DataFrame()

        series_list = []
        for symbol, series in results.items():
            if isinstance(series, pd.Series):
                s = series.rename(symbol)
            else:
                s = pd.Series(series, name=symbol)
            dups = s.index.duplicated(keep="last")
            if dups.any():
                logger.warning(
                    "Factor '%s' symbol '%s': dropping %d duplicate index entries",
                    self.name,
                    symbol,
                    dups.sum(),
                )
                s = s[~dups]
            series_list.append(s)

        if not series_list:
            return pd.DataFrame()

        concatenated = pd.concat(series_list, axis=1, sort=False)
        dups = concatenated.index.duplicated(keep="last")
        if dups.any():
            logger.warning(
                "Factor '%s': dropping %d duplicate index entries from concatenated result",
                self.name,
                dups.sum(),
            )
            concatenated = concatenated.loc[~dups]
        try:
            concatenated = concatenated.sort_index()
        except TypeError:
            pass
        return _filter_by_start(concatenated)

    @property
    def params(self) -> dict[str, Any]:
        """返回因子可调参数（子类可重写）"""
        return {}

    @property
    def data_source(self):
        """获取数据源"""
        from ..data.abstract_data_source import DataSourceContext

        return DataSourceContext.get_data_source()


class ExpressionFactor(FactorBase):
    """
    表达式因子 - 通过字符串表达式计算因子

    支持的语法:
    1. 价格列: open, high, low, close, volume (以及 O, H, L, C, V)
    2. 技术指标: SMA, EMA, RSI, MACD, ATR, BBANDS, OBV, CCI, ADX 等
    3. 麦语言函数: REF, HHV, LLV, SUM, COUNT, CROSS, EVERY, EXIST, UP, DOWN, IF, BARSLAST 等
    4. 数学函数: np.log, np.abs, np.sqrt, np.power, np.maximum, np.minimum

    使用示例:
        # 注册表达式因子
        FactorRegistry.register_expression(
            name="momentum_20",
            expression="close / close.shift(20) - 1",
            description="20日动量因子"
        )

        # 使用
        factor = FactorRegistry.get("momentum_20")
        result = factor.compute("000001.SZ")
    """

    _expression_funcs: dict[str, Callable] = {}
    _expression_funcs_lock = threading.Lock()

    def __init__(
        self,
        name: str,
        expression: str,
        description: str = "",
        category: str = "expression",
        dependencies: list[str] | None = None,
        detail: str = "",
    ):
        self.name = name
        self.expression = expression
        self.description = description
        self.category = category
        self.dependencies = dependencies or []
        self.detail = detail or getattr(type(self), "detail", "")
        self._compiled_code: str | None = None

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        count: int = DEFAULT_COUNT,
        **kwargs,
    ) -> pd.Series | pd.DataFrame:
        """
        计算表达式因子

        Args:
            symbol: 股票代码
            end_date: 结束日期
            count: 回溯数据数量
            **kwargs: 其他参数

        Returns:
            因子值序列
        """
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=count + 50
        )
        if df is None or df.empty:
            return pd.Series(dtype=float)

        result = self._evaluate_expression(df)

        if isinstance(result, pd.DataFrame):
            result = result.iloc[:, 0]
        elif isinstance(result, (int, float)):
            result = pd.Series([result] * len(df), index=df.index)

        return result

    def _evaluate_expression(self, df: pd.DataFrame) -> Any:
        """
        在 DataFrame 上执行表达式

        使用 AST 验证 + 受限 exec 执行，替代不安全的 eval()。

        Args:
            df: OHLCV 数据

        Returns:
            计算结果
        """
        local_vars = self._build_context(df)

        try:
            tree = ast.parse(self.expression, mode="eval")
        except SyntaxError as e:
            raise ValueError(f"表达式语法错误: {self.expression}, 错误: {e}")

        self._validate_ast(tree)

        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = self._safe_eval(tree, local_vars)

            if isinstance(result, pd.DataFrame):
                result = result.iloc[:, 0]
            elif isinstance(result, (int, float, np.number)):
                result = pd.Series([float(result)] * len(df), index=df.index)
            elif not isinstance(result, (pd.Series, np.ndarray)):
                result = pd.Series(result)

            result = result.replace([np.inf, -np.inf], np.nan)
            if isinstance(result, pd.Series):
                result = result.clip(lower=-1e15, upper=1e15)

            return result
        except NameError as e:
            logger.error(f"表达式引用了不存在的列或变量: {self.expression}, 错误: {e}")
            raise
        except Exception as e:
            logger.error(f"表达式计算失败: {self.expression}, 错误: {e}")
            raise

    def _validate_ast(self, tree: ast.AST) -> None:
        """
        验证 AST 节点，禁止危险操作。

        允许的操作：属性访问、调用、二元/一元运算、比较、常量、名称、索引、切片等。
        禁止的操作：import、文件操作、系统调用等。
        """
        for node in ast.walk(tree):
            if isinstance(node, _AST_FORBIDDEN):
                raise ValueError(f"表达式包含禁止的操作: {type(node).__name__}")

            if isinstance(node, ast.Attribute):
                if node.attr.startswith("_"):
                    raise ValueError(f"表达式访问私有/保留属性: {node.attr}")

    def _safe_eval(self, tree: ast.Expression, context: dict[str, Any]) -> Any:
        """
        在受限环境中执行 AST 表达式。

        使用 compile + eval 配合受限的 globals/locals。
        """
        code = compile(tree, "<expression>", "eval")
        restricted_globals = {"__builtins__": {}}
        restricted_globals.update(context)
        result = eval(code, restricted_globals, context)
        return result

    def _build_context(self, df: pd.DataFrame) -> dict[str, Any]:
        """
        构建表达式求值的上下文环境

        Args:
            df: OHLCV 数据

        Returns:
            上下文字典
        """
        context = {
            "df": df,
            "open": df["open"],
            "high": df["high"],
            "low": df["low"],
            "close": df["close"],
            "volume": df["volume"],
            "O": df["open"],
            "H": df["high"],
            "L": df["low"],
            "C": df["close"],
            "V": df["volume"],
            "np": _safe_np,
            "np_log": np.log,
            "np_sqrt": np.sqrt,
            "np_abs": np.abs,
            "np_power": np.power,
            "np_maximum": np.maximum,
            "np_minimum": np.minimum,
            "np_exp": np.exp,
            "np_sign": np.sign,
            "np_clip": np.clip,
            "np_mean": np.mean,
            "np_std": np.std,
            "np_sum": np.sum,
            "np_prod": np.prod,
            "np_where": np.where,
            "np_nan": np.nan,
            "np_inf": np.inf,
            "np_isnan": np.isnan,
            "np_isinf": np.isinf,
            "np_pi": np.pi,
            "int": int,
            "float": float,
            "bool": bool,
            "str": str,
            "list": list,
            "tuple": tuple,
            "len": len,
            "range": range,
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "any": any,
            "all": all,
            "round": round,
            "pow": pow,
        }

        context.update(ExpressionFactor._expression_funcs)

        # Inject all available dataframe columns so expression factors can
        # reference other computed factor columns (e.g. volatility_20).
        _reserved = {
            "context",
            "df",
            "np",
            "result",
            "self",
            "eval",
            "exec",
            "compile",
            "globals",
            "locals",
        }
        for col in df.columns:
            if col not in context and col not in _reserved:
                context[col] = df[col]

        return context

    _evaluate = _evaluate_expression

    @classmethod
    def register_func(cls, name: str, func: Callable) -> None:
        """
        注册表达式函数

        Args:
            name: 函数名称
            func: 函数对象
        """
        with cls._expression_funcs_lock:
            cls._expression_funcs[name] = func

    @classmethod
    def register_default_funcs(cls) -> None:
        """注册默认的表达式函数（从统一函数库导入）"""
        from .expression.functions import EXPRESSION_FUNCS

        cls._expression_funcs = dict(EXPRESSION_FUNCS)


ExpressionFactor.register_default_funcs()


class FactorRegistry:
    """
    因子注册表（线程安全）

    统一注册协议 — register() 支持四种调用方式:

        1. 装饰器:
            @FactorRegistry.register("my_factor", aliases=["MY_FACTOR"])
            class MyFactor(FactorBase): ...

        2. 实例注册:
            FactorRegistry.register("qlib_alpha158_BETA10", factor_instance)

        3. 类注册（自动实例化）:
            FactorRegistry.register("my_factor", MyFactorClass)

        4. 函数注册（自动包装为 IndicatorFactor）:
            FactorRegistry.register("talib_RSI_14", talib_RSI,
                                    inputs=["close"], params={"timeperiod": 14})

    获取因子:
        factor = FactorRegistry.get("my_factor")
        factors = FactorRegistry.list_factors()
    """

    __factors: dict[str, FactorBase] = {}
    __aliases: dict[str, str] = {}
    _lock = threading.RLock()

    @classmethod
    def register(
        cls,
        name: str,
        factor_or_cls=None,
        aliases: list[str] | None = None,
        **kwargs,
    ) -> FactorBase | type:
        """
        统一注册入口

        Args:
            name: 因子唯一标识
            factor_or_cls: 因子实例 / 因子类 / 可调用函数 / None（装饰器模式）
            aliases: 别名列表
            **kwargs: 函数注册时的额外参数（inputs, params, output_names, category, description, default_count）

        Returns:
            - 装饰器模式: 返回装饰器函数
            - 直接调用模式: 返回注册的因子实例
        """
        with cls._lock:
            if factor_or_cls is None:
                return cls._register_decorator(name, aliases)
            return cls._register_direct(name, factor_or_cls, aliases, **kwargs)

    @classmethod
    def _register_alias_locked(cls, alias_lower: str, canonical: str):
        """线程安全的别名注册，检测并警告冲突，跳过自我引用"""
        if alias_lower == canonical:
            return  # 自我引用（别名键与因子名完全相同），避免冗余
        existing = cls.__aliases.get(alias_lower)
        if existing is not None and existing != canonical:
            logger.debug(
                "Alias conflict: '%s' was mapped to '%s', now overwritten by '%s'",
                alias_lower,
                existing,
                canonical,
            )
        cls.__aliases[alias_lower] = canonical

    @classmethod
    def _register_decorator(cls, name: str, aliases: list[str] | None = None):
        """装饰器模式：注册因子类"""

        def decorator(factor_class: type) -> type:
            factor = factor_class()
            factor.name = name
            if factor.aliases is None:
                factor.aliases = []
            with cls._lock:
                if name in cls.__factors:
                    logger.debug("Factor '%s' already registered, overwriting", name)
                cls.__factors[name] = factor
                if name.lower() != name:
                    cls._register_alias_locked(name.lower(), name)
                if aliases:
                    for alias in aliases:
                        cls._register_alias_locked(alias.lower(), name)
            return factor_class

        return decorator

    @classmethod
    def _register_direct(
        cls, name: str, factor_or_cls, aliases: list[str] | None = None, **kwargs
    ):
        """直接调用模式：根据类型自动分发"""
        if isinstance(factor_or_cls, type) and issubclass(factor_or_cls, FactorBase):
            instance = factor_or_cls()
            instance.name = name
        elif callable(factor_or_cls) and not isinstance(factor_or_cls, FactorBase):
            from .factory import IndicatorFactor

            instance = IndicatorFactor(
                name=name,
                func=factor_or_cls,
                inputs=kwargs.pop("inputs", ["close"]),
                params=kwargs.pop("params", {}),
                output_names=kwargs.pop("output_names", None),
                category=kwargs.pop("category", "technical"),
                description=kwargs.pop("description", ""),
                detail=kwargs.pop("detail", ""),
                default_count=kwargs.pop("default_count", DEFAULT_COUNT),
            )
        else:
            instance = factor_or_cls
            instance.name = name

        if instance.aliases is None:
            instance.aliases = []

        with cls._lock:
            if name in cls.__factors:
                logger.debug("Factor '%s' already registered, overwriting", name)
            cls.__factors[name] = instance
            if name.lower() != name:
                cls._register_alias_locked(name.lower(), name)
            if aliases:
                for alias in aliases:
                    cls._register_alias_locked(alias.lower(), name)
        return instance

    @classmethod
    def register_expression(
        cls,
        name: str,
        expression: str,
        description: str = "",
        category: str = "expression",
        aliases: list[str] | None = None,
        detail: str = "",
    ) -> ExpressionFactor:
        """
        注册表达式因子

        Args:
            name: 因子名称
            expression: 表达式字符串，如 "close / close.shift(20) - 1"
            description: 因子描述
            detail: 与 description 并列的详细说明（可选）
            category: 因子类别，默认 "expression"
            aliases: 别名列表

        Returns:
            创建的 ExpressionFactor 实例

        Raises:
            ValueError: 如果表达式语法无效

        使用示例:
            FactorRegistry.register_expression(
                name="momentum_20",
                expression="close / close.shift(20) - 1",
                description="20日动量因子"
            )

            # 或者使用表达式函数注册
            FactorRegistry.register_expression(
                name="rsi_14",
                expression="RSI(close, 14)",
                description="RSI指标"
            )
        """
        try:
            ast.parse(expression, mode="eval")
        except SyntaxError as e:
            raise ValueError(
                f"Expression syntax error for factor '{name}': {expression}\n{e}"
            )

        factor = ExpressionFactor(
            name=name,
            expression=expression,
            description=description,
            category=category,
            detail=detail,
        )

        with cls._lock:
            if name in cls.__factors:
                logger.debug(
                    "Expression factor '%s' already registered, overwriting", name
                )
            cls.__factors[name] = factor
            if name.lower() != name:
                cls._register_alias_locked(name.lower(), name)

            if aliases:
                for alias in aliases:
                    cls._register_alias_locked(alias.lower(), name)

        return factor

    @classmethod
    def register_expression_func(cls, name: str, func: Callable) -> None:
        """
        注册表达式函数（全局可用）

        Args:
            name: 函数名称
            func: 函数对象

        使用示例:
            def custom_func(series):
                return series * 2

            FactorRegistry.register_expression_func("CUSTOM", custom_func)
        """
        ExpressionFactor.register_func(name, func)

    @classmethod
    def get(cls, name: str) -> FactorBase:
        """
        获取因子

        Args:
            name: 因子名称或别名

        Returns:
            因子实例

        Raises:
            ValueError: 如果因子不存在
        """
        with cls._lock:
            name_lower = name.lower()
            name = cls.__aliases.get(name_lower, name_lower)
            factor = cls.__factors.get(name)
            if factor is None:
                raise ValueError(f"Unknown factor: {name}")
            return factor

    @classmethod
    def compute_batch(
        cls,
        name: str,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """
        批量计算指定因子

        对 _BATCH_COMPUTABLE_FACTORS 中的技术因子，自动走 batch 向量化路径，
        确保与 FactorComputer.compute() 数值一致。
        """
        # 尝试 batch 分发（延迟导入避免循环依赖）
        try:
            from ..factor_compute._batch_dispatch import compute_batch_factor

            result = compute_batch_factor(name, symbols, end_date, **kwargs)
            if result is not None:
                return result
        except Exception:
            pass  # fallback to individual path

        factor = cls.get(name)
        if factor is None:
            raise ValueError(f"Unknown factor: {name}")
        return factor.compute_batch(
            symbols, end_date=end_date, serial=serial, **kwargs
        )

    @classmethod
    def compute_factors_batch(
        cls,
        names: list[str],
        symbols: list[str],
        end_date: str | None = None,
        collect_errors: bool = False,
        serial: bool = False,
        **kwargs,
    ) -> dict[str, pd.DataFrame]:
        """
        批量计算多个因子

        Args:
            names: 因子名称列表
            symbols: 股票代码列表
            end_date: 结束日期
            collect_errors: 如果为True，返回结果中包含错误报告
            serial: True 时子因子顺序执行，避免嵌套线程池 GIL 竞争

        Returns:
            如果 collect_errors=False: {factor_name: DataFrame}
            如果 collect_errors=True: {"results": {factor_name: DataFrame}, "errors": [{"factor": str, "symbol": str, "error": str}]}
        """
        results = {}
        errors = []
        _lock = threading.Lock()
        from ..data.abstract_data_source import DataSourceContext

        _main_ds = DataSourceContext.get_data_source()

        def _comp(name):
            try:
                DataSourceContext.set_data_source(_main_ds)
                kwargs_ = dict(kwargs)
                kwargs_["serial"] = serial
                df = cls.compute_batch(name, symbols, end_date=end_date, **kwargs_)
                with _lock:
                    results[name] = df
            except Exception as e:
                with _lock:
                    results[name] = pd.DataFrame()
                    if collect_errors:
                        errors.append(
                            {"factor": name, "symbol": "ALL", "error": str(e)}
                        )

        n = len(names)
        if n <= 4:
            for name in names:
                _comp(name)
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            nw = min(n, os.cpu_count() or 8)
            with ThreadPoolExecutor(max_workers=nw) as ex:
                fs = [ex.submit(_comp, name) for name in names]
                for f in as_completed(fs):
                    f.result()

        if collect_errors:
            return {"results": results, "errors": errors}
        return results

    @classmethod
    def list_factors(cls, category: str | None = None) -> list[str]:
        """
        列出所有因子

        Args:
            category: 按类别筛选

        Returns:
            因子名称列表
        """
        with cls._lock:
            factors = list(cls.__factors.keys())
            if category:
                factors = [f for f in factors if cls.__factors[f].category == category]
            return factors

    @classmethod
    def list_categories(cls) -> list[str]:
        """列出所有类别"""
        with cls._lock:
            categories = set()
            for factor in cls.__factors.values():
                if factor.category:
                    categories.add(factor.category)
            return list(categories)

    @classmethod
    def get_aliases(cls, name: str) -> list[str]:
        """获取指定因子的所有注册别名

        Args:
            name: 因子的 canonical 名称或别名

        Returns:
            别名列表（首字母小写），不包含 canonical 名称本身
        """
        with cls._lock:
            canonical = cls.__aliases.get(name.lower(), name.lower())
            return sorted(
                alias
                for alias, canon in cls.__aliases.items()
                if canon == canonical and alias != canonical
            )

    @classmethod
    def clear(cls) -> None:
        """清除所有注册（用于测试）"""
        with cls._lock:
            cls.__factors.clear()
            cls.__aliases.clear()


def compute_factor(
    factor_name: str, symbol: str, end_date: str | None = None, **kwargs
) -> pd.Series:
    """
    计算单个因子

    Args:
        factor_name: 因子名称或别名
        symbol: 股票代码
        end_date: 结束日期
        **kwargs: 其他参数

    Returns:
        因子值序列

    使用示例:
        ma5 = compute_factor("ma_5", "000001.SZ")
        pe = compute_factor("PE", "000001.SZ")  # 使用别名
    """
    factor = FactorRegistry.get(factor_name)
    if factor is None:
        raise ValueError(f"Unknown factor: {factor_name}")
    return factor.compute(symbol, end_date, **kwargs)


def compute_factors(
    factor_names: list[str], symbol: str, end_date: str | None = None
) -> pd.DataFrame:
    """
    计算多个因子

    Args:
        factor_names: 因子名称列表
        symbol: 股票代码
        end_date: 结束日期

    Returns:
        DataFrame，每列为一个因子

    使用示例:
        factors = compute_factors(["ma_5", "rsi_14", "macd"], "000001.SZ")
    """
    result = {}
    for name in factor_names:
        try:
            factor = FactorRegistry.get(name)
            if factor is None:
                result[name] = pd.Series(dtype=float)
            else:
                computed = factor.compute(symbol, end_date)
                if isinstance(computed, pd.DataFrame):
                    for col in computed.columns:
                        result[f"{name}_{col}"] = computed[col]
                else:
                    result[name] = computed
        except Exception as e:
            logger.warning(
                "compute_factors: factor '%s' compute failed for %s: %s",
                name,
                symbol,
                e,
            )
            result[name] = pd.Series(dtype=float)

    return pd.DataFrame(result)


# ── 自定义异常 ────────────────────────────────────────────────────


class FactorComputeError(Exception):
    """因子计算异常

    当 error_policy='strict' 时，compute_batch 遇到错误会抛出此异常，
    便于调用方捕获和处理。

    Attributes:
        factor_name: 出错的因子名称
        symbol: 出错的股票代码
        original_error: 原始异常
    """
